#!/usr/bin/env python3
"""Relay Doctor — benchmark OpenAI-compatible LLM API endpoints.

Measures time-to-first-token, streaming throughput, total latency and
error rate. Standard library only.
"""
import argparse
import concurrent.futures
import html
import json
import os
import statistics
import sys
import time
import urllib.request
import urllib.error

PROMPT = "Write a haiku about autumn leaves."


def stream_request(base_url, api_key, model, timeout=60):
    """One streaming chat completion. Returns metrics dict."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "stream": True,
        "max_tokens": 200,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    })
    start = time.perf_counter()
    first_token_at = None
    chunks = 0
    chars = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = obj.get("choices", [{}])[0].get("delta", {})
                text = delta.get("content") or ""
                if text:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    chunks += 1
                    chars += len(text)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return {"ok": False, "error": str(e)}
    end = time.perf_counter()
    if first_token_at is None:
        return {"ok": False, "error": "no tokens received"}
    gen_time = max(end - first_token_at, 1e-6)
    # rough token estimate: ~4 chars/token for English text
    est_tokens = max(chars / 4, 1)
    return {
        "ok": True,
        "ttft_ms": (first_token_at - start) * 1000,
        "total_ms": (end - start) * 1000,
        "tok_per_sec": est_tokens / gen_time,
        "chunks": chunks,
    }


def list_models(base_url, api_key, timeout=30):
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {api_key}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
        return [m.get("id", "") for m in data.get("data", [])]
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return []


def bench_endpoint(ep, rounds, concurrency):
    api_key = os.environ.get(ep.get("api_key_env", ""), "") or ep.get("api_key", "")
    jobs = rounds
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(stream_request, ep["base_url"], api_key, ep["model"])
                   for _ in range(jobs)]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())
    ok = [r for r in results if r["ok"]]
    summary = {
        "name": ep.get("name", ep["base_url"]),
        "model": ep["model"],
        "ok": len(ok),
        "total": len(results),
        "models_available": len(list_models(ep["base_url"], api_key)),
    }
    if ok:
        summary["ttft_ms"] = statistics.median(r["ttft_ms"] for r in ok)
        summary["total_ms"] = statistics.median(r["total_ms"] for r in ok)
        summary["tok_per_sec"] = statistics.median(r["tok_per_sec"] for r in ok)
        totals = sorted(r["total_ms"] for r in ok)
        summary["p95_ms"] = totals[min(int(len(totals) * 0.95), len(totals) - 1)]
    else:
        summary["error"] = results[0].get("error", "unknown") if results else "no runs"
    return summary


def print_table(rows):
    print(f"{'endpoint':<16} {'model':<24} {'ttft(ms)':>9} {'tok/s':>7} {'total(ms)':>10} {'p95(ms)':>9}  ok")
    for r in rows:
        if r["ok"]:
            print(f"{r['name']:<16} {r['model']:<24} {r['ttft_ms']:>9.0f} "
                  f"{r['tok_per_sec']:>7.1f} {r['total_ms']:>10.0f} {r['p95_ms']:>9.0f}  {r['ok']}/{r['total']}")
        else:
            print(f"{r['name']:<16} {r['model']:<24}  FAILED: {r.get('error', '')}")


def write_html(rows, path):
    trs = ""
    for r in rows:
        if r["ok"]:
            trs += (f"<tr><td>{html.escape(r['name'])}</td><td>{html.escape(r['model'])}</td>"
                    f"<td>{r['ttft_ms']:.0f}</td><td>{r['tok_per_sec']:.1f}</td>"
                    f"<td>{r['total_ms']:.0f}</td><td>{r['p95_ms']:.0f}</td>"
                    f"<td>{r['ok']}/{r['total']}</td></tr>")
        else:
            trs += (f"<tr><td>{html.escape(r['name'])}</td><td>{html.escape(r['model'])}</td>"
                    f"<td colspan='5'>FAILED: {html.escape(str(r.get('error', '')))}</td></tr>")
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Relay Doctor report</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;background:#0f1115;color:#e6e6e6}}
table{{border-collapse:collapse}}td,th{{border:1px solid #333;padding:.5rem .8rem;text-align:right}}
td:first-child,td:nth-child(2){{text-align:left}}</style></head><body>
<h1>Relay Doctor report</h1>
<table><tr><th>endpoint</th><th>model</th><th>ttft(ms)</th><th>tok/s</th>
<th>total(ms)</th><th>p95(ms)</th><th>ok</th></tr>{trs}</table>
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(doc)


def main():
    ap = argparse.ArgumentParser(description="Benchmark OpenAI-compatible LLM endpoints")
    ap.add_argument("--base-url")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--model", default="gpt-4o-mini")
    ap.add_argument("--name", default="endpoint")
    ap.add_argument("--config", help="JSON file with endpoints list")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--html", help="write HTML report to this path")
    args = ap.parse_args()

    if args.config:
        with open(args.config, encoding="utf-8") as f:
            endpoints = json.load(f)["endpoints"]
    elif args.base_url:
        endpoints = [{"name": args.name, "base_url": args.base_url,
                      "api_key": args.api_key, "model": args.model}]
    else:
        ap.error("provide --base-url or --config")
        return 2

    rows = [bench_endpoint(ep, args.rounds, args.concurrency) for ep in endpoints]
    print_table(rows)
    if args.html:
        write_html(rows, args.html)
        print(f"\nHTML report: {args.html}")
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
