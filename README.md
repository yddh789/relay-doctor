# Relay Doctor

Benchmark and health-check OpenAI-compatible LLM API endpoints in one command.

Relay Doctor measures what actually matters when you run an LLM relay or
compare providers: time to first token (TTFT), streaming throughput,
total latency, error rate, and which models an endpoint really serves.
It produces a terminal table plus a shareable HTML report.

## Features

- **Streaming benchmarks** — TTFT, tokens/sec, total time per request
- **Multi-endpoint comparison** — test several relays side by side
- **Model discovery** — lists models from `/v1/models` and verifies each responds
- **Concurrency testing** — parallel requests with p50/p95 latency
- **HTML report** — single self-contained file, no dependencies
- **Zero dependencies** — Python 3.10+ standard library only

## Quick start

```bash
git clone https://github.com/yddh789/relay-doctor
cd relay-doctor

# test one endpoint
python3 relay_doctor.py --base-url https://api.openai.com/v1 --api-key sk-... --model gpt-4o-mini

# compare endpoints from a config file
python3 relay_doctor.py --config endpoints.json --rounds 5 --concurrency 4 --html report.html
```

## Config format

```json
{
  "endpoints": [
    {"name": "provider-a", "base_url": "https://a.example.com/v1", "api_key_env": "KEY_A", "model": "gpt-4o-mini"},
    {"name": "provider-b", "base_url": "https://b.example.com/v1", "api_key_env": "KEY_B", "model": "claude-sonnet-4-5"}
  ]
}
```

API keys are read from environment variables named by `api_key_env`,
never stored in the config file.

## Example output

```
endpoint       model            ttft(ms)  tok/s   total(ms)  ok
provider-a     gpt-4o-mini          412   68.2       2310  5/5
provider-b     claude-sonnet-4-5    689   54.7       2980  5/5
```

## Why

Relay quality varies wildly and marketing numbers lie. TTFT and sustained
throughput under concurrency are what users feel. Relay Doctor makes those
numbers reproducible.

## License

MIT
