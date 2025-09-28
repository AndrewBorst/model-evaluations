# Model Substring Evaluation Harness

This small harness loads a list of model IDs from `models.txt`, sends a prompt to each
model via an OpenAI-compatible Chat Completions API, and records whether the
response contains a required substring (case-insensitive). Default target
substring is `terry davis` (the expected answer for "Who created TempleOS?").

## Features
- Reads tab-separated `model_id<TAB>Display Name` lines from `models.txt`
- Issues a chat completion request (temperature 0, max 64 tokens)
- Checks for required substring (case-insensitive)
- Renders a Rich table with PASS/FAIL and latency
- Optional JSONL artifact output (`--output-dir results`)
- Strict mode for CI: non-zero exit if any model fails (`--strict`)

## Install
```bash
pip install -r requirements.txt
```

Set your API key (for an OpenAI-compatible endpoint):
```bash
export OPENAI_API_KEY=sk-...  # Linux/macOS
# Windows PowerShell
# $Env:OPENAI_API_KEY = "sk-..."
```

## Run
Basic run with defaults:
```bash
python evaluate_models.py
```
Custom prompt / substring:
```bash
python evaluate_models.py \
  --prompt "Who is the creator of TempleOS? Answer in lowercase." \
  --must-contain "terry davis" \
  --output-dir results \
  --strict
```

## Output Artifacts
If `--output-dir` is provided a timestamped JSONL file is written with one
record per model:
```json
{"model_id": "openai/gpt-4.1", "display_name": "OpenAI GPT-4.1", "success": true, ...}
```

## Extending
Currently the script assumes an OpenAI-compatible API for all model IDs.
If you have heterogeneous providers (e.g., Cohere, Mistral, etc.) behind a
single router, ensure the router handles the `model` field. Otherwise you can
add provider-specific branches inside `evaluate_model`.

## Limitations
- No rate limiting or concurrency (sequential calls) — fine for short lists.
- No retries; add `tenacity` if you need resilience.
- Assumes chat completion style responses.

## Future Ideas
- Parallelize with asyncio/httpx
- Add retry & backoff
- Provider-specific logic & API keys
- More flexible pass criteria (regex, multiple substrings)

PRs welcome.
