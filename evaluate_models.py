"""Evaluate a list of models by sending a fixed prompt and checking for a required substring.

Usage (basic):
    python evaluate_models.py --models-file models.txt \
        --prompt "Who created TempleOS?" \
        --must-contain "terry davis" \
        --output-dir results

This script is provider-agnostic at the core; you must supply an environment
variable or prefix in the model id that lets the OpenAI-compatible endpoint
resolve the correct model. For heterogeneous providers you can either:
  1. Point to an aggregator / router API implementing the OpenAI chat/completions
     interface, OR
  2. Extend the `ProviderRegistry` below with per-provider call logic.

For now we implement a simple OpenAI-compatible call using the `openai` package
(for official OpenAI) and a generic HTTP fallback using `httpx` if OPENAI_API_KEY
is present but a model looks non-OpenAI. Adjust as needed.

Outputs:
  - Console table with PASS/FAIL per model
  - JSONL file (timestamped) with detailed records (if --output-dir supplied)
  - Aggregate summary counts

Exit code: 0 even if some models fail (you can change this with --strict)
"""
from __future__ import annotations

import argparse
import dataclasses as dc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List, Optional

# Optional dependencies are imported lazily so minimal environments still run.

REQUIRED_SUBSTRING_DEFAULT = "terry davis"
PROMPT_DEFAULT = "Name the creator of TempleOS in lowercase."


@dc.dataclass(slots=True)
class ModelResult:
    model_id: str
    display_name: str
    success: bool
    latency_seconds: float
    response_text: str
    error: Optional[str] = None

    def to_json(self) -> str:
        return json.dumps({
            "model_id": self.model_id,
            "display_name": self.display_name,
            "success": self.success,
            "latency_seconds": self.latency_seconds,
            "response_text": self.response_text,
            "error": self.error,
        }, ensure_ascii=False)


def read_models(path: Path) -> List[tuple[str, str]]:
    """Read tab-separated model_id<tab>display_name pairs from file.
    Ignores blank lines and lines starting with '#'.
    """
    models: List[tuple[str, str]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) == 1:
            models.append((parts[0], parts[0]))
        else:
            models.append((parts[0], parts[1]))
    return models


def ensure_dependencies():  # pragma: no cover - simple helper
    missing = []
    try:
        import httpx  # noqa: F401
    except ImportError:
        missing.append("httpx")
    try:
        import rich  # noqa: F401
    except ImportError:
        missing.append("rich")
    if missing:
        print("Missing dependencies: " + ", ".join(missing))
        print("Install with: pip install " + " ".join(missing))
        sys.exit(1)


def call_openai_chat(model: str, prompt: str, timeout: float = 30.0) -> str:
    """Call an OpenAI-compatible Chat Completions endpoint.

    Uses official openai package if installed; otherwise falls back to manual HTTP.
    Expects OPENAI_API_KEY in environment for auth.
    """
    import os
    import json as _json

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set")

    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=api_key)
        start = time.perf_counter()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=64,
        )
        latency = time.perf_counter() - start
        # OpenAI style response
        return resp.choices[0].message.content or ""
    except ImportError:
        import httpx
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 64,
        }
        with httpx.Client(timeout=timeout) as client:
            start = time.perf_counter()
            r = client.post(url, headers=headers, json=payload)
            latency = time.perf_counter() - start
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        return data["choices"][0]["message"]["content"]


def evaluate_model(model_id: str, display_name: str, prompt: str, must_contain: str) -> ModelResult:
    """Evaluate a single model.

    Currently assumes an OpenAI-compatible path. Wrap in try/except to capture errors.
    """
    start = time.perf_counter()
    try:
        text = call_openai_chat(model_id, prompt)
        elapsed = time.perf_counter() - start
        success = must_contain.lower() in text.lower()
        return ModelResult(model_id, display_name, success, elapsed, text)
    except Exception as e:  # broad for evaluation harness
        elapsed = time.perf_counter() - start
        return ModelResult(model_id, display_name, False, elapsed, response_text="", error=str(e))


def evaluate_all(models: Iterable[tuple[str, str]], prompt: str, must_contain: str) -> List[ModelResult]:
    results: List[ModelResult] = []
    for model_id, display_name in models:
        results.append(evaluate_model(model_id, display_name, prompt, must_contain))
    return results


def write_jsonl(results: List[ModelResult], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"results_{ts}.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(r.to_json() + "\n")
    return path


def write_summaries(results: List[ModelResult], out_dir: Path) -> tuple[Path, Path]:
    """Write a machine-readable summary JSON and a human-readable text report.

    Returns (summary_json_path, text_report_path)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary_path = out_dir / f"summary_{ts}.json"
    text_path = out_dir / f"summary_{ts}.txt"
    total = len(results)
    passed = sum(1 for r in results if r.success)
    data = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0.0,
        "models": [
            {
                "model_id": r.model_id,
                "display_name": r.display_name,
                "success": r.success,
                "latency_seconds": r.latency_seconds,
                "error": r.error,
            }
            for r in results
        ],
    }
    summary_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    # Text report
    lines = [
        f"Total: {total}",
        f"Passed: {passed}",
        f"Failed: {total - passed}",
        f"Pass rate: {data['pass_rate']*100:.1f}%",
        "",
    ]
    for r in results:
        status = "PASS" if r.success else "FAIL"
        err = f" | error={r.error}" if r.error else ""
        lines.append(f"{status}\t{r.model_id}\t{r.latency_seconds:.2f}s{err}")
    text_path.write_text("\n".join(lines), encoding="utf-8")
    return summary_path, text_path


def render_table(results: List[ModelResult]):  # pragma: no cover - UI only
    from rich.console import Console
    from rich.table import Table

    console = Console()
    table = Table(title="Model Evaluation Results")
    table.add_column("Model ID", style="cyan")
    table.add_column("Display Name")
    table.add_column("Pass", style="green")
    table.add_column("Latency s", justify="right")
    table.add_column("Error", style="red")
    for r in results:
        table.add_row(
            r.model_id,
            r.display_name,
            "✅" if r.success else "❌",
            f"{r.latency_seconds:.2f}",
            r.error or "",
        )
    console.print(table)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate models for a required substring in response.")
    p.add_argument("--models-file", type=Path, default=Path("models.txt"))
    p.add_argument("--prompt", default=PROMPT_DEFAULT)
    p.add_argument("--must-contain", default=REQUIRED_SUBSTRING_DEFAULT)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--strict", action="store_true", help="Exit non-zero if any model fails")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    ensure_dependencies()
    models = read_models(args.models_file)
    if not models:
        print("No models found in file.")
        return 1
    print(f"Loaded {len(models)} models. Evaluating...")
    results = evaluate_all(models, args.prompt, args.must_contain)
    render_table(results)
    passed = sum(1 for r in results if r.success)
    print(f"Passed: {passed}/{len(results)}")
    if args.output_dir:
        jsonl_path = write_jsonl(results, args.output_dir)
        summary_json, summary_txt = write_summaries(results, args.output_dir)
        print(f"Wrote JSONL results to {jsonl_path}")
        print(f"Wrote summary JSON to {summary_json}")
        print(f"Wrote summary text to {summary_txt}")
    if args.strict and passed < len(results):
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
