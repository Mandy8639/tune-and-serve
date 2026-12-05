#!/usr/bin/env python3
"""Load harness for the vLLM benchmark matrix (Phases 1 and 3).

=====================================================================
STATUS: load generation implemented in Phase 1 and executed as a
SMOKE benchmark (base bf16 config, concurrency 1 and 8, 16 prompts)
against the live endpoint — see PHASE1_REPORT.md. The full Phase 3
matrix (6 configurations x concurrency 1/8/32/64) has NOT run; every
cell becomes a claim only after its raw log lands in bench/raw/ with
its environment manifest (plan §3).
=====================================================================

Behaviour: stream chat completions from the vLLM endpoint (SSE),
record per-request TTFT (time to first content token), total latency
and output tokens into bench/raw/, and summarise with the pure
functions below (percentiles, TPOT, throughput, error rate) so the
numbers in results/ are recomputed from raw logs, never hand-written.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_matrix(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyYAML is required to read the benchmark matrix") from exc
    return yaml.safe_load(path.read_text())


def run_plan(matrix: dict) -> list[dict]:
    """Expand the matrix into the concrete list of runs (pure, testable)."""
    runs = []
    for cfg in matrix["configurations"]:
        for conc in matrix["concurrency_sweep"]:
            runs.append({"config": cfg["name"], "concurrency": conc})
    return runs


# ---------------------------------------------------------------------
# Pure metric helpers (unit-tested).
# ---------------------------------------------------------------------

def percentile(values, pct: float) -> float:
    """Nearest-rank percentile; 0.0 on an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * pct // 100))  # ceil(pct/100 * n)
    return float(ordered[min(rank, len(ordered)) - 1])


def parse_sse_line(line: str):
    """Parse one SSE line to its JSON payload, or None.

    Returns None for keep-alives, non-data lines, and the [DONE]
    sentinel; raises nothing — a malformed data line also yields None
    (the stream-metrics extractor counts content, not parse errors).
    """
    line = (line or "").strip()
    if not line.startswith("data:"):
        return None
    data = line[len("data:"):].strip()
    if not data or data == "[DONE]":
        return None
    try:
        return json.loads(data)
    except json.JSONDecodeError:
        return None


def extract_stream_metrics(events, total_ms: float) -> dict:
    """Per-request metrics from timestamped SSE payloads (pure).

    ``events`` is a list of (elapsed_ms, payload-or-None) in arrival
    order. TTFT is the arrival time of the first chunk carrying
    content; output tokens come from the final usage block when the
    server provides one, else from counting content chunks.
    """
    ttft_ms = None
    content_chunks = 0
    usage_tokens = None
    for elapsed, payload in events:
        if not payload:
            continue
        usage = payload.get("usage") or {}
        if usage.get("completion_tokens"):
            usage_tokens = int(usage["completion_tokens"])
        choices = payload.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                content_chunks += 1
                if ttft_ms is None:
                    ttft_ms = elapsed
    return {
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "output_tokens": usage_tokens if usage_tokens is not None else content_chunks,
    }


def summarize_run(records: list, wall_ms: float) -> dict:
    """Aggregate per-request records into a run summary (pure).

    TPOT is the mean over successful requests with >1 output token of
    (total - TTFT) / (tokens - 1). Throughput uses the run's wall
    clock, so concurrency is priced in honestly.
    """
    ok = [r for r in records if not r.get("error")]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    tpots = [
        (r["total_ms"] - r["ttft_ms"]) / (r["output_tokens"] - 1)
        for r in ok
        if r.get("ttft_ms") is not None and r.get("output_tokens", 0) > 1
    ]
    total_tokens = sum(r.get("output_tokens", 0) for r in ok)
    wall_s = wall_ms / 1000.0
    return {
        "n_requests": len(records),
        "n_errors": len(records) - len(ok),
        "error_rate": (len(records) - len(ok)) / len(records) if records else 0.0,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "tpot_ms": sum(tpots) / len(tpots) if tpots else 0.0,
        "output_tokens": total_tokens,
        "output_tokens_per_sec": total_tokens / wall_s if wall_s else 0.0,
        "requests_per_sec": len(ok) / wall_s if wall_s else 0.0,
        "wall_ms": wall_ms,
    }


# ---------------------------------------------------------------------
# Streaming client + load driver.
# ---------------------------------------------------------------------

def stream_completion(endpoint: str, model: str, messages: list,
                      max_tokens: int = 256, temperature: float = 0.0,
                      seed: int = 42, timeout: float = 300.0) -> dict:
    """One streaming chat completion; returns a per-request record."""
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    events = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                elapsed = (time.monotonic() - started) * 1000
                events.append((elapsed, parse_sse_line(raw.decode("utf-8", "replace"))))
        total_ms = (time.monotonic() - started) * 1000
        record = extract_stream_metrics(events, total_ms)
        record["error"] = None
        return record
    except Exception as exc:  # recorded, not hidden — error_rate is a metric
        return {
            "ttft_ms": None,
            "total_ms": (time.monotonic() - started) * 1000,
            "output_tokens": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def run_load(endpoint: str, model: str, prompts: list, concurrency: int,
             max_tokens: int = 256) -> tuple:
    """Drive ``prompts`` (message lists) at the given concurrency.

    Returns (records, summary). Each prompt is sent exactly once.
    """
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        records = list(pool.map(
            lambda msgs: stream_completion(endpoint, model, msgs,
                                           max_tokens=max_tokens),
            prompts,
        ))
    wall_ms = (time.monotonic() - started) * 1000
    return records, summarize_run(records, wall_ms)


def eval_prompts(n: int = 16) -> list:
    """First ``n`` eval prompts as message lists (the bench prompt mix)."""
    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval  # noqa: E402  (repo-local module)

    questions = json.loads((ROOT / "data" / "eval_set.json").read_text())["questions"][:n]
    docs = json.loads((ROOT / "data" / "corpus.json").read_text())["docs"]
    prompts = []
    for q in questions:
        context = run_eval.retrieve_context(q, docs)
        prompts.append([
            {"role": "system", "content": run_eval.SYSTEM_PROMPT},
            {"role": "user", "content": run_eval.build_user_prompt(q, context)},
        ])
    return prompts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "configs" / "benchmark_matrix.yaml"))
    parser.add_argument("--endpoint", default=None,
                        help="Base URL of the live vLLM endpoint.")
    parser.add_argument("--model", default="qwen3-8b-base")
    parser.add_argument("--smoke", action="store_true",
                        help="Smoke subset: base bf16 at concurrency 1 and 8, "
                             "16 eval prompts. The full matrix is Phase 3.")
    parser.add_argument("--out-dir", default=str(HERE / "raw"))
    args = parser.parse_args(argv)

    matrix = load_matrix(Path(args.config))
    plan = run_plan(matrix)
    print(f"benchmark plan: {len(matrix['configurations'])} configurations "
          f"x {len(matrix['concurrency_sweep'])} concurrency levels "
          f"= {len(plan)} runs")
    for r in plan:
        print(f"  {r['config']:26s} concurrency={r['concurrency']}")
    if not args.endpoint:
        print("DRY RUN: no endpoint given. No benchmark run is claimed "
              "without --endpoint.")
        return 0
    if not args.smoke:
        raise SystemExit(
            "Only --smoke is implemented in Phase 1; the full matrix "
            "driver is Phase 3 work."
        )
    prompts = eval_prompts(16)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for conc in (1, 8):
        records, summary = run_load(args.endpoint, args.model, prompts, conc)
        name = f"smoke_base_bf16_c{conc}"
        (out_dir / f"{name}.json").write_text(json.dumps(
            {"run": name, "config": "base_bf16", "concurrency": conc,
             "label": "smoke — Phase 1 subset, not the Phase 3 matrix",
             "summary": summary, "records": records},
            indent=1, sort_keys=True) + "\n")
        print(f"{name}: ttft_p50={summary['ttft_p50_ms']:.0f}ms "
              f"ttft_p95={summary['ttft_p95_ms']:.0f}ms "
              f"tpot={summary['tpot_ms']:.1f}ms "
              f"out_tok/s={summary['output_tokens_per_sec']:.1f} "
              f"errors={summary['n_errors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
