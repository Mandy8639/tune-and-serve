#!/usr/bin/env python3
"""Load harness for the vLLM benchmark matrix (Phases 1 and 3).

=====================================================================
STATUS: load generation implemented in Phase 1 and executed as a
SMOKE benchmark (base bf16 config, concurrency 1 and 8, 16 prompts)
against the live endpoint — see PHASE1_REPORT.md. Phase 3 (executed
Dec 5, 2026 — see PHASE3_REPORT.md) runs the matrix defined by
phase3_cells(): base vs LoRA-served tuned x {short, long} prompt
profiles x concurrency {1, 4, 8, 16, 32} = 20 cells, driven on
Modal by bench/modal_phase3.py. The wider Phase 0 plan matrix
(FP8 / AWQ / prefix-caching / merged-weights cells) was descoped
from Phase 3 and remains unrun — no number in this repo comes
from those configurations.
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
    server provides one, else from counting content chunks. Prompt
    tokens come from the same usage block (None when absent).
    """
    ttft_ms = None
    content_chunks = 0
    usage_tokens = None
    prompt_tokens = None
    for elapsed, payload in events:
        if not payload:
            continue
        usage = payload.get("usage") or {}
        if usage.get("completion_tokens"):
            usage_tokens = int(usage["completion_tokens"])
        if usage.get("prompt_tokens"):
            prompt_tokens = int(usage["prompt_tokens"])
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
        "prompt_tokens": prompt_tokens,
    }


def summarize_run(records: list, wall_ms: float) -> dict:
    """Aggregate per-request records into a run summary (pure).

    TPOT is the mean over successful requests with >1 output token of
    (total - TTFT) / (tokens - 1). Throughput uses the run's wall
    clock, so concurrency is priced in honestly. Latency percentiles
    are over successful requests' end-to-end total_ms; prompt-token
    stats cover successful requests whose usage block reported them.
    """
    ok = [r for r in records if not r.get("error")]
    ttfts = [r["ttft_ms"] for r in ok if r.get("ttft_ms") is not None]
    totals = [r["total_ms"] for r in ok if r.get("total_ms") is not None]
    tpots = [
        (r["total_ms"] - r["ttft_ms"]) / (r["output_tokens"] - 1)
        for r in ok
        if r.get("ttft_ms") is not None and r.get("output_tokens", 0) > 1
    ]
    prompt_toks = [r["prompt_tokens"] for r in ok
                   if r.get("prompt_tokens") is not None]
    total_tokens = sum(r.get("output_tokens", 0) for r in ok)
    wall_s = wall_ms / 1000.0
    return {
        "n_requests": len(records),
        "n_errors": len(records) - len(ok),
        "error_rate": (len(records) - len(ok)) / len(records) if records else 0.0,
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "latency_p50_ms": percentile(totals, 50),
        "latency_p95_ms": percentile(totals, 95),
        "tpot_ms": sum(tpots) / len(tpots) if tpots else 0.0,
        "output_tokens": total_tokens,
        "prompt_tokens": sum(prompt_toks),
        "prompt_tokens_mean": (sum(prompt_toks) / len(prompt_toks)
                               if prompt_toks else 0.0),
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
            "prompt_tokens": None,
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


# ---------------------------------------------------------------------
# Phase 3 matrix: prompt profiles + cell plan.
# ---------------------------------------------------------------------

PHASE3_CONCURRENCY = [1, 4, 8, 16, 32]
PHASE3_REQUESTS = {"short": 96, "long": 64}
PHASE3_LONG_TARGET_TOKENS = 4400
PHASE3_MODELS = {"base": "qwen3-8b-base", "tuned": "qwen3-8b-tuned"}


def phase3_cells() -> list:
    """The executed Phase 3 matrix as concrete cell descriptors (pure).

    2 models (base, LoRA-served tuned) x 2 prompt profiles (short =
    frozen-eval prompt shape, long = multi-document context) x 5
    concurrency levels = 20 cells. Cell order pairs base and tuned
    adjacently at each (profile, concurrency) for a fair comparison.
    """
    cells = []
    for profile in ("short", "long"):
        for conc in PHASE3_CONCURRENCY:
            for model_key in ("base", "tuned"):
                cells.append({
                    "cell": f"phase3_{model_key}_{profile}_c{conc}",
                    "model_key": model_key,
                    "served_model_name": PHASE3_MODELS[model_key],
                    "profile": profile,
                    "concurrency": conc,
                    "n_requests": PHASE3_REQUESTS[profile],
                })
    return cells


def long_context_prompts(n: int = 64, target_tokens: int = PHASE3_LONG_TARGET_TOKENS,
                         count_tokens=None) -> list:
    """Long-context prompts: eval questions over a stuffed corpus context.

    Same system prompt and user-prompt shape as the frozen eval, but
    the Retrieved-documents section carries whole-corpus document
    blocks (every fact, not the retriever's top-3) accumulated in a
    deterministic per-prompt rotation until the context reaches
    ``target_tokens``. This is a serving workload (the RAG
    long-context shape), NOT a scored eval — completions are never
    graded. ``count_tokens`` maps text -> token count; the Modal
    driver passes the model's real tokenizer, the default is a
    chars/3.6 estimate used only by local tests.
    """
    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval  # noqa: E402  (repo-local module)

    if count_tokens is None:
        def count_tokens(text):  # rough local estimate; see docstring
            return max(1, round(len(text) / 3.6))
    questions = json.loads(
        (ROOT / "data" / "eval_set.json").read_text())["questions"][:n]
    docs = sorted(
        json.loads((ROOT / "data" / "corpus.json").read_text())["docs"],
        key=lambda d: d["id"])
    prompts = []
    for i, q in enumerate(questions):
        offset = (i * 5) % len(docs)
        ordered = docs[offset:] + docs[:offset]
        blocks, total, j = [], 0, 0
        while total < target_tokens:
            block = run_eval._doc_block(ordered[j % len(ordered)],
                                        max_facts=1000)
            blocks.append(block)
            total += count_tokens(block) + 1  # +1 for the joining newline
            j += 1
        context = "\n".join(blocks)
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
                             "16 eval prompts.")
    parser.add_argument("--phase3", action="store_true",
                        help="Run the executed Phase 3 matrix (phase3_cells(): "
                             "base + tuned x short/long x concurrency "
                             "1/4/8/16/32) against --endpoint, which must "
                             "serve both qwen3-8b-base and qwen3-8b-tuned.")
    parser.add_argument("--out-dir", default=str(HERE / "raw"))
    args = parser.parse_args(argv)

    matrix = load_matrix(Path(args.config))
    plan = run_plan(matrix)
    print(f"benchmark plan (config file): {len(matrix['configurations'])} "
          f"configurations x {len(matrix['concurrency_sweep'])} concurrency "
          f"levels = {len(plan)} runs")
    if not args.endpoint:
        print("DRY RUN: no endpoint given. No benchmark run is claimed "
              "without --endpoint.")
        return 0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase3:
        prompts_by_profile = {
            "short": eval_prompts(PHASE3_REQUESTS["short"]),
            "long": long_context_prompts(PHASE3_REQUESTS["long"]),
        }
        for cell in phase3_cells():
            records, summary = run_load(
                args.endpoint, cell["served_model_name"],
                prompts_by_profile[cell["profile"]], cell["concurrency"])
            payload = dict(cell)
            payload.update({
                "label": "Phase 3 matrix cell — see PHASE3_REPORT.md",
                "summary": summary, "records": records,
            })
            (out_dir / f"{cell['cell']}.json").write_text(json.dumps(
                payload, indent=1, sort_keys=True) + "\n")
            print(f"{cell['cell']}: ttft_p50={summary['ttft_p50_ms']:.0f}ms "
                  f"ttft_p95={summary['ttft_p95_ms']:.0f}ms "
                  f"tpot={summary['tpot_ms']:.1f}ms "
                  f"out_tok/s={summary['output_tokens_per_sec']:.1f} "
                  f"errors={summary['n_errors']}")
        return 0
    if not args.smoke:
        raise SystemExit(
            "Pass --smoke (Phase 1 subset) or --phase3 (the executed "
            "Phase 3 matrix) with --endpoint."
        )
    prompts = eval_prompts(16)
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
