#!/usr/bin/env python3
"""Recompute results/benchmarks.json from the Phase 3 raw cell logs.

House rule: published numbers are recomputed from raw logs, never
hand-written. This reads bench/raw/phase3_*.json, recomputes every
cell summary from its per-request records with
load_harness.summarize_run (and refuses to publish if a recomputed
summary disagrees with the one stored in the raw log), then emits
the matrix plus the base-vs-tuned comparison (tuned minus base per
profile x concurrency). The environment block is copied from
results/phase3_run_manifest.json when present.

Usage:  .venv/bin/python bench/summarize_benchmarks.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import load_harness  # noqa: E402

COMPARE_KEYS = [
    "ttft_p50_ms", "ttft_p95_ms", "latency_p50_ms", "latency_p95_ms",
    "tpot_ms", "output_tokens_per_sec", "requests_per_sec", "error_rate",
]


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, 1e-9 * max(abs(a), abs(b)))


def build_benchmarks(raw_dir: Path, manifest_path: Path) -> dict:
    cells = {}
    for path in sorted(raw_dir.glob("phase3_*.json")):
        payload = json.loads(path.read_text())
        stored = payload["summary"]
        recomputed = load_harness.summarize_run(
            payload["records"], stored["wall_ms"])
        for key, value in recomputed.items():
            if not _close(float(value), float(stored[key])):
                raise SystemExit(
                    f"{path.name}: recomputed summary disagrees with the "
                    f"stored one on {key}: {value} vs {stored[key]} — "
                    "refusing to publish.")
        cells[payload["cell"]] = {
            "model_key": payload["model_key"],
            "served_model_name": payload["served_model_name"],
            "profile": payload["profile"],
            "concurrency": payload["concurrency"],
            "n_requests": payload["n_requests"],
            "summary": recomputed,
        }
    expected = {c["cell"] for c in load_harness.phase3_cells()}
    if set(cells) != expected:
        raise SystemExit(
            f"cell set mismatch: missing {sorted(expected - set(cells))}, "
            f"unexpected {sorted(set(cells) - expected)}")

    comparison = []
    for profile in ("short", "long"):
        for conc in load_harness.PHASE3_CONCURRENCY:
            base = cells[f"phase3_base_{profile}_c{conc}"]["summary"]
            tuned = cells[f"phase3_tuned_{profile}_c{conc}"]["summary"]
            comparison.append({
                "profile": profile,
                "concurrency": conc,
                "base": {k: base[k] for k in COMPARE_KEYS},
                "tuned": {k: tuned[k] for k in COMPARE_KEYS},
                "delta_tuned_minus_base": {
                    k: tuned[k] - base[k] for k in COMPARE_KEYS},
            })

    out = {
        "kind": "benchmark_matrix",
        "phase": 3,
        "note": ("Phase 3 serving benchmark matrix: base Qwen3-8B vs "
                 "the Phase 2 QLoRA adapter served as a LoRA module, "
                 "one vLLM 0.34.0 server, Modal L4. Summaries are "
                 "recomputed from bench/raw/phase3_*.json by "
                 "bench/summarize_benchmarks.py — never hand-written. "
                 "See PHASE3_REPORT.md for methodology and the "
                 "descoped Phase 0 configurations (FP8/AWQ/prefix "
                 "caching/merged) that did NOT run."),
        "cells": cells,
        "comparison": comparison,
    }
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        out["environment"] = manifest.get("environment")
        out["run_timings"] = manifest.get("timings")
        out["spend_estimate_usd"] = manifest.get("spend_estimate_usd")
    return out


def main() -> int:
    out = build_benchmarks(ROOT / "bench" / "raw",
                           ROOT / "results" / "phase3_run_manifest.json")
    path = ROOT / "results" / "benchmarks.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(out['cells'])} cells, "
          f"{len(out['comparison'])} comparison rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
