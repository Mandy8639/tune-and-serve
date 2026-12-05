#!/usr/bin/env python3
"""Build the dashboard's frozen data snapshot — tune-and-serve Phase 4.

Reads the committed result JSONs (scorecard, benchmark matrix, cost
analysis) and writes ``dashboard/src/data.json``, which Vite bundles
into the static site in ``docs/`` at build time. The published
dashboard therefore has NO runtime dependency: no fetch, no API, no
live endpoint — it renders exactly the numbers committed in
``results/``, and rebuilding this snapshot is the only way they
change.

Run:  python3 bench/build_dashboard_data.py
Then: cd dashboard && npm run build   (emits ../docs)
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "dashboard" / "src" / "data.json"


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def r3(x: float) -> float:
    return round(x, 3)


def main() -> None:
    score = _load("base_vs_tuned_scorecard.json")
    bench = _load("benchmarks.json")
    cost = _load("cost_analysis.json")
    manifest3 = _load("phase3_run_manifest.json")

    overall = score["overall"]
    eval_section = {
        "overall": {
            "base": {k: r3(v) if isinstance(v, float) else v
                     for k, v in overall["base"].items()},
            "tuned": {k: r3(v) if isinstance(v, float) else v
                      for k, v in overall["tuned"].items()},
            "delta": {k: r3(v) if isinstance(v, float) else v
                      for k, v in overall["delta"].items()},
        },
        "per_class": {
            name: {
                "n": c["n"],
                "primary_metric": c["primary_metric_name"],
                "base": r3(c["base"][c["primary_metric_name"]]),
                "tuned": r3(c["tuned"][c["primary_metric_name"]]),
                "delta": r3(c["delta"][c["primary_metric_name"]]),
                "regressions": c["regressions"],
                "base_source_support": r3(c["base"]["source_support"]),
                "tuned_source_support": r3(c["tuned"]["source_support"]),
            }
            for name, c in score["per_class"].items()
        },
        "regressions": score["regressions"],
    }

    cells = []
    for c in bench["cells"].values():
        s = c["summary"]
        cells.append({
            "model": c["model_key"],
            "profile": c["profile"],
            "concurrency": c["concurrency"],
            "ttft_p50_ms": round(s["ttft_p50_ms"]),
            "ttft_p95_ms": round(s["ttft_p95_ms"]),
            "latency_p50_ms": round(s["latency_p50_ms"]),
            "latency_p95_ms": round(s["latency_p95_ms"]),
            "tpot_ms": r3(s["tpot_ms"]),
            "output_tokens_per_sec": r3(s["output_tokens_per_sec"]),
            "requests_per_sec": r3(s["requests_per_sec"]),
            "error_rate": s["error_rate"],
            "mean_prompt_tokens": round(s["prompt_tokens_mean"]),
            "mean_output_tokens": r3(s["output_tokens"] / s["n_requests"]),
        })
    cells.sort(key=lambda c: (c["profile"], c["model"], c["concurrency"]))

    cost_cells = {
        (c["model"], c["profile"], c["concurrency"]): c
        for c in cost["serving_cells"]
    }
    for c in cells:
        cc = cost_cells[(c["model"], c["profile"], c["concurrency"])]
        c["cost_per_1000_requests_usd"] = round(cc["cost_per_1000_requests_usd"], 4)
        c["cost_per_1m_blended_tokens_usd"] = round(cc["cost_per_1m_blended_tokens_usd"], 4)

    env = bench["environment"]
    data = {
        "generated_from": "results/ committed JSONs via bench/build_dashboard_data.py",
        "run_date": "2026-12-05",
        "eval": eval_section,
        "benchmarks": {
            "environment": {
                "gpu": env["gpu"],
                "vllm_version": env["vllm_version"],
                "model": env["model"],
                "adapter": env["adapter"]["name"],
                "total_requests": sum(c["n_requests"] for c in bench["cells"].values()),
                "total_errors": sum(c["summary"]["n_errors"] for c in bench["cells"].values()),
                "serve_command": env["serve_command"],
            },
            "cells": cells,
        },
        "cost": {
            "rate": cost["rate_basis"],
            "hosted_reference": cost["hosted_reference"],
            "hosted_comparison": cost["hosted_comparison"],
            "training": cost["training"],
            "project_total": cost["project_reproduce_total"],
            "caveats": cost["caveats"],
        },
        "phase3_manifest_gpu": manifest3.get("environment", {}).get("gpu"),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
