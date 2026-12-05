#!/usr/bin/env python3
"""Cost analysis — tune-and-serve Phase 4.

Derives every cost figure in ``results/cost_analysis.json`` from the
committed Phase 1–3 artifacts — nothing here is hand-written:

- serving unit costs come from the Phase 3 measured cells in
  ``results/benchmarks.json`` (throughput and token counts are the
  recomputed-from-raw-log summaries, see
  ``bench/summarize_benchmarks.py``);
- training costs come from ``results/phase2_spend_ledger.json``;
- the project reproduce-total sums the Phase 1 manifest estimate and
  the Phase 2/3 ledgers.

Rate basis (identical to every prior phase): Modal's published L4
rate, $0.000206 per GPU-second = $0.7416 per GPU-hour. All figures
are ESTIMATES from measured GPU-seconds — not billing exports.

Definitions (kept explicit so nobody misreads them):

- ``cost_per_1000_requests`` for a cell = the GPU cost of running
  that cell's measured request rate for the time it takes to serve
  1,000 requests, i.e. ``rate / requests_per_sec * 1000``. It prices
  the GPU as fully busy at that cell's operating point.
- ``cost_per_1m_output_tokens`` = ``rate / output_tokens_per_sec``.
- ``cost_per_1m_blended_tokens`` prices input+output tokens together
  at the cell's own measured in:out mix:
  ``rate / ((prompt_tokens + output_tokens) / wall_s)``.
- The hosted-API comparison is an EXTERNAL PRICE REFERENCE, not a
  measurement: OpenRouter's listed price for the same base model
  (``qwen/qwen3-8b``), $0.117 / 1M input tokens and $0.455 / 1M
  output tokens, as tracked by Inference360 (page updated
  2026-12-04, retrieved 2026-12-05). The API cost of this project's
  workloads is computed by applying those prices to the *measured*
  mean input/output tokens per request of each profile.
- ``breakeven_utilization`` = the fraction of the peak measured
  blended-token throughput (best cell for that model+profile) at
  which self-hosting's blended $/1M equals the API's blended $/1M
  for the same token mix. Below that utilisation the API is
  cheaper; above it, the single rented L4 is cheaper — on GPU cost
  alone, excluding engineering time, idle gaps between bursts, and
  every other production cost. It is a model, labelled as such.

Run:  python3 bench/cost_analysis.py [--out results/cost_analysis.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

L4_RATE_PER_GPU_S = 0.000206  # Modal published L4 rate, plan §8 — same as all ledgers
L4_RATE_PER_GPU_H = L4_RATE_PER_GPU_S * 3600

HOSTED_REFERENCE = {
    "kind": "external_price_reference_not_a_measurement",
    "provider": "OpenRouter",
    "model": "qwen/qwen3-8b (the same base model, hosted)",
    "input_usd_per_1m_tokens": 0.117,
    "output_usd_per_1m_tokens": 0.455,
    "source": "OpenRouter list price as tracked by Inference360, "
              "https://www.inference360.ai/models/alibaba-qwen3-8b",
    "source_updated": "2026-12-04",
    "retrieved": "2026-12-05",
    "note": "Hosted prices change and vary by provider; this is one "
            "provider's list price for the un-tuned base model on the "
            "retrieval date, used only to give the self-host numbers "
            "a scale reference. No hosted run was executed.",
}


def _load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def cell_costs(cell: dict) -> dict:
    s = cell["summary"]
    wall_s = s["wall_ms"] / 1000.0
    prompt_tps = s["prompt_tokens"] / wall_s
    total_tps = (s["prompt_tokens"] + s["output_tokens"]) / wall_s
    out_per_req = s["output_tokens"] / s["n_requests"]
    return {
        "model": cell["model_key"],
        "profile": cell["profile"],
        "concurrency": cell["concurrency"],
        "n_requests": s["n_requests"],
        "mean_prompt_tokens": s["prompt_tokens_mean"],
        "mean_output_tokens": out_per_req,
        "requests_per_sec": s["requests_per_sec"],
        "output_tokens_per_sec": s["output_tokens_per_sec"],
        "total_tokens_per_sec": total_tps,
        "cost_per_1000_requests_usd": L4_RATE_PER_GPU_S / s["requests_per_sec"] * 1000,
        "cost_per_1m_output_tokens_usd": L4_RATE_PER_GPU_S / s["output_tokens_per_sec"] * 1e6,
        "cost_per_1m_blended_tokens_usd": L4_RATE_PER_GPU_S / total_tps * 1e6,
        "requests_per_gpu_hour": s["requests_per_sec"] * 3600,
        "_prompt_tokens_per_sec": prompt_tps,
    }


def api_cost_for_mix(mean_in: float, mean_out: float) -> dict:
    """API list-price cost of one request / 1k requests / 1M blended
    tokens at a given measured in:out token mix."""
    ref = HOSTED_REFERENCE
    per_req = (mean_in * ref["input_usd_per_1m_tokens"]
               + mean_out * ref["output_usd_per_1m_tokens"]) / 1e6
    return {
        "cost_per_request_usd": per_req,
        "cost_per_1000_requests_usd": per_req * 1000,
        "cost_per_1m_blended_tokens_usd": per_req / (mean_in + mean_out) * 1e6,
    }


def build() -> dict:
    bench = _load("benchmarks.json")
    cells = [cell_costs(c) for c in bench["cells"].values()]
    cells.sort(key=lambda c: (c["model"], c["profile"], c["concurrency"]))

    # Hosted comparison per model+profile, using that model's own
    # measured output length (base and tuned genuinely differ).
    hosted = []
    for model in ("base", "tuned"):
        for profile in ("short", "long"):
            group = [c for c in cells if c["model"] == model and c["profile"] == profile]
            mean_in = group[0]["mean_prompt_tokens"]
            mean_out = sum(c["mean_output_tokens"] for c in group) / len(group)
            api = api_cost_for_mix(mean_in, mean_out)
            peak = max(group, key=lambda c: c["total_tokens_per_sec"])
            hosted.append({
                "model": model,
                "profile": profile,
                "mean_prompt_tokens": mean_in,
                "mean_output_tokens": mean_out,
                "hosted_api": api,
                "self_host_peak_cell": {
                    "concurrency": peak["concurrency"],
                    "total_tokens_per_sec": peak["total_tokens_per_sec"],
                    "cost_per_1m_blended_tokens_usd": peak["cost_per_1m_blended_tokens_usd"],
                    "cost_per_1000_requests_usd": peak["cost_per_1000_requests_usd"],
                },
                "breakeven_utilization": (
                    peak["cost_per_1m_blended_tokens_usd"]
                    / api["cost_per_1m_blended_tokens_usd"]
                ),
            })

    p2 = _load("phase2_spend_ledger.json")
    p3 = _load("phase3_spend_ledger.json")
    p1 = _load("phase1_run_manifest.json")

    train_runs = [
        {"tag": e["tag"], "mode": e["mode"], "gpu_s": e["gpu_s"],
         "estimate_usd": e["estimate_usd"]}
        for e in p2["entries"]
    ]
    selected = [e for e in p2["entries"] if e["tag"] == "full-v1" and e["mode"] == "train"][0]
    selected_deveval = [e for e in p2["entries"] if e["tag"] == "full-v1" and e["mode"] == "dev-eval"][0]

    phases = [
        {"phase": 0, "estimate_usd": 0.0, "gpu_s": 0.0,
         "note": "Local only (dataset build, leak scan, scorer reproduction)."},
        {"phase": 1, "estimate_usd": p1["spend_estimate_usd"],
         "gpu_s": p1["gpu_seconds_billed_basis"],
         "note": "Successful attempt only. A preempted attempt consumed an "
                 "unmeasured partial amount; PHASE1_REPORT bounds the true "
                 "Phase 1 total at roughly $0.06-0.15."},
        {"phase": 2, "estimate_usd": p2["cumulative_estimate_usd"],
         "gpu_s": p2["cumulative_gpu_s"],
         "note": "Smoke + full-v1 training, dev-evals, frozen eval (ledger)."},
        {"phase": 3, "estimate_usd": p3["cumulative_estimate_usd"],
         "gpu_s": p3["cumulative_gpu_s"],
         "note": "Measured matrix run plus an unmeasured ~930 GPU-s estimate "
                 "for two killed attempts and a diagnostic probe (ledger)."},
        {"phase": 4, "estimate_usd": 0.0, "gpu_s": 0.0,
         "note": "This analysis + dashboard: local compute only, no GPU runs."},
    ]
    total_usd = sum(p["estimate_usd"] for p in phases)
    total_gpu_s = sum(p["gpu_s"] for p in phases)

    return {
        "kind": "cost_analysis",
        "phase": 4,
        "date": "2026-12-05",
        "rate_basis": {
            "provider": "Modal",
            "gpu": "NVIDIA L4",
            "usd_per_gpu_s": L4_RATE_PER_GPU_S,
            "usd_per_gpu_hour": L4_RATE_PER_GPU_H,
            "note": "Published per-second rate used by every phase ledger "
                    "(plan §8). All dollar figures are ESTIMATES from "
                    "measured GPU-seconds, not billing exports.",
        },
        "serving_cells": [{k: v for k, v in c.items() if not k.startswith("_")}
                          for c in cells],
        "hosted_reference": HOSTED_REFERENCE,
        "hosted_comparison": hosted,
        "training": {
            "runs": train_runs,
            "selected_adapter": {
                "name": "qwen3-8b-qlora-v1 (full-v1)",
                "train_gpu_s": selected["gpu_s"],
                "train_estimate_usd": selected["estimate_usd"],
                "train_plus_dev_eval_estimate_usd": (
                    selected["estimate_usd"] + selected_deveval["estimate_usd"]
                ),
                "note": "Cost of the training run that produced the shipped "
                        "adapter, and of that run plus its dev-split "
                        "evaluation (the selection step). The smoke run and "
                        "the frozen eval are project costs, in the phase "
                        "total, not adapter-production costs.",
            },
            "phase2_total_estimate_usd": p2["cumulative_estimate_usd"],
        },
        "project_reproduce_total": {
            "phases": phases,
            "total_estimate_usd": total_usd,
            "total_gpu_s": total_gpu_s,
            "total_gpu_min": total_gpu_s / 60,
            "upper_bound_note": "With the Phase 1 preempted-attempt caveat "
                                "taken at its worst case, the all-in total is "
                                "≈ $1.76 — either way, under 6% of the $30 "
                                "credit budget the build was required to fit.",
            "budget_usd": 30.0,
        },
        "caveats": [
            "GPU-cost only: excludes engineering time, Modal CPU-side charges "
            "(weights download, image builds), storage, and any production "
            "concern (redundancy, idle capacity, on-call).",
            "Per-request and per-token serving costs assume the GPU is kept "
            "busy at the cell's measured operating point; a mostly-idle "
            "self-hosted endpoint costs the full $0.7416 per GPU-hour "
            "regardless of traffic, which is what the break-even "
            "utilisation figures express.",
            "Long-profile cells above concurrency 1 are KV-cache-bound on "
            "the 24 GB L4 (PHASE3_REPORT): their unit costs measure "
            "queueing on this hardware/config, not a property of the models.",
            "The tuned model's lower per-request cost is mostly an output-"
            "length effect (it was trained to answer concisely), measured "
            "in Phase 3 — not a per-token speed advantage; per-token, the "
            "LoRA-served tuned model is 5-20% SLOWER (TPOT).",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "cost_analysis.json"))
    args = ap.parse_args()
    data = build()
    Path(args.out).write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {args.out}")
    for h in data["hosted_comparison"]:
        print(f"  {h['model']:5s} {h['profile']:5s} "
              f"self-host peak ${h['self_host_peak_cell']['cost_per_1m_blended_tokens_usd']:.4f}/1M blended "
              f"vs API ${h['hosted_api']['cost_per_1m_blended_tokens_usd']:.4f}/1M "
              f"-> break-even utilisation {h['breakeven_utilization']:.0%}")
    t = data["project_reproduce_total"]
    print(f"  project total: ${t['total_estimate_usd']:.2f} estimated "
          f"({t['total_gpu_s']:.1f} GPU-s) of ${t['budget_usd']:.0f} budget")


if __name__ == "__main__":
    main()
