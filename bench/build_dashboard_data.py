#!/usr/bin/env python3
"""Build the dashboard's frozen data snapshot — tune-and-serve Phases 4 + 8a.

Reads the committed result JSONs (scorecard, benchmark matrix, cost
analysis, and the Phase 5–7 scale-up artifacts) and writes
``dashboard/src/data.json``, which Vite bundles into the static site
in ``docs/`` at build time. The published dashboard therefore has NO
runtime dependency: no fetch, no API, no live endpoint — it renders
exactly the numbers committed in ``results/``, and rebuilding this
snapshot is the only way they change.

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


def _load_repo(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def r3(x: float) -> float:
    return round(x, 3)


SYSTEM_LABELS = {
    "base_qwen3_8b": "Qwen3-8B base",
    "tuned_qwen3_8b": "Qwen3-8B tuned (v1 data)",
    "base_qwen3_32b": "Qwen3-32B base",
    "tuned_qwen3_32b": "Qwen3-32B tuned (v2 data)",
}


def _cell7(c: dict) -> dict:
    s = c["summary"]
    return {
        "model": c["model_key"],
        "concurrency": c["concurrency"],
        "ttft_p50_ms": round(s["ttft_p50_ms"]),
        "latency_p50_ms": round(s["latency_p50_ms"]),
        "tpot_ms": r3(s["tpot_ms"]),
        "output_tokens_per_sec": r3(s["output_tokens_per_sec"]),
        "error_rate": s["error_rate"],
    }


def build_scaleup() -> dict:
    """Phase 5–7 scale-up snapshot (dashboard v2, Phase 8a)."""
    scaling = _load("scaling_comparison.json")
    s8 = _load("base_vs_tuned_scorecard.json")
    s32 = _load("base_vs_tuned_32b_scorecard.json")
    md_support = {
        "base_qwen3_8b": s8["per_class"]["multi_doc"]["base"]["source_support"],
        "tuned_qwen3_8b": s8["per_class"]["multi_doc"]["tuned"]["source_support"],
        "base_qwen3_32b": s32["per_class"]["multi_doc"]["base"]["source_support"],
        "tuned_qwen3_32b": s32["per_class"]["multi_doc"]["tuned"]["source_support"],
    }
    systems = []
    for sys_ in scaling["systems"]:
        key = sys_["system"]
        o = sys_["overall"]
        systems.append({
            "key": key,
            "label": SYSTEM_LABELS[key],
            "correctness": r3(o["correctness"]),
            "source_support": r3(o["source_support"]),
            "abstention_f1": r3(o["abstention_f1"]),
            "abstention_precision": r3(o["abstention_precision"]),
            "verdict_accuracy": r3(o["verdict_accuracy"]),
            "permission_leaks": o["permission_leaks"],
            "multi_doc_support": r3(md_support[key]),
            "per_class": {
                name: {"metric": c["metric"], "n": c["n"], "value": r3(c["value"])}
                for name, c in sys_["per_class_primary"].items()
            },
        })
    scorecard4 = {
        "note": scaling["note"],
        "systems": systems,
        "regressions_8b": s8["regressions"],
        "regressions_32b": s32["regressions"],
    }

    # ---- dataset v2 (Phase 5) ----
    dstats = _load_repo("dataset/dataset_v2_stats.json")
    scan = _load_repo("dataset/leak_scan_v2_report.json")
    dataset_v2 = {
        "total": dstats["total"],
        "train": dstats["train"],
        "dev": dstats["dev"],
        "by_class_total": dstats["by_class_total"],
        "by_class_train": dstats["by_class_train"],
        "by_class_dev": dstats["by_class_dev"],
        "tool_call_verdicts_total": dstats["tool_call_verdicts_total"],
        "leak_scan": {
            "passed": scan["passed"],
            "n_records": scan["n_records"],
            "n_eval_questions": scan["n_eval_questions"],
            "n_eval_corpus_docs": scan["n_eval_corpus_docs"],
            "n_forbidden_terms": scan["n_forbidden_terms"],
            "forbidden_hits": len(scan["forbidden_hits"]),
            "exact_question_duplicates": len(scan["exact_question_duplicates"]),
            "question_8gram_overlaps": len(scan["question_8gram_overlaps"]),
            "content_8gram_overlaps": len(scan["content_8gram_overlaps"]),
            "eval_question_substring_hits": len(scan["eval_question_substring_hits"]),
            "shared_question_5grams": scan["shared_question_5grams"],
            "shared_content_5grams": scan["shared_content_5grams"],
        },
        # The shipped scan report holds only the final passing run; the
        # first run's failure counts are recorded in PHASE5_REPORT.md.
        "first_scan_failure": {
            "forbidden_hits": 4,
            "question_8gram_overlaps": 110,
            "content_8gram_overlaps": 1095,
            "source": "PHASE5_REPORT.md",
        },
    }

    # ---- FSDP scaling measurement (Phase 6b) ----
    def fsdp_arm(run: str) -> dict:
        m = _load_repo(f"train/runs/{run}/train_manifest.json")
        t = m["train_output_metrics"]
        return {
            "gpus": m["gpu_count"],
            "gpu": m["gpu_requested"],
            "samples_per_sec": t["train_samples_per_second"],
            "train_runtime_s": round(t["train_runtime"], 1),
            "peak_memory_gb": m["max_memory_allocated_gb"],
            "dev_loss": round(m["final_dev_metrics"]["eval_loss"], 4),
            "gpu_function_s": m["gpu_function_s"],
        }

    arm1, arm2 = fsdp_arm("p6b-1gpu"), fsdp_arm("p6b-fsdp2")
    ratio = arm2["samples_per_sec"] / arm1["samples_per_sec"]
    fsdp = {
        "arms": [arm1, arm2],
        "throughput_ratio": round(ratio, 3),
        "efficiency_of_ideal_pct": round(100 * ratio / 2, 1),
        "memory_reduction_pct": round(
            100 * (arm1["peak_memory_gb"] - arm2["peak_memory_gb"]) / arm1["peak_memory_gb"], 1),
        "schedule": "identical shortened schedule on both arms: 1,600 dataset-v2 examples, "
                    "100 steps, effective batch 16, LoRA r16 bf16 (FSDP cannot shard "
                    "bitsandbytes-quantized weights, so both arms use the bf16 config)",
    }

    # ---- Phase 7 serving ----
    p7 = _load("phase7_benchmarks.json")
    cells7 = {name: _cell7(c) for name, c in p7["cells"].items()}

    qc = _load("quantization_comparison.json")
    comp_meta = [
        ("merge_control_merged_bf16_vs_lora_served", "Merge control",
         "tuned 8B, LoRA-served (Phase 3)", "tuned 8B, merged bf16"),
        ("fp8_vs_merged_bf16", "FP8 vs merged control",
         "tuned 8B, merged bf16", "tuned 8B, merged FP8"),
        ("awq_vs_merged_bf16", "AWQ vs merged control",
         "tuned 8B, merged bf16", "tuned 8B, AWQ W4A16"),
    ]
    comparisons = []
    for key, label, base_label, cand_label in comp_meta:
        v = qc["comparisons"][key]
        o = v["overall"]
        class_regs = []
        for cls, c in v["per_class"].items():
            for metric in c["regressions"]:
                class_regs.append({"class": cls, "metric": metric,
                                   "delta": r3(c["delta"][metric])})
        comparisons.append({
            "key": key, "label": label,
            "base_label": base_label, "candidate_label": cand_label,
            "base": {k: r3(x) if isinstance(x, float) else x for k, x in o["base"].items()},
            "candidate": {k: r3(x) if isinstance(x, float) else x for k, x in o["tuned"].items()},
            "delta": {k: r3(x) if isinstance(x, float) else x for k, x in o["delta"].items()},
            "regressions": o["regressions"],
            "class_regressions": class_regs,
        })
    quantization = {
        "comparisons": comparisons,
        "cells": [cells7[f"phase7_{m}_short_c{c}"]
                  for m in ("merged_bf16", "fp8", "awq") for c in (1, 8, 32)],
    }

    def ttft_ratio(off: str, on: str) -> float:
        return round(cells7[off]["ttft_p50_ms"] / cells7[on]["ttft_p50_ms"], 1)

    def thr_ratio(off: str, on: str) -> float:
        return round(cells7[on]["output_tokens_per_sec"] / cells7[off]["output_tokens_per_sec"], 1)

    prefix = {
        "shared_prefix_tokens": 4581,
        "cells": [cells7[f"phase7_prefix_{a}_c{c}"] for a in ("off", "on") for c in (8, 32)],
        "speedups": {
            "c8": {"ttft_x": ttft_ratio("phase7_prefix_off_c8", "phase7_prefix_on_c8"),
                   "throughput_x": thr_ratio("phase7_prefix_off_c8", "phase7_prefix_on_c8")},
            "c32": {"ttft_x": ttft_ratio("phase7_prefix_off_c32", "phase7_prefix_on_c32"),
                    "throughput_x": thr_ratio("phase7_prefix_off_c32", "phase7_prefix_on_c32")},
        },
    }
    serve32 = {
        "gpu": "A100-80GB",
        "cells": [cells7[f"phase7_{m}_short_c{c}"]
                  for m in ("base32", "tuned32") for c in (1, 8, 32)],
    }

    tr = p7["traffic_simulated"]

    def traffic_view(v: dict) -> dict:
        return {
            "n_requests": v["n_requests"],
            "n_errors": v["n_errors"],
            "error_rate": v["error_rate"],
            "latency_p50_ms": round(v["latency_p50_ms"]),
            "latency_p95_ms": round(v["latency_p95_ms"]),
            "ttft_p50_ms": round(v["ttft_p50_ms"]),
            "ttft_p95_ms": round(v["ttft_p95_ms"]),
            "slo_latency_le_5000ms": r3(v["slo"]["latency_le_5000ms"]),
            "slo_latency_le_10000ms": r3(v["slo"]["latency_le_10000ms"]),
            "slo_ttft_le_1000ms": r3(v["slo"]["ttft_le_1000ms"]),
        }

    traffic = {
        "simulated": True,
        "note": "SIMULATED production-shaped traffic: synthetic Poisson arrivals "
                "(lambda = 1.0/s, 1,800 s horizon, 85% short / 15% long prompt mix) "
                "against a local vLLM server. No real users exist; no production system.",
        "overall": traffic_view(tr["overall"]),
        "profiles": {name: traffic_view(v) for name, v in tr["profiles"].items()},
        "buckets": len(tr["buckets"]),
        "bucket_s": tr["bucket_s"],
    }

    # ---- final project cost: sum the phase ledgers ----
    cost = _load("cost_analysis.json")
    led6 = _load("phase6_spend_ledger.json")
    led7 = _load("phase7_spend_ledger.json")
    phases = [dict(p) for p in cost["project_reproduce_total"]["phases"]]
    phases.append({"phase": 5, "estimate_usd": 0.0, "gpu_s": 0.0,
                   "note": "Dataset v2 build + leak scan v2: local only, no GPU runs."})
    phases.append({"phase": 6, "estimate_usd": led6["cumulative_estimate_usd"],
                   "gpu_s": led6["cumulative_gpu_s"],
                   "note": "FSDP scaling pair, two 32B smokes, full 32B train, dev-evals, frozen eval (ledger)."})
    phases.append({"phase": 7, "estimate_usd": led7["cumulative_estimate_usd"],
                   "gpu_s": led7["cumulative_gpu_s"],
                   "note": "Measured stages only (ledger). Failed/superseded attempts add "
                           "≈ $0.15–0.85 (PHASE7_REPORT.md §7), putting the phase at ≈ $1.92–2.62."})
    phases.append({"phase": 8, "estimate_usd": 0.0, "gpu_s": 0.0,
                   "note": "Phase 8a dashboard v2 + write-up: local only. HF Hub publishing (8b) pending."})
    measured_total = round(sum(p["estimate_usd"] for p in phases), 2)
    project_cost = {
        "phases": phases,
        "total_gpu_s": round(sum(p["gpu_s"] for p in phases), 1),
        "measured_total_usd": measured_total,
        # Phase 7 attempts (≈ $0.15–0.85) on top of the measured-stage sum;
        # the Phase 1 preempted attempt's worst case adds ≈ $0.09 more.
        "all_in_range_usd": [round(measured_total + 0.15, 2), round(measured_total + 0.85, 2)],
        "worst_case_usd": round(measured_total + 0.85 + 0.09, 2),
        "cap_usd": 30.0,
    }

    return {
        "scorecard4": scorecard4,
        "dataset_v2": dataset_v2,
        "fsdp": fsdp,
        "quantization": quantization,
        "prefix": prefix,
        "serve32": serve32,
        "traffic": traffic,
        "project_cost": project_cost,
    }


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
        "scaleup": build_scaleup(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
