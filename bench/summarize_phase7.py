#!/usr/bin/env python3
"""Recompute results/phase7_benchmarks.json from the Phase 7 raw logs.

House rule (same as bench/summarize_benchmarks.py): published
numbers are recomputed from raw logs, never hand-written. Reads
bench/raw/phase7_*.json, recomputes every cell summary from its
per-request records with load_harness.summarize_run (and the
traffic summary with load_harness.summarize_traffic), refuses to
publish if a recomputed summary disagrees with the stored one, and
emits the cells plus the Phase 7 comparisons:

  * fp8 / awq vs the merged-bf16 control (same stage family);
  * fp8 / awq / merged-bf16 vs the Phase 3 LoRA-served tuned cells
    (results/benchmarks.json) — the serving-path reference;
  * prefix caching on vs off (shared-prefix profile);
  * the size curve: Phase 3 8B short cells beside the Phase 7 32B
    short cells.

Which cells are expected is driven by results/phase7_run_manifest
.json (stages that completed); a stage absent from the manifest is
listed under "not_run" instead of failing the build — a failed
cell stays unclaimed, per the phase rules.

Usage:  .venv/bin/python bench/summarize_phase7.py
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
TRAFFIC_FILE = "phase7_traffic_tuned8b.json"


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, 1e-9 * max(abs(a), abs(b)))


def _check_block(recomputed: dict, stored: dict, where: str):
    for key, value in recomputed.items():
        if isinstance(value, dict):
            _check_block(value, stored[key], f"{where}.{key}")
        elif isinstance(value, (int, float)):
            if not _close(float(value), float(stored[key])):
                raise SystemExit(
                    f"{where}: recomputed summary disagrees with the "
                    f"stored one on {key}: {value} vs {stored[key]} — "
                    "refusing to publish.")


def _delta(reference: dict, candidate: dict) -> dict:
    return {k: candidate[k] - reference[k] for k in COMPARE_KEYS}


def build_benchmarks(raw_dir: Path, manifest_path: Path,
                     phase3_path: Path) -> dict:
    manifest = (json.loads(manifest_path.read_text())
                if manifest_path.exists() else {"stages": {}})
    completed_stages = set(manifest.get("stages", {}))

    cells, traffic = {}, None
    for path in sorted(raw_dir.glob("phase7_*.json")):
        payload = json.loads(path.read_text())
        if path.name == TRAFFIC_FILE:
            recomputed = load_harness.summarize_traffic(
                payload["records"], payload["summary"]["overall"]["wall_ms"])
            _check_block(recomputed, payload["summary"], path.name)
            traffic = recomputed
            continue
        stored = payload["summary"]
        recomputed = load_harness.summarize_run(
            payload["records"], stored["wall_ms"])
        for key, value in recomputed.items():
            if not _close(float(value), float(stored[key])):
                raise SystemExit(
                    f"{path.name}: recomputed summary disagrees with "
                    f"the stored one on {key}: {value} vs "
                    f"{stored[key]} — refusing to publish.")
        cells[payload["cell"]] = {
            "model_key": payload["model_key"],
            "served_model_name": payload["served_model_name"],
            "profile": payload["profile"],
            "concurrency": payload["concurrency"],
            "n_requests": payload["n_requests"],
            "stage": payload["stage"],
            "summary": recomputed,
        }

    expected = {c["cell"]: c for c in load_harness.phase7_cells()}
    not_run = []
    for name, cell in sorted(expected.items()):
        if name not in cells:
            reason = ("stage "
                      f"{cell['stage']} completed"
                      if cell["stage"] in completed_stages
                      else f"stage {cell['stage']} did not complete")
            not_run.append({"cell": name, "stage": cell["stage"],
                            "status": f"NOT RUN — {reason}; no raw log "
                                      "present, no claim made"})
    unexpected = sorted(set(cells) - set(expected))
    if unexpected:
        raise SystemExit(f"unexpected Phase 7 cell logs: {unexpected}")

    def summ(cell_name):
        return cells[cell_name]["summary"] if cell_name in cells else None

    comparisons = {}
    for quant in ("fp8", "awq"):
        rows = []
        for conc in load_harness.PHASE7_SHORT_CONCURRENCY:
            merged = summ(f"phase7_merged_bf16_short_c{conc}")
            cand = summ(f"phase7_{quant}_short_c{conc}")
            if merged and cand:
                rows.append({
                    "concurrency": conc,
                    "merged_bf16": {k: merged[k] for k in COMPARE_KEYS},
                    quant: {k: cand[k] for k in COMPARE_KEYS},
                    f"delta_{quant}_minus_merged_bf16": _delta(merged, cand),
                })
        if rows:
            comparisons[f"{quant}_vs_merged_bf16"] = rows

    prefix_rows = []
    for conc in load_harness.PHASE7_PREFIX_CONCURRENCY:
        off = summ(f"phase7_prefix_off_c{conc}")
        on = summ(f"phase7_prefix_on_c{conc}")
        if off and on:
            prefix_rows.append({
                "concurrency": conc,
                "prefix_off": {k: off[k] for k in COMPARE_KEYS},
                "prefix_on": {k: on[k] for k in COMPARE_KEYS},
                "delta_on_minus_off": _delta(off, on),
            })
    if prefix_rows:
        comparisons["prefix_caching_on_vs_off"] = prefix_rows

    if phase3_path.exists():
        phase3 = json.loads(phase3_path.read_text())["cells"]
        vs_rows = []
        for key in ("merged_bf16", "fp8", "awq"):
            for conc in load_harness.PHASE7_SHORT_CONCURRENCY:
                cand = summ(f"phase7_{key}_short_c{conc}")
                ref = phase3[f"phase3_tuned_short_c{conc}"]["summary"]
                if cand:
                    vs_rows.append({
                        "model_key": key, "concurrency": conc,
                        "phase3_lora_tuned": {k: ref[k]
                                              for k in COMPARE_KEYS},
                        "phase7": {k: cand[k] for k in COMPARE_KEYS},
                        "delta_phase7_minus_phase3": _delta(ref, cand),
                    })
        if vs_rows:
            comparisons["phase7_vs_phase3_lora_tuned_short"] = vs_rows
        size_rows = []
        for key, p3key in (("base32", "base"), ("tuned32", "tuned")):
            for conc in load_harness.PHASE7_SHORT_CONCURRENCY:
                cand = summ(f"phase7_{key}_short_c{conc}")
                ref = phase3[f"phase3_{p3key}_short_c{conc}"]["summary"]
                if cand:
                    size_rows.append({
                        "pair": f"{p3key} 8B (Phase 3, L4) vs "
                                f"{key} (Phase 7, A100-80GB)",
                        "concurrency": conc,
                        "size_8b": {k: ref[k] for k in COMPARE_KEYS},
                        "size_32b": {k: cand[k] for k in COMPARE_KEYS},
                        "delta_32b_minus_8b": _delta(ref, cand),
                    })
        if size_rows:
            comparisons["size_curve_short"] = size_rows

    out = {
        "kind": "benchmark_matrix_v2",
        "phase": 7,
        "note": ("Phase 7 serving matrix v2: merged-bf16 tuned "
                 "control, FP8 and AWQ quantizations of the merged "
                 "tuned Qwen3-8B, prefix caching off/on on a "
                 "shared-prefix workload, and base+tuned Qwen3-32B "
                 "short cells. Summaries are recomputed from "
                 "bench/raw/phase7_*.json by "
                 "bench/summarize_phase7.py — never hand-written. "
                 "The traffic block is a SIMULATED production-shaped "
                 "load test (synthetic Poisson arrivals; no real "
                 "users exist). See PHASE7_REPORT.md."),
        "cells": cells,
        "comparisons": comparisons,
        "not_run": not_run,
        "environment": {stage: block.get("environment")
                        for stage, block
                        in manifest.get("stages", {}).items()},
    }
    if traffic is not None:
        out["traffic_simulated"] = traffic
    elif "traffic" not in completed_stages:
        out["traffic_simulated"] = {
            "status": "NOT RUN — stage traffic did not complete; "
                      "no claim made"}
    return out


def main() -> int:
    out = build_benchmarks(ROOT / "bench" / "raw",
                           ROOT / "results" / "phase7_run_manifest.json",
                           ROOT / "results" / "benchmarks.json")
    path = ROOT / "results" / "phase7_benchmarks.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(out['cells'])} cells, "
          f"{len(out['comparisons'])} comparison groups, "
          f"{len(out['not_run'])} not-run cells")
    return 0


if __name__ == "__main__":
    sys.exit(main())
