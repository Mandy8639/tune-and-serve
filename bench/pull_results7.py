#!/usr/bin/env python3
"""Collect one Phase 7 stage's artifacts from the volume.

Companion to bench/modal_call7.py: the stage function writes
phase7_out/<stage>/result.json (its completion marker) plus the
artifacts it lists; this script polls for the marker, downloads
every listed artifact to its repo path, merges the stage into
results/phase7_run_manifest.json, and appends the stage's
GPU-seconds to results/phase7_spend_ledger.json at the stage's
GPU rate. Exits non-zero (printing the traceback) if the function
left an error.json instead.

Usage:  .venv/bin/python bench/pull_results7.py --stage fp8
          [--timeout-s 4200]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

VOLUME_NAME = "tune-and-serve-hf-cache"
# Modal's published per-second rates (plan §8; Phase 3/6 ledgers).
RATES = {"L4": 0.000206, "A100-80GB": 0.000748, "A100-40GB": 0.000608,
         "H100": 0.001191, "CPU": 0.0}
STAGE_GPU = {
    "prepare_merged": "CPU",
    "fp8": "L4",
    "awq_quantize": "L4",
    "awq": "L4",
    "prefix": "L4",
    "serve32": "A100-80GB",
    "traffic": "L4",
}
# Stage name (volume dir) for each spawnable function name.
FUNCTION_STAGE = {
    "fp8_stage": "fp8", "awq_stage": "awq", "cells_32b": "serve32",
    "traffic_stage": "traffic", "prefix_stage": "prefix",
    "awq_quantize": "awq_quantize", "prepare_merged": "prepare_merged",
}


def _volume_get(remote: str, local: Path) -> bool:
    local.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get", "--force",
         VOLUME_NAME, remote, str(local)],
        capture_output=True)
    return proc.returncode == 0 and local.exists()


def _wait_for_result(stage: str, timeout_s: int) -> dict:
    deadline = time.time() + timeout_s
    with tempfile.TemporaryDirectory() as tmp:
        result_local = Path(tmp) / "result.json"
        error_local = Path(tmp) / "error.json"
        while time.time() < deadline:
            if _volume_get(f"phase7_out/{stage}/error.json", error_local):
                detail = json.loads(error_local.read_text())["traceback"]
                raise SystemExit(
                    f"Phase 7 stage '{stage}' GPU function failed:\n{detail}")
            if _volume_get(f"phase7_out/{stage}/result.json", result_local):
                return json.loads(result_local.read_text())
            print("…result.json not in the volume yet; polling again "
                  "in 45 s", flush=True)
            time.sleep(45)
    raise SystemExit(f"timed out after {timeout_s}s waiting for "
                     f"phase7_out/{stage}/result.json")


def _ledger_append(entry: dict) -> dict:
    ledger_path = ROOT / "results" / "phase7_spend_ledger.json"
    ledger = {"note": ("Phase 7 spend ledger. GPU-seconds measured "
                       "in-container per Modal invocation; USD figures "
                       "are ESTIMATES (GPU-seconds x Modal's published "
                       "per-second rates — L4 $0.000206, A100-80GB "
                       "$0.000748; plan §8, Phase 3/6 ledgers) — not "
                       "billing exports. CPU-side stages and artifact "
                       "downloads are not GPU time. Image builds are "
                       "billed separately by Modal at CPU rates and "
                       "are not in these numbers."),
              "entries": []}
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
    ledger["entries"] = [e for e in ledger["entries"]
                         if e["tag"] != entry["tag"]]
    ledger["entries"].append(entry)
    ledger["cumulative_gpu_s"] = round(
        sum(e["gpu_s"] for e in ledger["entries"]), 1)
    ledger["cumulative_estimate_usd"] = round(
        sum(e["estimate_usd"] for e in ledger["entries"]), 4)
    ledger_path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    return ledger


def _manifest_merge(stage: str, result: dict, estimate: float) -> dict:
    manifest_path = ROOT / "results" / "phase7_run_manifest.json"
    manifest = {"phase": 7, "date": "2026-12-05", "stages": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    manifest["stages"][stage] = {
        "environment": result["manifest"],
        "timings": result["timings"],
        "gpu_seconds_billed_basis": result["gpu_function_s"],
        "spend_estimate_usd": estimate,
        "cells": sorted(result.get("cells", {})),
        "evals": result.get("evals", {}),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        help="Volume stage dir (e.g. fp8) or function "
                             "name (e.g. fp8_stage).")
    parser.add_argument("--timeout-s", type=int, default=4200)
    args = parser.parse_args()
    stage = FUNCTION_STAGE.get(args.stage, args.stage)

    result = _wait_for_result(stage, args.timeout_s)
    gpu_name = STAGE_GPU[stage]
    gpu_s = result["gpu_function_s"]
    estimate = round(gpu_s * RATES[gpu_name], 4)

    for artifact in result.get("artifacts", []):
        local = ROOT / artifact["local"]
        if not _volume_get(artifact["volume"], local):
            raise SystemExit(f"failed to pull {artifact['volume']}")
    print(f"pulled {len(result.get('artifacts', []))} artifacts "
          f"for stage {stage}")

    _manifest_merge(stage, result, estimate)
    ledger = _ledger_append({
        "mode": "phase7-stage", "tag": stage, "gpu": gpu_name,
        "gpu_s": gpu_s, "estimate_usd": estimate,
        "via": "modal_call7.py + pull_results7.py",
    })
    print(f"spend: stage {stage} ${estimate:.4f} (estimate, {gpu_s}s "
          f"on {gpu_name}); Phase 7 cumulative "
          f"${ledger['cumulative_estimate_usd']:.4f} over "
          f"{ledger['cumulative_gpu_s']} GPU-s")
    for name, summary in sorted(result.get("cells", {}).items()):
        print(f"{name}: ttft_p50={summary['ttft_p50_ms']:.0f}ms "
              f"lat_p50={summary['latency_p50_ms']:.0f}ms "
              f"tpot={summary['tpot_ms']:.1f}ms "
              f"out_tok/s={summary['output_tokens_per_sec']:.1f} "
              f"errors={summary['n_errors']}")
    for system, ev in sorted(result.get("evals", {}).items()):
        print(f"eval {system}: {ev['n_records']} records, "
              f"{ev['n_errors']} request errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
