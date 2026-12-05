#!/usr/bin/env python3
"""Collect the Phase 3 benchmark run's artifacts from the volume.

Companion to bench/modal_call.py: the GPU function writes its
outputs into the Modal volume (phase3_out/); this script polls for
phase3_out/result.json (the function's own completion marker),
pulls every cell's raw log into bench/raw/, writes
results/phase3_run_manifest.json, appends the spend ledger
(results/phase3_spend_ledger.json), and recomputes
results/benchmarks.json from the raw logs via
bench/summarize_benchmarks.py.

Exits non-zero (and prints the captured traceback) if the function
left an error.json instead of its result file.

Usage:  .venv/bin/python bench/pull_results.py [--timeout-s 4200]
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
# Modal's published L4 rate, plan §8 (checked Dec 4, 2026): $0.000206/s.
MODAL_L4_USD_PER_SEC = 0.000206


def _volume_get(remote: str, local: Path) -> bool:
    local.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "volume", "get",
         VOLUME_NAME, remote, str(local)],
        capture_output=True)
    return proc.returncode == 0 and local.exists()


def _wait_for_result(timeout_s: int) -> dict:
    """Poll the volume until result.json (or error.json) appears."""
    deadline = time.time() + timeout_s
    with tempfile.TemporaryDirectory() as tmp:
        result_local = Path(tmp) / "result.json"
        error_local = Path(tmp) / "error.json"
        while time.time() < deadline:
            if _volume_get("phase3_out/error.json", error_local):
                detail = json.loads(error_local.read_text())["traceback"]
                raise SystemExit(
                    f"Phase 3 GPU function failed:\n{detail}")
            if _volume_get("phase3_out/result.json", result_local):
                return json.loads(result_local.read_text())
            print("…result.json not in the volume yet; polling again "
                  "in 45 s", flush=True)
            time.sleep(45)
    raise SystemExit(f"timed out after {timeout_s}s waiting for "
                     "phase3_out/result.json")


def _ledger_append(entry: dict):
    ledger_path = ROOT / "results" / "phase3_spend_ledger.json"
    ledger = {"note": ("Phase 3 spend ledger. GPU-seconds measured "
                       "in-container per Modal invocation; USD figures "
                       "are ESTIMATES (GPU-seconds x Modal's published "
                       "L4 rate $0.000206/s, plan §8) — not billing "
                       "exports. CPU-side artifact downloads are not "
                       "GPU time and are excluded."),
              "entries": []}
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
    ledger["entries"].append(entry)
    ledger["cumulative_gpu_s"] = round(
        sum(e["gpu_s"] for e in ledger["entries"]), 1)
    ledger["cumulative_estimate_usd"] = round(
        sum(e["estimate_usd"] for e in ledger["entries"]), 4)
    ledger_path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    return ledger


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout-s", type=int, default=4200)
    args = parser.parse_args()

    result = _wait_for_result(args.timeout_s)
    gpu_s = result["gpu_function_s"]
    estimate = round(gpu_s * MODAL_L4_USD_PER_SEC, 4)

    raw_dir = ROOT / "bench" / "raw"
    for name in result["cells"]:
        local = raw_dir / f"{name}.json"
        if not _volume_get(f"phase3_out/cells/{name}.json", local):
            raise SystemExit(f"failed to pull cell log {name}")
    print(f"pulled {len(result['cells'])} cell logs into bench/raw/")

    run_manifest = {
        "phase": 3,
        "date": "2026-12-05",
        "environment": result["manifest"],
        "timings": result["timings"],
        "gpu_seconds_billed_basis": gpu_s,
        "spend_estimate_usd": estimate,
        "spend_basis": (
            f"GPU-seconds x Modal's published L4 rate "
            f"${MODAL_L4_USD_PER_SEC}/s (plan §8, checked Dec 4, 2026). "
            "ESTIMATE — not a Modal billing figure. Image builds are "
            "billed separately by Modal at CPU rates and are not in "
            "this number."
        ),
    }
    (ROOT / "results" / "phase3_run_manifest.json").write_text(
        json.dumps(run_manifest, indent=1, sort_keys=True) + "\n")

    ledger = _ledger_append({
        "mode": "bench-matrix", "tag": "phase3",
        "gpu_s": gpu_s, "estimate_usd": estimate,
        "via": "modal_call.py + pull_results.py",
    })
    print(f"spend: this run ${estimate:.4f} (estimate); Phase 3 "
          f"cumulative ${ledger['cumulative_estimate_usd']:.4f} over "
          f"{ledger['cumulative_gpu_s']} GPU-s")

    proc = subprocess.run(
        [sys.executable, str(HERE / "summarize_benchmarks.py")],
        capture_output=True, text=True)
    print(proc.stdout.strip())
    if proc.returncode != 0:
        raise SystemExit(f"summarize_benchmarks failed:\n{proc.stderr}")

    for name, summary in result["cells"].items():
        print(f"{name}: ttft_p50={summary['ttft_p50_ms']:.0f}ms "
              f"ttft_p95={summary['ttft_p95_ms']:.0f}ms "
              f"lat_p50={summary['latency_p50_ms']:.0f}ms "
              f"tpot={summary['tpot_ms']:.1f}ms "
              f"out_tok/s={summary['output_tokens_per_sec']:.1f} "
              f"req/s={summary['requests_per_sec']:.2f} "
              f"errors={summary['n_errors']}")
    print(f"GPU time {gpu_s}s, spend estimate ${estimate:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
