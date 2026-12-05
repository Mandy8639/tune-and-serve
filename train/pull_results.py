#!/usr/bin/env python3
"""Pull a completed Phase 2 invocation's artifacts from the volume.

Companion to train/modal_call.py: the GPU functions write their
outputs into the Modal volume (phase2_out/<tag>/); this script
fetches them into the repo and appends the spend-ledger entry —
the same pull-back the `modal run` entrypoint did, decoupled from
the function's execution so a dead client connection cannot lose
a finished run's artifacts.

Usage:  .venv/bin/python train/pull_results.py dev-eval full-v1
Exits non-zero (and prints the captured traceback) if the function
left an error.json instead of its result file.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import modal_phase2 as mp  # noqa: E402  (helpers: _volume_get, _ledger_append)


def _check_error(tag: str, result_remote: str, local: Path) -> dict:
    try:
        mp._volume_get(result_remote, local)
    except Exception:
        detail = mp._pull_error(tag)
        raise SystemExit(f"no result at {result_remote}; function error:\n"
                         f"{detail}")
    return json.loads(local.read_text())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "dev-eval", "frozen-eval"])
    parser.add_argument("tag")
    args = parser.parse_args()
    tag = args.tag
    gpu_s = 0.0

    if args.mode == "train":
        local_run = ROOT / "train" / "runs" / tag
        manifest = _check_error(
            tag, f"phase2_out/{tag}/run/train_manifest.json",
            local_run / "train_manifest.json")
        for name in ("train_log.json",):
            mp._volume_get(f"phase2_out/{tag}/run/{name}", local_run / name)
        mp._volume_get(f"phase2_out/{tag}/train_stdout.log",
                       local_run / "train_stdout.log")
        gpu_s = manifest["gpu_function_s"]
        print(f"train {tag}: dev loss "
              f"{manifest['final_dev_metrics'].get('eval_loss')}, "
              f"wall {manifest['wall_clock_s']}s, GPU {gpu_s}s")
        tar_local = local_run / "adapter.tar.gz"
        mp._volume_get(f"phase2_out/{tag}/adapter.tar.gz", tar_local)
        extract_root = ROOT / "train" / "adapters"
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local) as tf:
            tf.extractall(extract_root, filter="data")
        (extract_root / "adapter").rename(extract_root / tag)
        print(f"adapter extracted to {extract_root / tag}")
    elif args.mode == "dev-eval":
        local = ROOT / "results" / f"phase2_dev_metrics_{tag}.json"
        payload = _check_error(tag, f"phase2_out/{tag}/dev_metrics.json",
                               local)
        gpu_s = payload["gpu_function_s"]
        m = payload["metrics"]
        print(f"dev-eval {tag}: action_accuracy={m['action_accuracy']:.4f} "
              f"exact_match={m['exact_match_rate']:.4f} "
              f"citation_match={m['citation_match_rate']:.4f} GPU {gpu_s}s")
    else:  # frozen-eval
        local = ROOT / "results" / f"phase2_frozen_eval_{tag}.json"
        payload = _check_error(tag, f"phase2_out/{tag}/frozen_eval.json",
                               local)
        gpu_s = payload["gpu_function_s"]
        (ROOT / "eval" / "answers" / "tuned_qwen3_8b.json").write_text(
            json.dumps(payload["answers"], indent=1, sort_keys=True) + "\n")
        (ROOT / "eval" / "raw" / "tuned_qwen3_8b_completions.json").write_text(
            json.dumps(payload["raw_completions"], indent=1,
                       sort_keys=True) + "\n")
        errors = sum(1 for c in payload["raw_completions"]["completions"]
                     if c["error"])
        print(f"frozen-eval {tag}: "
              f"{len(payload['answers']['records'])} records, "
              f"{errors} errors, GPU {gpu_s}s; wrote "
              "eval/answers/tuned_qwen3_8b.json + raw completions")

    estimate = round(gpu_s * mp.MODAL_L4_USD_PER_SEC, 4)
    ledger = mp._ledger_append({
        "mode": args.mode, "tag": tag, "gpu_s": gpu_s,
        "estimate_usd": estimate, "via": "modal_call.py + pull_results.py",
    })
    print(f"spend: this run ${estimate:.4f} (estimate); Phase 2 cumulative "
          f"${ledger['cumulative_estimate_usd']:.4f} over "
          f"{ledger['cumulative_gpu_s']} GPU-s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
