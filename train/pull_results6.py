#!/usr/bin/env python3
"""Pull a completed Phase 6 invocation's artifacts from the volume.

Companion to train/modal_call6.py: the GPU functions write their
outputs into the Modal volume (phase6_out/<tag>/); this script
fetches them into the repo and appends the spend-ledger entry
(results/phase6_spend_ledger.json) — GPU label/count come from the
payload/manifest each function recorded about itself.

Usage:
  .venv/bin/python train/pull_results6.py train p6b-1gpu
  .venv/bin/python train/pull_results6.py dev-eval p6a-full-dev
  .venv/bin/python train/pull_results6.py frozen-eval p6a-frozen
Exits non-zero (and prints the captured traceback) if the function
left an error.json instead of its result file, or has not finished.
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

import modal_phase6 as mp  # noqa: E402  (helpers: _volume_get, ledger_entry)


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

    if args.mode == "train":
        local_run = ROOT / "train" / "runs" / tag
        manifest = _check_error(
            tag, f"phase6_out/{tag}/run/train_manifest.json",
            local_run / "train_manifest.json")
        for name in ("train_log.json",):
            mp._volume_get(f"phase6_out/{tag}/run/{name}", local_run / name)
        mp._volume_get(f"phase6_out/{tag}/train_stdout.log",
                       local_run / "train_stdout.log")
        container_s = manifest["gpu_function_s"]
        gpu_label = manifest["gpu_requested"]
        gpu_count = manifest.get("gpu_count", 1)
        tom = manifest.get("train_output_metrics", {})
        print(f"train {tag}: dev loss "
              f"{manifest['final_dev_metrics'].get('eval_loss')}, "
              f"train_runtime {tom.get('train_runtime')}s, "
              f"{tom.get('train_samples_per_second')} samples/s, "
              f"{tom.get('train_steps_per_second')} steps/s, "
              f"max_mem {manifest.get('max_memory_allocated_gb')} GB, "
              f"adapter_save_error {manifest.get('adapter_save_error')}, "
              f"container {container_s}s on {gpu_count}x {gpu_label}")
        try:
            tar_local = local_run / "adapter.tar.gz"
            mp._volume_get(f"phase6_out/{tag}/adapter.tar.gz", tar_local)
            extract_root = ROOT / "train" / "adapters"
            extract_root.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tar_local) as tf:
                tf.extractall(extract_root, filter="data")
            (extract_root / "adapter").rename(extract_root / tag)
            print(f"adapter extracted to {extract_root / tag}")
        except Exception as exc:
            print(f"no adapter tarball pulled ({exc}); "
                  "adapter may only exist in the volume")
    elif args.mode == "dev-eval":
        local = ROOT / "results" / f"phase6_dev_metrics_{tag}.json"
        payload = _check_error(tag, f"phase6_out/{tag}/dev_metrics.json",
                               local)
        container_s = payload["gpu_function_s"]
        gpu_label = payload["gpu_requested"]
        gpu_count = payload.get("gpu_count", 1)
        m = payload["metrics"]
        print(f"dev-eval {tag} (adapter {payload['adapter_rel']}): "
              f"action_accuracy={m['action_accuracy']:.4f} "
              f"exact_match={m['exact_match_rate']:.4f} "
              f"citation_match={m['citation_match_rate']:.4f} "
              f"tool_call_verdict={m.get('tool_call_verdict_accuracy')} "
              f"(n={m.get('n_tool_call')}) GPU {container_s}s")
    else:  # frozen-eval
        local = ROOT / "results" / f"phase6_frozen_eval_{tag}.json"
        payload = _check_error(tag, f"phase6_out/{tag}/frozen_eval.json",
                               local)
        container_s = payload["gpu_function_s"]
        gpu_label = payload["gpu_requested"]
        gpu_count = payload.get("gpu_count", 1)
        for system, block in payload["systems"].items():
            (ROOT / "eval" / "answers" / f"{system}.json").write_text(
                json.dumps(block["answers"], indent=1, sort_keys=True) + "\n")
            (ROOT / "eval" / "raw" / f"{system}_completions.json").write_text(
                json.dumps(block["raw_completions"], indent=1,
                           sort_keys=True) + "\n")
            errors = sum(1 for c in block["raw_completions"]["completions"]
                         if c["error"])
            print(f"frozen-eval {tag} [{system}]: "
                  f"{len(block['answers']['records'])} records, "
                  f"{errors} errors; wrote eval/answers/{system}.json "
                  "+ raw completions")
        print(f"frozen-eval {tag}: container {container_s}s on {gpu_label}")

    ledger = mp.ledger_entry(args.mode, tag, gpu_label, gpu_count,
                             container_s)
    entry = ledger["entries"][-1]
    print(f"spend: this run ${entry['estimate_usd']:.4f} (estimate); "
          f"Phase 6 cumulative ${ledger['cumulative_estimate_usd']:.4f} "
          f"over {ledger['cumulative_gpu_s']} GPU-s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
