#!/usr/bin/env python3
"""Spawn a Phase 6 GPU function on the DEPLOYED app and exit.

Same pattern as train/modal_call.py (Phase 2): a deployed app's
spawned function runs to completion server-side, so this VM's
~366 s client-proxy limit cannot kill a run. This script spawns
the call, prints its id, and exits in seconds;
train/pull_results6.py collects the artifacts from the volume
once the function's output JSON lands there.

One-time setup:  .venv/bin/modal deploy train/modal_phase6.py
Usage:
  .venv/bin/python train/modal_call6.py train_a10040 p6b-1gpu \
      qwen3_8b_scaling_1gpu.yaml --max-examples 1600 --epochs 1
  .venv/bin/python train/modal_call6.py dev_eval6 p6a-full-dev \
      p6a-full/adapter
  .venv/bin/python train/modal_call6.py frozen_eval6 p6a-frozen \
      p6a-full/adapter
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

APP_NAME = "tune-and-serve-phase6"
TRAIN_FNS = ("train_a10040", "train_a10040x2", "train_a10080", "train_h100")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=list(TRAIN_FNS) + ["dev_eval6",
                                                           "frozen_eval6"])
    parser.add_argument("tag")
    parser.add_argument("target", help="train: config file name; "
                                       "eval: adapter_rel under phase6_out/")
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=0.0)
    parser.add_argument("--grad-accum", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0,
                        help="dev_eval6 only: cap the dev records used")
    args = parser.parse_args()

    import modal
    fn = modal.Function.from_name(APP_NAME, args.mode)
    if args.mode in TRAIN_FNS:
        call = fn.spawn(args.tag, args.target, args.max_examples,
                        args.epochs, args.grad_accum)
    elif args.mode == "dev_eval6":
        call = fn.spawn(args.tag, args.target, args.limit)
    else:
        call = fn.spawn(args.tag, args.target)
    print(f"spawned {args.mode} tag={args.tag} call_id={call.object_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
