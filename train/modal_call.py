#!/usr/bin/env python3
"""Spawn a Phase 2 GPU function on the DEPLOYED app and exit.

Why this exists: `modal run` ties an ephemeral app's lifetime to
the local client, and this VM's outbound proxy kills the client's
long-lived connection at ~366 s (ProxyTimeoutError), which stops
the app and kills the function mid-run — three dev-eval attempts
died that way (see PHASE2_REPORT.md). A deployed app's spawned
function call runs to completion server-side regardless of the
client. This script spawns the call, prints its id, and exits in
seconds; train/pull_results.py collects the artifacts from the
volume once the function's output JSON lands there.

One-time setup:  .venv/bin/modal deploy train/modal_phase2.py
Usage:  .venv/bin/python train/modal_call.py dev_eval full-v1
        .venv/bin/python train/modal_call.py train corrective-v2 \
            --max-examples 0 --epochs 2 --learning-rate 5e-5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

APP_NAME = "tune-and-serve-phase2"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "dev_eval", "frozen_eval"])
    parser.add_argument("tag")
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=0.0)
    args = parser.parse_args()

    import modal
    fn = modal.Function.from_name(APP_NAME, args.mode)
    if args.mode == "train":
        call = fn.spawn(args.tag, args.max_examples, args.epochs,
                        args.learning_rate)
    else:
        call = fn.spawn(args.tag)
    print(f"spawned {args.mode} tag={args.tag} call_id={call.object_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
