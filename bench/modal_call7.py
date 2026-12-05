#!/usr/bin/env python3
"""Spawn one Phase 7 stage function on the DEPLOYED app and exit.

Same pattern as bench/modal_call.py (Phase 3): a deployed app's
spawned function runs to completion server-side even though this
VM's proxy kills long-lived local client connections at ~366 s.
This script spawns the named stage, prints its call id, and exits
in seconds; bench/pull_results7.py collects the artifacts.

One-time setup:  .venv/bin/modal deploy bench/modal_phase7.py
Usage:  .venv/bin/python bench/modal_call7.py <stage>
Stages: prepare_merged | fp8_stage | awq_quantize | awq_stage |
        prefix_stage | cells_32b | traffic_stage
"""
from __future__ import annotations

import sys

STAGES = ("prepare_merged", "fp8_stage", "awq_quantize", "awq_stage",
          "prefix_stage", "cells_32b", "traffic_stage")


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in STAGES:
        print(f"usage: modal_call7.py <{'|'.join(STAGES)}>")
        return 2
    import modal
    fn = modal.Function.from_name("tune-and-serve-phase7", sys.argv[1])
    call = fn.spawn()
    print(f"spawned {sys.argv[1]} call_id={call.object_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
