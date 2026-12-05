#!/usr/bin/env python3
"""Spawn the Phase 3 benchmark function on the DEPLOYED app and exit.

Why this exists: `modal run` ties an ephemeral app's lifetime to
the local client, and this VM's outbound proxy kills the client's
long-lived connection at ~366 s (ProxyTimeoutError), which stops
the app and kills the function mid-run — Phase 2 lost three
dev-eval attempts that way (see PHASE2_REPORT.md). A deployed app's
spawned function call runs to completion server-side regardless of
the client. This script spawns the call, prints its id, and exits
in seconds; bench/pull_results.py collects the artifacts from the
volume once the function's result JSON lands there.

One-time setup:  .venv/bin/modal deploy bench/modal_phase3.py
Usage:  .venv/bin/python bench/modal_call.py
"""
from __future__ import annotations

import sys


def main() -> int:
    import modal
    fn = modal.Function.from_name("tune-and-serve-phase3", "bench_matrix")
    call = fn.spawn()
    print(f"spawned bench_matrix call_id={call.object_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
