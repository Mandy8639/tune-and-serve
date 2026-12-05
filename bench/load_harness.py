#!/usr/bin/env python3
"""Load harness for the Phase 3 vLLM benchmark matrix.

=====================================================================
STATUS: SKELETON — NOT YET RUN. No benchmark has been executed from
this repo. The config loader and run-plan printer work locally; the
load-generation body is Phase 3 work and raises NotImplementedError.
=====================================================================

Phase 3 behaviour (per plan §3): for each configuration in
bench/configs/benchmark_matrix.yaml, drive the vLLM endpoint with the
frozen prompt mix at concurrency 1/8/32/64, record TTFT / TPOT /
throughput / error rate per request into bench/raw/, and write an
environment manifest (GPU, driver, vLLM version, full serve flags)
next to every raw log. results/benchmarks.json is then recomputed
from the raw logs by a report script — never hand-written.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_matrix(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyYAML is required to read the benchmark matrix") from exc
    return yaml.safe_load(path.read_text())


def run_plan(matrix: dict) -> list[dict]:
    """Expand the matrix into the concrete list of runs (pure, testable)."""
    runs = []
    for cfg in matrix["configurations"]:
        for conc in matrix["concurrency_sweep"]:
            runs.append({"config": cfg["name"], "concurrency": conc})
    return runs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "configs" / "benchmark_matrix.yaml"))
    parser.add_argument("--endpoint", default=None,
                        help="Phase 3: base URL of the live vLLM endpoint.")
    args = parser.parse_args(argv)

    matrix = load_matrix(Path(args.config))
    plan = run_plan(matrix)
    print(f"benchmark plan: {len(matrix['configurations'])} configurations "
          f"x {len(matrix['concurrency_sweep'])} concurrency levels "
          f"= {len(plan)} runs")
    for r in plan:
        print(f"  {r['config']:26s} concurrency={r['concurrency']}")
    if not args.endpoint:
        print("DRY RUN: no endpoint given. Phase 0 skeleton — no "
              "benchmark run is claimed.")
        return 0
    raise NotImplementedError(
        "Phase 3 load-generation body not implemented yet — this is a "
        "Phase 0 skeleton. No benchmark has run."
    )


if __name__ == "__main__":
    sys.exit(main())
