#!/usr/bin/env python3
"""Score a live-model answer file into a scorecard under results/.

Phase 1 tool (reused by Phase 2 for the tuned model). Scores
``eval/answers/<system>.json`` — raw records produced by
``eval/run_eval.py`` against a live vLLM endpoint — with the inherited
deterministic scorer (``eval/score.py``, unmodified) against the
frozen 240-question contract, and writes ``results/<system>_scorecard.json``.

Pricing is zero by design: the model is self-hosted on a rented GPU,
so cost is tracked as GPU-seconds in the run manifest (see
serve/modal_phase1.py / PHASE1_REPORT.md), not as a per-token API
price. The scorer's avg_cost_usd therefore reads 0.0 and the scorecard
says so in its note rather than inventing a rate card.

Run:  python3 eval/report_base.py [--system base_qwen3_8b]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from score import score_answers  # noqa: E402  (inherited scorer, unmodified)

SELF_HOSTED_PRICING = {"input_per_1m": 0.0, "output_per_1m": 0.0}


def build_scorecard(system: str) -> dict:
    questions = json.loads((ROOT / "data" / "eval_set.json").read_text())["questions"]
    payload = json.loads((HERE / "answers" / f"{system}.json").read_text())
    scored = score_answers(questions, payload["records"], SELF_HOSTED_PRICING)
    scored["n_records"] = len(payload["records"])
    scored["n_questions"] = len(questions)
    return {
        "note": (
            f"Scorecard for the live system '{system}', recomputed by "
            "eval/report_base.py from eval/answers/"
            f"{system}.json with the inherited deterministic scorer "
            "(eval/score.py, unmodified) against the frozen 240-question "
            "contract. avg_cost_usd is 0.0 by construction: the model is "
            "self-hosted, and its cost is the GPU time recorded in the "
            "run manifest, not a per-token API price."
        ),
        "system": system,
        "simulated": False,
        "scorecard": scored,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", default="base_qwen3_8b")
    parser.add_argument("--out", default=None,
                        help="Output path (default results/<system>_scorecard.json).")
    args = parser.parse_args(argv)
    card = build_scorecard(args.system)
    out_path = Path(args.out) if args.out else (
        ROOT / "results" / f"{args.system}_scorecard.json")
    out_path.write_text(json.dumps(card, indent=1, sort_keys=True) + "\n")
    o = card["scorecard"]["overall"]
    print(f"Wrote {out_path}")
    print(f"  {args.system}: n={o['n']} correctness={o['correctness']:.4f} "
          f"source_support={o['source_support']:.4f} "
          f"permission_leaks={o['permission_leaks']} "
          f"verdict_accuracy={o['verdict_accuracy']:.4f} "
          f"abstention_f1={o['abstention']['f1']:.4f}")
    for cls, m in card["scorecard"]["per_class"].items():
        print(f"    {cls:18s} n={m['n']:3d} "
              f"{m['primary_metric_name']}={m['primary_metric']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
