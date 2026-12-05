#!/usr/bin/env python3
"""Base-vs-tuned comparison scorecard — Phase 2.

Loads results/base_scorecard.json (Phase 1) and
results/tuned_qwen3_8b_scorecard.json (Phase 2, produced by
eval/report_base.py --system tuned_qwen3_8b from the frozen-eval run
against the dev-selected adapter), and writes
results/base_vs_tuned_scorecard.json: overall + per-class metrics
for both systems, signed deltas, and an explicit regressions list —
any metric that got worse is named, never smoothed over.

Both scorecards come from the inherited unmodified scorer over the
identical frozen 240-question contract, so deltas are apples-to-apples.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# Metrics compared, in report order. abstention is expanded to its
# precision/recall/f1 components by flatten_metrics().
FLAT_KEYS = (
    "correctness", "source_support", "permission_leaks",
    "verdict_accuracy", "abstention_precision", "abstention_recall",
    "abstention_f1",
)

# For these metrics lower is better; a positive delta is a regression.
LOWER_IS_BETTER = {"permission_leaks"}


def flatten_metrics(block: dict) -> dict:
    """Flatten one scorer metric block to the compared key set."""
    abst = block.get("abstention") or {}
    return {
        "correctness": block["correctness"],
        "source_support": block["source_support"],
        "permission_leaks": block["permission_leaks"],
        "verdict_accuracy": block["verdict_accuracy"],
        "abstention_precision": abst.get("precision", 0.0),
        "abstention_recall": abst.get("recall", 0.0),
        "abstention_f1": abst.get("f1", 0.0),
    }


def compare_blocks(base: dict, tuned: dict) -> dict:
    """Deltas + regression flags for one metric block pair."""
    b, t = flatten_metrics(base), flatten_metrics(tuned)
    deltas, regressions = {}, []
    for key in FLAT_KEYS:
        delta = round(t[key] - b[key], 6)
        deltas[key] = delta
        worse = delta < 0 if key not in LOWER_IS_BETTER else delta > 0
        if worse:
            regressions.append(key)
    return {"base": b, "tuned": t, "delta": deltas, "regressions": regressions}


def build_comparison(base_card: dict, tuned_card: dict) -> dict:
    base_sc, tuned_sc = base_card["scorecard"], tuned_card["scorecard"]
    per_class = {}
    all_regressions = []
    for cls in sorted(base_sc["per_class"]):
        entry = compare_blocks(base_sc["per_class"][cls],
                               tuned_sc["per_class"][cls])
        entry["n"] = base_sc["per_class"][cls]["n"]
        entry["primary_metric_name"] = (
            base_sc["per_class"][cls]["primary_metric_name"])
        per_class[cls] = entry
        for metric in entry["regressions"]:
            all_regressions.append(f"{cls}.{metric}")
    overall = compare_blocks(base_sc["overall"], tuned_sc["overall"])
    for metric in overall["regressions"]:
        all_regressions.append(f"overall.{metric}")
    return {
        "note": (
            "Base (Phase 1) vs tuned (Phase 2) on the identical frozen "
            "240-question contract, both scored by the inherited "
            "unmodified scorer (eval/score.py) from cached answer "
            "files. The tuned adapter was selected on the DEV split "
            "(eval/dev_metrics.py + dev loss), never on this eval. "
            "Regressions are listed explicitly in 'regressions'."
        ),
        "base_system": base_card["system"],
        "tuned_system": tuned_card["system"],
        "overall": overall,
        "per_class": per_class,
        "regressions": sorted(all_regressions),
    }


def main() -> int:
    base_card = json.loads((ROOT / "results" / "base_scorecard.json").read_text())
    tuned_card = json.loads(
        (ROOT / "results" / "tuned_qwen3_8b_scorecard.json").read_text())
    comparison = build_comparison(base_card, tuned_card)
    out = ROOT / "results" / "base_vs_tuned_scorecard.json"
    out.write_text(json.dumps(comparison, indent=1, sort_keys=True) + "\n")
    o = comparison["overall"]
    print(f"Wrote {out}")
    for key in FLAT_KEYS:
        print(f"  overall {key:22s} base={o['base'][key]:.4f} "
              f"tuned={o['tuned'][key]:.4f} delta={o['delta'][key]:+.4f}")
    print(f"  regressions: {comparison['regressions'] or 'none'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
