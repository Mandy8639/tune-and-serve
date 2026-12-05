#!/usr/bin/env python3
"""Phase 6 scorecards: 32B base-vs-tuned + the 8B/32B scaling table.

Inputs are scorecards produced by eval/report_base.py (the inherited
unmodified scorer) from answer files written by the Phase 6 frozen
eval (train/modal_phase6.py frozen_eval6 — base + tuned 32B served
side by side in one vLLM server, graded once, after the adapter was
selected on DEV v2):

  results/base_qwen3_32b_scorecard.json
  results/tuned_qwen3_32b_scorecard.json

Outputs:
  results/base_vs_tuned_32b_scorecard.json — overall + per-class
    deltas with an explicit regressions list (report_compare's
    compare_blocks, the Phase 2 comparison logic, reused).
  results/scaling_comparison.json — the three-way table: 8B base
    (Phase 1), 8B tuned (Phase 2), 32B base, 32B tuned (Phase 6),
    overall + per-class primary metrics side by side.

Run:  python3 eval/report_phase6.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

import sys
sys.path.insert(0, str(HERE))

from report_compare import FLAT_KEYS, compare_blocks  # noqa: E402


def _load(name: str) -> dict:
    return json.loads((ROOT / "results" / name).read_text())


def build_32b_comparison(base_card: dict, tuned_card: dict) -> dict:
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
            "Base vs tuned Qwen3-32B (Phase 6) on the identical frozen "
            "240-question contract, both scored by the inherited "
            "unmodified scorer (eval/score.py) from answer files "
            "generated in a single vLLM server (base + adapter side "
            "by side). The tuned adapter was selected on the DEV v2 "
            "split (eval/dev_metrics.py + dev loss), never on this "
            "eval. Regressions are listed explicitly in 'regressions'."
        ),
        "base_system": base_card["system"],
        "tuned_system": tuned_card["system"],
        "overall": overall,
        "per_class": per_class,
        "regressions": sorted(all_regressions),
    }


def system_row(card: dict) -> dict:
    """Compact comparable row for one system's scorecard: overall
    flattened metrics + each class's primary metric."""
    from report_compare import flatten_metrics
    sc = card["scorecard"]
    row = {"system": card["system"], "overall": flatten_metrics(sc["overall"]),
           "per_class_primary": {}}
    for cls, block in sorted(sc["per_class"].items()):
        name = block["primary_metric_name"]
        row["per_class_primary"][cls] = {
            "n": block["n"], "metric": name,
            "value": flatten_metrics(block)[name]}
    return row


def build_scaling_table(cards: list[dict]) -> dict:
    return {
        "note": (
            "Scaling comparison on the identical frozen 240-question "
            "contract, all systems scored by the inherited unmodified "
            "scorer. 8B base: Phase 1. 8B tuned: Phase 2 (QLoRA on "
            "dataset v1, dev-selected). 32B base + tuned: Phase 6 "
            "(QLoRA on dataset v2, dev-v2-selected). The 8B-tuned and "
            "32B-tuned rows differ in BOTH model size and training "
            "data (v1 vs v2 — v2 adds the tool_call class and a new "
            "corpus); read the table with that confound in mind."
        ),
        "systems": [system_row(c) for c in cards],
    }


def main() -> int:
    base32 = _load("base_qwen3_32b_scorecard.json")
    tuned32 = _load("tuned_qwen3_32b_scorecard.json")
    comparison = build_32b_comparison(base32, tuned32)
    out = ROOT / "results" / "base_vs_tuned_32b_scorecard.json"
    out.write_text(json.dumps(comparison, indent=1, sort_keys=True) + "\n")
    o = comparison["overall"]
    print(f"Wrote {out}")
    for key in FLAT_KEYS:
        print(f"  overall {key:22s} base={o['base'][key]:.4f} "
              f"tuned={o['tuned'][key]:.4f} delta={o['delta'][key]:+.4f}")
    print(f"  regressions: {comparison['regressions'] or 'none'}")

    cards = [_load("base_scorecard.json"),
             _load("tuned_qwen3_8b_scorecard.json"), base32, tuned32]
    table = build_scaling_table(cards)
    out2 = ROOT / "results" / "scaling_comparison.json"
    out2.write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(f"Wrote {out2}")
    for row in table["systems"]:
        ov = row["overall"]
        tc = row["per_class_primary"].get("tool_call", {})
        md = row["per_class_primary"].get("multi_doc", {})
        print(f"  {row['system']:18s} correctness={ov['correctness']:.3f} "
              f"support={ov['source_support']:.3f} "
              f"tool_call={tc.get('value')} multi_doc={md.get('value')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
