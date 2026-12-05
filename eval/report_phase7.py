#!/usr/bin/env python3
"""Phase 7 quantization scorecards + comparison.

Scores the Phase 7 answer files (merged-bf16 control, FP8, AWQ —
all generated against the merged tuned checkpoint's servings on
Modal, graded with eval/run_eval.py's runner) via
eval/report_base.py's build_scorecard (the inherited unmodified
scorer over the frozen 240), writes the three per-system scorecards
under results/, and builds results/quantization_comparison.json:

  * merged-bf16 vs the Phase 2 LoRA-served tuned card — the merge
    control delta (isolates merge rounding from quantization);
  * fp8 vs merged-bf16 and awq vs merged-bf16 — the quantization
    quality deltas proper (report_compare.compare_blocks, with its
    explicit regressions lists).

Run:  python3 eval/report_phase7.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from report_base import build_scorecard  # noqa: E402
from report_compare import FLAT_KEYS, compare_blocks  # noqa: E402

SYSTEMS = ("tuned_qwen3_8b_merged", "tuned_qwen3_8b_fp8",
           "tuned_qwen3_8b_awq")


def _write_card(system: str) -> dict:
    card = build_scorecard(system)
    out = ROOT / "results" / f"{system}_scorecard.json"
    out.write_text(json.dumps(card, indent=1, sort_keys=True) + "\n")
    print(f"Wrote {out}")
    return card


def _compare(name: str, base_card: dict, cand_card: dict,
             note: str) -> dict:
    base_sc, cand_sc = base_card["scorecard"], cand_card["scorecard"]
    per_class, regressions = {}, []
    for cls in sorted(base_sc["per_class"]):
        entry = compare_blocks(base_sc["per_class"][cls],
                               cand_sc["per_class"][cls])
        entry["n"] = base_sc["per_class"][cls]["n"]
        entry["primary_metric_name"] = (
            base_sc["per_class"][cls]["primary_metric_name"])
        per_class[cls] = entry
        regressions += [f"{cls}.{m}" for m in entry["regressions"]]
    overall = compare_blocks(base_sc["overall"], cand_sc["overall"])
    regressions += [f"overall.{m}" for m in overall["regressions"]]
    return {"note": note, "base_system": base_card["system"],
            "candidate_system": cand_card["system"],
            "overall": overall, "per_class": per_class,
            "regressions": sorted(regressions)}


def main() -> int:
    cards = {}
    missing = []
    for system in SYSTEMS:
        if (HERE / "answers" / f"{system}.json").exists():
            cards[system] = _write_card(system)
        else:
            missing.append(system)
    if missing:
        print(f"answer files missing for {missing} — those systems "
              "stay unscored (NOT RUN) and are named in the output.")
    phase2 = json.loads(
        (ROOT / "results" / "tuned_qwen3_8b_scorecard.json").read_text())
    merged = cards.get("tuned_qwen3_8b_merged")
    out = {
        "note": ("Quantization quality on the frozen 240-question "
                 "contract, inherited unmodified scorer throughout. "
                 "The merged-bf16 control separates the LoRA-merge "
                 "delta from the quantization delta: fp8/awq deltas "
                 "are taken against merged-bf16, and the merge delta "
                 "against the Phase 2 LoRA-served tuned card."),
        "comparisons": {},
        "not_run": [f"{s} (no answer file — stage did not complete)"
                    for s in missing],
    }
    if merged is not None:
        out["comparisons"]["merge_control_merged_bf16_vs_lora_served"] = \
            _compare("merge", phase2, merged,
                     "Merged bf16 checkpoint vs the same adapter "
                     "served as a LoRA module (Phase 2): the merge "
                     "rounding control.")
        for key, system in (("fp8_vs_merged_bf16", "tuned_qwen3_8b_fp8"),
                            ("awq_vs_merged_bf16", "tuned_qwen3_8b_awq")):
            if system in cards:
                out["comparisons"][key] = _compare(
                    key, merged, cards[system],
                    f"{system} vs the merged-bf16 control: the "
                    "quantization quality delta, measured on the "
                    "frozen eval exactly as served.")
    path = ROOT / "results" / "quantization_comparison.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"Wrote {path}")
    for name, comp in out["comparisons"].items():
        o = comp["overall"]
        print(f"  {name}: correctness "
              f"{o['base']['correctness']:.4f} -> "
              f"{o['tuned']['correctness']:.4f} "
              f"(regressions: {comp['regressions'] or 'none'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
