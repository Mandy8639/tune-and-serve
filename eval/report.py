#!/usr/bin/env python3
"""Reproduce the inherited SwapProof scorecard from the cached answer files.

Phase 0 verification tool. Scores the five frozen *simulated* answer files
in ``eval/answers/`` with the inherited deterministic scorer
(``eval/score.py``) against the frozen 240-question contract in
``data/eval_set.json``, writes ``results/inherited_scorecard.json``, and
diffs every system's overall + per-class metrics against the published
scorecard copied from the source repo
(``results/published_swapproof_scorecard.json``).

Exit code 0 iff the reproduction is bit-for-bit identical (floats compared
with exact equality after a JSON round-trip, the same way the source repo's
own report wrote them).

The ``routed`` system's avg_cost_usd uses the source repo's per-record
blended-cost override (escalated records priced at frontier rates, the
rest at open rates), inherited from swapproof/src/swapproof/report.py so
the reproduction is exact rather than approximate.

Run:  python3 eval/report.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from score import score_answers  # noqa: E402  (inherited scorer, unmodified)

SYSTEMS = ("frontier_naive", "frontier_tuned", "open_tuned", "open_b_tuned", "routed")


def per_record_cost(records, models):
    """Inherited from swapproof report.py (see module docstring)."""
    frontier = models["systems"]["frontier_tuned"]["pricing"]
    openp = models["systems"]["open_tuned"]["pricing"]
    total = 0.0
    for r in records:
        p = frontier if r.get("escalated") else openp
        total += (r["input_tokens"] / 1_000_000) * p["input_per_1m"]
        total += (r["output_tokens"] / 1_000_000) * p["output_per_1m"]
    return total / len(records) if records else 0.0


def build_scorecard() -> dict:
    questions = json.loads((ROOT / "data" / "eval_set.json").read_text())["questions"]
    models = json.loads((HERE / "models.json").read_text())
    results = {}
    for system in SYSTEMS:
        payload = json.loads((HERE / "answers" / f"{system}.json").read_text())
        pricing = models["systems"][system]["pricing"]
        scored = score_answers(questions, payload["records"], pricing)
        scored["cost_method"] = "harness_single_rate_card"
        if system == "routed":
            scored["overall"]["avg_cost_usd"] = per_record_cost(payload["records"], models)
            scored["cost_method"] = (
                "per_record_blended (escalated=frontier rates, else open rates)"
            )
        scored["label"] = models["systems"][system]["label"]
        scored["model"] = models["systems"][system]["model"]
        results[system] = scored
    return results


def diff_against_published(mine: dict, published: dict) -> list[str]:
    """Return a list of mismatch descriptions (empty == bit-for-bit)."""
    problems = []
    for system in SYSTEMS:
        for section in ("overall", "per_class"):
            a, b = mine[system][section], published[system][section]
            if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True):
                problems.append(f"{system}.{section} differs")
                # Pinpoint the first differing leaf for the report.
                def walk(x, y, path):
                    if isinstance(x, dict):
                        for k in sorted(set(x) | set(y)):
                            yield from walk(x.get(k), y.get(k), f"{path}.{k}")
                    elif x != y:
                        yield f"{path}: reproduced={x!r} published={y!r}"
                problems.extend("  " + p for p in walk(a, b, f"{system}.{section}"))
    return problems


def main() -> int:
    mine = build_scorecard()
    out = {
        "note": (
            "Reproduction of the inherited SwapProof scorecard by "
            "eval/report.py from the frozen simulated answer files. These "
            "systems are deterministic simulators, NOT live models; this "
            "file exists to prove the inherited scorer + contract are "
            "intact in this repo (Phase 0)."
        ),
        "systems": mine,
    }
    out_path = ROOT / "results" / "inherited_scorecard.json"
    out_path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")

    published = json.loads(
        (ROOT / "results" / "published_swapproof_scorecard.json").read_text()
    )["systems"]
    problems = diff_against_published(mine, published)
    if problems:
        print("REPRODUCTION FAILED:")
        for p in problems:
            print(" ", p)
        return 1
    print(f"Wrote {out_path.relative_to(ROOT)}")
    print("REPRODUCTION: bit-for-bit identical to the published SwapProof "
          "scorecard for all 5 systems (overall + per-class).")
    for system in SYSTEMS:
        o = mine[system]["overall"]
        print(f"  {system:16s} correctness={o['correctness']:.4f} "
              f"source_support={o['source_support']:.4f} "
              f"permission_leaks={o['permission_leaks']} "
              f"verdict_accuracy={o['verdict_accuracy']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
