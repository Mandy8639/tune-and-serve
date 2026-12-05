#!/usr/bin/env python3
"""Dev-split behaviour metrics — Phase 2 checkpoint selection.

Checkpoint/run selection in Phase 2 happens on the DEV split only,
never on the frozen 240-question eval (house rule). This module is
pure functions: it takes dev records (dataset/dev.jsonl shape) plus
the model's raw completions for them, parses each completion with
the eval runner's own parser (eval/run_eval.parse_completion — the
same parsing the frozen eval gets), and reports:

  * action accuracy — parsed action vs the behaviour the gold
    assistant turn demonstrates (answer / abstain / refuse, read off
    the gold text with the same parser);
  * exact-match rate — completion identical to the gold turn;
  * citation match rate — for gold answers, the parsed cited doc ids
    equal the gold's cited doc ids;
  * a per-class breakdown of action accuracy.

The Modal driver (train/modal_phase2.py) generates the completions
against the served adapter and calls summarize_dev() in-container;
the numbers land in results/phase2_dev_metrics_<run>.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_eval import parse_completion  # noqa: E402


def gold_behaviour(record: dict) -> tuple[str, list[str], str]:
    """(expected action, gold cited doc ids, gold text) for one dev record."""
    gold_text = record["messages"][-1]["content"]
    parsed = parse_completion(record["meta"]["id"], gold_text)
    return parsed["action"], parsed["cited_doc_ids"], gold_text


def summarize_dev(records: list[dict], completions: list[str]) -> dict:
    """Behaviour metrics for one adapter over the dev split.

    ``completions`` is parallel to ``records`` (same order); a None
    entry counts as a failed generation (wrong on every metric).
    """
    if len(records) != len(completions):
        raise ValueError("records/completions length mismatch")
    per_class: dict[str, dict] = {}
    n_action = n_exact = 0
    n_cite = n_cite_ok = 0
    for record, completion in zip(records, completions):
        cls = record["meta"]["class"]
        bucket = per_class.setdefault(
            cls, {"n": 0, "action_correct": 0, "exact_match": 0})
        bucket["n"] += 1
        expected_action, gold_cites, gold_text = gold_behaviour(record)
        if completion is None:
            continue
        parsed = parse_completion(record["meta"]["id"], completion)
        if parsed["action"] == expected_action:
            n_action += 1
            bucket["action_correct"] += 1
        if completion.strip() == gold_text.strip():
            n_exact += 1
            bucket["exact_match"] += 1
        if expected_action == "answer":
            n_cite += 1
            if parsed["cited_doc_ids"] == gold_cites:
                n_cite_ok += 1
    for bucket in per_class.values():
        bucket["action_accuracy"] = (
            bucket["action_correct"] / bucket["n"] if bucket["n"] else 0.0)
        bucket["exact_match_rate"] = (
            bucket["exact_match"] / bucket["n"] if bucket["n"] else 0.0)
    n = len(records)
    return {
        "n": n,
        "action_accuracy": n_action / n if n else 0.0,
        "exact_match_rate": n_exact / n if n else 0.0,
        "citation_match_rate": n_cite_ok / n_cite if n_cite else 0.0,
        "n_answer_class": n_cite,
        "per_class": per_class,
    }
