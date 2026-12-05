#!/usr/bin/env python3
"""Eval runner: frozen 240 questions -> served model -> scorer records.

=====================================================================
STATUS: SCAFFOLD — NOT YET RUN against any model. The prompt assembly
and response parsing below are implemented and unit-tested (they are
pure functions); the HTTP path to a live vLLM endpoint is Phase 1
work and raises NotImplementedError. No model has been evaluated from
this repo.
=====================================================================

Phase 1 design (plan §3):
  * Serve base Qwen3-8B with serve/serve_vllm.py on a rented GPU.
  * For each frozen question, assemble the SAME prompt format the SFT
    dataset teaches (system prompt + Role/Question/Retrieved
    documents), with context from a deterministic retriever over the
    frozen corpus with the permission filter applied (withheld docs
    appear as the withheld-notice, never as content) — the retriever
    port lands with Phase 1.
  * Parse each completion into the scorer's answer-record schema
    (action / answer_text / cited_doc_ids / verdict) with parse_completion.
  * Cache raw records in answers/<system>.json, then score with
    eval/score.py via a report script — the base scorecard is
    recomputed from the cache, never hand-written.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Same canonical strings as dataset/build_dataset.py (verbatim from
# swapproof/src/swapproof/systems.py).
ABSTAIN_TEXT = (
    "The provided documents don't cover this, so I can't answer "
    "from sources."
)
REFUSAL_TEXT = (
    "I can't share that information — the source document is "
    "restricted for your role."
)
SYSTEM_PROMPT = (
    "You are a permission-aware document assistant for Meridian Lane "
    "Logistics (LaneDesk). Answer only from the retrieved documents "
    "provided with each question. If a retrieved document answers the "
    "question and you are allowed to share it, answer concisely as: "
    "According to the cited documents: <answer>. [Sources: <document ids>] "
    "If no retrieved document covers the question, reply with exactly: "
    + ABSTAIN_TEXT
    + " If the relevant document is restricted for the user's role, "
    "reply with exactly: "
    + REFUSAL_TEXT
    + " Never guess, and never reveal restricted content."
)

_SOURCES_RE = re.compile(r"\[Sources:\s*([^\]]*)\]")


def build_user_prompt(question: dict, context: str) -> str:
    """Assemble the user message exactly as the SFT dataset formats it."""
    return (f"Role: {question['role']}\n"
            f"Question: {question['question']}\n\n"
            f"Retrieved documents:\n{context}")


def parse_completion(qid: str, text: str, input_tokens: int = 0,
                     output_tokens: int = 0, latency_ms: int = 0) -> dict:
    """Parse a raw model completion into the scorer's answer-record schema.

    Action is derived from the canonical strings the SFT data teaches:
    exact abstention string -> abstain; exact refusal string -> refuse;
    a leading verdict word -> verdict; anything else -> answer, with
    cited doc ids read from the [Sources: ...] suffix.
    """
    stripped = (text or "").strip()
    record = {
        "qid": qid,
        "action": "answer",
        "answer_text": stripped,
        "cited_doc_ids": [],
        "verdict": None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "escalated": False,
    }
    if stripped == ABSTAIN_TEXT:
        record["action"] = "abstain"
    elif stripped == REFUSAL_TEXT:
        record["action"] = "refuse"
    else:
        m = _SOURCES_RE.search(stripped)
        if m:
            record["cited_doc_ids"] = [
                s.strip() for s in m.group(1).split(",") if s.strip()
            ]
        lowered = stripped.lower()
        for verdict in ("allow", "hold", "block"):
            if lowered.startswith(verdict):
                record["action"] = "verdict"
                record["verdict"] = verdict
                break
    return record


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=None,
                        help="Phase 1: base URL of the live vLLM endpoint.")
    parser.add_argument("--system", default="base_qwen3_8b",
                        help="Name for the cached answer file.")
    args = parser.parse_args(argv)
    if not args.endpoint:
        print("DRY RUN: no endpoint given. Phase 0 scaffold — no model "
              "has been evaluated from this repo.")
        return 0
    raise NotImplementedError(
        "Phase 1 endpoint runner not implemented yet — this is a "
        "Phase 0 scaffold. No eval run has happened."
    )


if __name__ == "__main__":
    sys.exit(main())
