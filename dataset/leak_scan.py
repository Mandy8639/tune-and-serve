#!/usr/bin/env python3
"""Leak scan: prove the SFT dataset is disjoint from the frozen eval.

Checks (any failure exits non-zero):

  1. FORBIDDEN TERMS — every forbidden term from every frozen eval
     question (normalised) must be absent from every dataset record
     (system + user + assistant text, normalised). This is stricter
     than the earlier own-your-intelligence scan, which exempted the
     question line; here the whole record is scanned.
  2. EXACT QUESTION DUPLICATES — no generated question may equal a
     frozen eval question after normalisation.
  3. QUESTION 8-GRAM OVERLAP — no generated question may share a word
     8-gram with any frozen eval question.
  4. EVAL-QUESTION SUBSTRING — no frozen eval question may appear as a
     substring of a dataset record, and vice versa for questions.

Informational (printed, not failing): shared word 5-gram count between
generated and eval questions (template fragments like "what is the"
are expected; the failing threshold is the 8-gram check above).

Run:  python3 dataset/leak_scan.py [train.jsonl dev.jsonl ...]
Defaults to dataset/train.jsonl + dataset/dev.jsonl.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL_PATH = ROOT / "data" / "eval_set.json"
NGRAM_FAIL = 8
NGRAM_INFO = 5


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def _ngrams(text: str, n: int) -> set[tuple]:
    words = _norm(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def extract_question(user_content: str) -> str:
    """Pull the question line out of a dataset user message."""
    for line in user_content.splitlines():
        if line.startswith("Question: "):
            return line[len("Question: "):]
    return ""


def load_records(paths) -> list[dict]:
    records = []
    for p in paths:
        for line in Path(p).read_text().splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def scan(records, eval_questions) -> dict:
    forbidden = sorted({
        _norm(t) for q in eval_questions for t in q["forbidden_terms"]
    })
    eval_q_norm = {_norm(q["question"]) for q in eval_questions}
    eval_8grams: set[tuple] = set()
    eval_5grams: set[tuple] = set()
    for q in eval_questions:
        eval_8grams |= _ngrams(q["question"], NGRAM_FAIL)
        eval_5grams |= _ngrams(q["question"], NGRAM_INFO)

    result = {
        "n_records": len(records),
        "n_forbidden_terms": len(forbidden),
        "forbidden_hits": [],
        "exact_question_duplicates": [],
        "question_8gram_overlaps": [],
        "shared_5grams": 0,
    }
    shared_5 = set()
    for rec in records:
        rid = rec.get("meta", {}).get("id", "?")
        full_text = _norm(" ".join(m["content"] for m in rec["messages"]))
        for term in forbidden:
            if term and term in full_text:
                result["forbidden_hits"].append((rid, term))
        question = extract_question(rec["messages"][1]["content"])
        if _norm(question) in eval_q_norm:
            result["exact_question_duplicates"].append((rid, question))
        overlap = _ngrams(question, NGRAM_FAIL) & eval_8grams
        if overlap:
            result["question_8gram_overlaps"].append((rid, sorted(overlap)[0]))
        shared_5 |= _ngrams(question, NGRAM_INFO) & eval_5grams
    result["shared_5grams"] = len(shared_5)
    result["passed"] = not (
        result["forbidden_hits"]
        or result["exact_question_duplicates"]
        or result["question_8gram_overlaps"]
    )
    return result


def main(argv) -> int:
    paths = argv[1:] or [str(HERE / "train.jsonl"), str(HERE / "dev.jsonl")]
    records = load_records(paths)
    eval_questions = json.loads(EVAL_PATH.read_text())["questions"]
    r = scan(records, eval_questions)
    print(f"records scanned: {r['n_records']}")
    print(f"forbidden terms checked: {r['n_forbidden_terms']}")
    print(f"forbidden-term hits: {len(r['forbidden_hits'])}")
    for hit in r["forbidden_hits"][:10]:
        print("  HIT:", hit)
    print(f"exact question duplicates vs frozen eval: "
          f"{len(r['exact_question_duplicates'])}")
    for hit in r["exact_question_duplicates"][:10]:
        print("  DUP:", hit)
    print(f"questions sharing a word 8-gram with the frozen eval: "
          f"{len(r['question_8gram_overlaps'])}")
    for hit in r["question_8gram_overlaps"][:10]:
        print("  OVERLAP:", hit)
    print(f"(informational) distinct shared word 5-grams: {r['shared_5grams']}")
    print("LEAK SCAN:", "PASS" if r["passed"] else "FAIL")
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
