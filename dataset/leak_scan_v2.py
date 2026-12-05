#!/usr/bin/env python3
"""Leak scan v2: prove SFT dataset v2 is disjoint from the frozen eval.

Dataset v2 is generated from a NEW corpus (dataset/corpus_v2.json),
so this scan is stricter than the v1 scan: it checks the records
against BOTH the frozen eval questions AND the frozen eval corpus
documents (data/corpus.json). Any failure exits non-zero.

Checks (any hit = FAIL):

  1. FORBIDDEN TERMS — every forbidden term from every frozen eval
     question (normalised) must be absent from every dataset record
     (system + user + assistant text, normalised).
  2. EXACT QUESTION DUPLICATES — no generated question may equal a
     frozen eval question after normalisation.
  3. QUESTION 8-GRAM OVERLAP — no generated question may share a word
     8-gram with any frozen eval question.
  4. CONTENT 8-GRAM OVERLAP vs EVAL CORPUS — no record may share a
     word 8-gram with any frozen eval corpus document text (title +
     fact keys + fact spans + fact questions). Before this check, the
     fixed contract boilerplate is stripped from the record text: the
     system prompt, the canonical abstain/refusal strings, and any
     withheld-notice line. Those strings are the task contract itself
     (the eval runner generates the same withheld notice), not corpus
     content; everything else in the record — questions, retrieved
     context spans, and answer targets — is checked in full.
  5. EVAL-QUESTION SUBSTRING — no frozen eval question (normalised)
     may appear as a substring of any record's normalised text.

Informational (printed, not failing): distinct shared word 5-gram
counts for questions and for content (short template fragments are
expected; the failing threshold is the 8-gram checks above).

The scan writes a machine-readable report to
dataset/leak_scan_v2_report.json (when run as a script).

Run:  python3 dataset/leak_scan_v2.py [train_v2.jsonl dev_v2.jsonl ...]
Defaults to dataset/train_v2.jsonl + dataset/dev_v2.jsonl.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVAL_PATH = ROOT / "data" / "eval_set.json"
CORPUS_PATH = ROOT / "data" / "corpus.json"
REPORT_PATH = HERE / "leak_scan_v2_report.json"
NGRAM_FAIL = 8
NGRAM_INFO = 5

# Contract boilerplate stripped before the content-overlap check
# (check 4 only). Verbatim from dataset/build_dataset_v2.py.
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
_WITHHELD_RE = re.compile(
    r"Retrieval result: document\(s\) \S+ matched this question but are "
    r"RESTRICTED and were withheld by the permission filter for role "
    r"'\S+'. No document content was retrieved\.")


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def _ngrams(text: str, n: int) -> set[tuple]:
    words = _norm(text).split()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def extract_question(user_content: str) -> str:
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


def corpus_texts(corpus: dict) -> list[str]:
    """The text of each frozen-eval corpus document (one string per doc)."""
    texts = []
    for doc in corpus["docs"]:
        parts = [doc.get("title", ""), doc.get("id", "")]
        for fact in doc["facts"]:
            parts += [fact.get("key", ""), fact.get("span", ""),
                      fact.get("question", "")]
        texts.append(" ".join(parts))
    return texts


def _content_text(record: dict) -> str:
    """Record text with contract boilerplate stripped (for check 4)."""
    parts = []
    for msg in record["messages"]:
        text = msg["content"]
        if msg["role"] == "system":
            continue  # the system prompt is the contract, checked nowhere
        parts.append(text)
    text = "\n".join(parts)
    text = text.replace(ABSTAIN_TEXT, " ")
    text = text.replace(REFUSAL_TEXT, " ")
    text = _WITHHELD_RE.sub(" ", text)
    return text


def scan(records, eval_questions, eval_corpus) -> dict:
    forbidden = sorted({
        _norm(t) for q in eval_questions for t in q["forbidden_terms"]
    })
    eval_q_norm = {_norm(q["question"]) for q in eval_questions}
    eval_8grams: set[tuple] = set()
    eval_5grams: set[tuple] = set()
    for q in eval_questions:
        eval_8grams |= _ngrams(q["question"], NGRAM_FAIL)
        eval_5grams |= _ngrams(q["question"], NGRAM_INFO)

    corpus_8grams: set[tuple] = set()
    corpus_5grams: set[tuple] = set()
    for text in corpus_texts(eval_corpus):
        corpus_8grams |= _ngrams(text, NGRAM_FAIL)
        corpus_5grams |= _ngrams(text, NGRAM_INFO)

    result = {
        "n_records": len(records),
        "n_forbidden_terms": len(forbidden),
        "n_eval_questions": len(eval_questions),
        "n_eval_corpus_docs": len(eval_corpus["docs"]),
        "forbidden_hits": [],
        "exact_question_duplicates": [],
        "question_8gram_overlaps": [],
        "content_8gram_overlaps": [],
        "eval_question_substring_hits": [],
        "shared_question_5grams": 0,
        "shared_content_5grams": 0,
    }
    shared_q5: set[tuple] = set()
    shared_c5: set[tuple] = set()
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
            result["question_8gram_overlaps"].append(
                (rid, " ".join(sorted(overlap)[0])))
        shared_q5 |= _ngrams(question, NGRAM_INFO) & eval_5grams
        content = _content_text(rec)
        coverlap = _ngrams(content, NGRAM_FAIL) & corpus_8grams
        if coverlap:
            result["content_8gram_overlaps"].append(
                (rid, " ".join(sorted(coverlap)[0])))
        shared_c5 |= _ngrams(content, NGRAM_INFO) & corpus_5grams
        for qn in eval_q_norm:
            if len(qn) > 30 and qn in full_text:
                result["eval_question_substring_hits"].append((rid, qn[:60]))
                break
    result["shared_question_5grams"] = len(shared_q5)
    result["shared_content_5grams"] = len(shared_c5)
    result["passed"] = not (
        result["forbidden_hits"]
        or result["exact_question_duplicates"]
        or result["question_8gram_overlaps"]
        or result["content_8gram_overlaps"]
        or result["eval_question_substring_hits"]
    )
    return result


def main(argv) -> int:
    paths = argv[1:] or [str(HERE / "train_v2.jsonl"),
                         str(HERE / "dev_v2.jsonl")]
    records = load_records(paths)
    eval_questions = json.loads(EVAL_PATH.read_text())["questions"]
    eval_corpus = json.loads(CORPUS_PATH.read_text())
    r = scan(records, eval_questions, eval_corpus)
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
    print(f"records sharing a word 8-gram with the frozen eval corpus: "
          f"{len(r['content_8gram_overlaps'])}")
    for hit in r["content_8gram_overlaps"][:10]:
        print("  CONTENT OVERLAP:", hit)
    print(f"eval questions found as substrings of records: "
          f"{len(r['eval_question_substring_hits'])}")
    for hit in r["eval_question_substring_hits"][:10]:
        print("  SUBSTRING:", hit)
    print(f"(informational) distinct shared question 5-grams: "
          f"{r['shared_question_5grams']}")
    print(f"(informational) distinct shared content 5-grams: "
          f"{r['shared_content_5grams']}")
    print("LEAK SCAN V2:", "PASS" if r["passed"] else "FAIL")
    REPORT_PATH.write_text(json.dumps(r, indent=1, sort_keys=True,
                                      default=str) + "\n")
    print(f"report written to {REPORT_PATH.relative_to(ROOT)}")
    return 0 if r["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
