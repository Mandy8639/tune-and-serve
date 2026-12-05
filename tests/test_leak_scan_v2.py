"""Phase 5: leak scan v2 passes on the shipped dataset v2 files, and
its negative controls prove each check actually detects leaks."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _eval():
    questions = json.loads(
        (ROOT / "data" / "eval_set.json").read_text())["questions"]
    corpus = json.loads((ROOT / "data" / "corpus.json").read_text())
    return questions, corpus


def _record(user_text, target="According to the cited documents: x. [Sources: d]"):
    return {
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": target},
        ],
        "meta": {"id": "poison-1"},
    }


def test_leak_scan_v2_passes():
    import leak_scan_v2
    records = leak_scan_v2.load_records(
        [str(ROOT / "dataset" / "train_v2.jsonl"),
         str(ROOT / "dataset" / "dev_v2.jsonl")])
    questions, corpus = _eval()
    result = leak_scan_v2.scan(records, questions, corpus)
    assert result["forbidden_hits"] == []
    assert result["exact_question_duplicates"] == []
    assert result["question_8gram_overlaps"] == []
    assert result["content_8gram_overlaps"] == []
    assert result["eval_question_substring_hits"] == []
    assert result["passed"] is True


def test_detects_forbidden_term():
    import leak_scan_v2
    questions, corpus = _eval()
    term = next(t for q in questions for t in q["forbidden_terms"])
    poisoned = [_record(
        f"Role: employee\nQuestion: what is this?\n\n"
        f"Retrieved documents:\n{term}")]
    result = leak_scan_v2.scan(poisoned, questions, corpus)
    assert result["passed"] is False
    assert result["forbidden_hits"]


def test_detects_exact_eval_question():
    import leak_scan_v2
    questions, corpus = _eval()
    q = questions[0]["question"]
    poisoned = [_record(
        f"Role: employee\nQuestion: {q}\n\nRetrieved documents:\n")]
    result = leak_scan_v2.scan(poisoned, questions, corpus)
    assert result["passed"] is False
    assert result["exact_question_duplicates"]


def test_detects_eval_corpus_content():
    import leak_scan_v2
    questions, corpus = _eval()
    span = next(f["span"] for d in corpus["docs"] for f in d["facts"]
                if len(f["span"].split()) >= 10)
    poisoned = [_record(
        f"Role: employee\nQuestion: what is the policy?\n\n"
        f"Retrieved documents:\n[xx] {span}")]
    result = leak_scan_v2.scan(poisoned, questions, corpus)
    assert result["passed"] is False
    assert result["content_8gram_overlaps"]
