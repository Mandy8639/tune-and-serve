"""Phase 0: leak scan passes on the shipped dataset files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_leak_scan_passes():
    import leak_scan
    records = leak_scan.load_records(
        [str(ROOT / "dataset" / "train.jsonl"),
         str(ROOT / "dataset" / "dev.jsonl")])
    eval_questions = json.loads(
        (ROOT / "data" / "eval_set.json").read_text())["questions"]
    result = leak_scan.scan(records, eval_questions)
    assert result["forbidden_hits"] == []
    assert result["exact_question_duplicates"] == []
    assert result["question_8gram_overlaps"] == []
    assert result["passed"] is True


def test_leak_scan_actually_detects_leaks():
    """Negative control: a planted forbidden term must be caught."""
    import leak_scan
    eval_questions = json.loads(
        (ROOT / "data" / "eval_set.json").read_text())["questions"]
    term = next(t for q in eval_questions for t in q["forbidden_terms"])
    poisoned = [{
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "Role: employee\nQuestion: what?\n\n"
                                        f"Retrieved documents:\n{term}"},
            {"role": "assistant", "content": "a"},
        ],
        "meta": {"id": "poison-1"},
    }]
    result = leak_scan.scan(poisoned, eval_questions)
    assert result["passed"] is False
    assert result["forbidden_hits"]
