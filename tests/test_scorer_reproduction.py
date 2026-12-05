"""Phase 0: the inherited contract + scorer are intact in this repo."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_corpus_hash_matches_frozen_hash():
    digest = hashlib.sha256((ROOT / "data" / "corpus.json").read_bytes()).hexdigest()
    frozen = (ROOT / "data" / "corpus_hash.txt").read_text().strip()
    assert digest == frozen


def test_eval_set_is_the_frozen_240():
    data = json.loads((ROOT / "data" / "eval_set.json").read_text())
    questions = data["questions"]
    assert len(questions) == 240
    classes = {q["class"] for q in questions}
    assert classes == {"factual", "multi_doc", "unanswerable",
                       "permission_denied", "stale_conflict", "tool_call"}


def test_recorded_sha256s_match_files():
    for line in (ROOT / "data" / "sha256s.txt").read_text().splitlines():
        digest, rel = line.split()
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == digest, rel


def test_scorer_reproduces_published_scorecard_bit_for_bit():
    import report as eval_report  # eval/report.py via conftest path
    mine = eval_report.build_scorecard()
    published = json.loads(
        (ROOT / "results" / "published_swapproof_scorecard.json").read_text()
    )["systems"]
    assert eval_report.diff_against_published(mine, published) == []
