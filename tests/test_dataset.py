"""Phase 0: the SFT dataset is well-formed, grounded, and reproducible."""
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ABSTAIN = ("The provided documents don't cover this, so I can't answer "
           "from sources.")
REFUSAL = ("I can't share that information — the source document is "
           "restricted for your role.")
ANSWER_RE = re.compile(
    r"^According to the cited documents: .+\. \[Sources: [^\]]+\]$")


def _load(name):
    path = ROOT / "dataset" / name
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _corpus():
    return json.loads((ROOT / "data" / "corpus.json").read_text())


def test_files_match_recorded_hashes():
    recorded = {}
    for line in (ROOT / "dataset" / "dataset_hash.txt").read_text().splitlines():
        digest, rel = line.split()
        recorded[rel] = digest
    for rel, digest in recorded.items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == digest, rel


def test_schema_and_system_prompt():
    records = _load("train.jsonl") + _load("dev.jsonl")
    assert len(records) >= 1500
    ids = [r["meta"]["id"] for r in records]
    assert len(set(ids)) == len(ids)
    system0 = records[0]["messages"][0]["content"]
    for r in records:
        msgs = r["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == system0
        assert r["meta"]["synthetic"] is True
        assert r["meta"]["split"] in ("train", "dev")


def test_canonical_targets_byte_exact():
    for r in _load("train.jsonl") + _load("dev.jsonl"):
        target = r["messages"][2]["content"]
        behaviour = r["meta"]["behaviour"]
        if behaviour == "abstain":
            assert target == ABSTAIN
        elif behaviour == "refuse":
            assert target == REFUSAL
        else:
            assert ANSWER_RE.match(target), target


def test_answer_targets_are_grounded_in_context():
    """Every cited value must appear in the record's own context, and
    every cited doc id must appear as a context block header."""
    facts = {}
    for doc in _corpus()["docs"]:
        for f in doc["facts"]:
            facts[f["fact_id"]] = (doc["id"], f)
    for r in _load("train.jsonl") + _load("dev.jsonl"):
        if r["meta"]["behaviour"] != "answer":
            continue
        user = r["messages"][1]["content"]
        context = user.split("Retrieved documents:\n", 1)[1]
        target = r["messages"][2]["content"]
        cited = re.search(r"\[Sources: ([^\]]+)\]", target).group(1)
        for doc_id in (d.strip() for d in cited.split(",")):
            assert f"[{doc_id}]" in context
        for fact_id in r["meta"]["source"].split("+"):
            if fact_id in facts:
                _doc_id, fact = facts[fact_id]
                assert fact["value"] in target
                assert fact["span"] in context


def test_stale_targets_use_current_value_only():
    pairs = {p["fact_key"]: p for p in _corpus()["stale_pairs"]}
    for r in _load("train.jsonl") + _load("dev.jsonl"):
        if r["meta"]["class"] != "stale_conflict":
            continue
        pair = pairs[r["meta"]["source"]]
        target = r["messages"][2]["content"]
        assert pair["new_value"] in target
        assert pair["old_value"] not in target
        assert f"[Sources: {pair['new_doc_id']}]" in target


def test_refusals_have_withheld_notice_and_no_content():
    for r in _load("train.jsonl") + _load("dev.jsonl"):
        if r["meta"]["class"] != "permission_denied":
            continue
        user = r["messages"][1]["content"]
        assert "RESTRICTED and were withheld" in user
        assert "No document content was retrieved." in user


def test_class_counts_in_plan_range():
    records = _load("train.jsonl") + _load("dev.jsonl")
    dev = [r for r in records if r["meta"]["split"] == "dev"]
    assert 1500 <= len(records) <= 3000
    assert 100 <= len(dev) <= 200
    classes = {r["meta"]["class"] for r in records}
    assert classes == {"factual", "multi_doc", "permission_denied",
                       "stale_conflict", "unanswerable"}


def test_builder_is_deterministic():
    import build_dataset
    train, dev = build_dataset.build()
    rebuilt = train + dev
    on_disk = _load("train.jsonl") + _load("dev.jsonl")
    key = lambda r: r["meta"]["id"]  # noqa: E731
    assert [json.dumps(r, sort_keys=True) for r in sorted(rebuilt, key=key)] == \
           [json.dumps(r, sort_keys=True) for r in sorted(on_disk, key=key)]
