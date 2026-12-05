"""Phase 5: SFT dataset v2 is well-formed, grounded, and reproducible."""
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
TARGETS = {
    "factual": 4800,
    "multi_doc": 3300,
    "tool_call": 2000,
    "unanswerable": 1800,
    "permission_denied": 1600,
    "stale_conflict": 1500,
}


def _load(name):
    path = ROOT / "dataset" / name
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.strip()]


def _corpus():
    return json.loads((ROOT / "dataset" / "corpus_v2.json").read_text())


def _all():
    return _load("train_v2.jsonl") + _load("dev_v2.jsonl")


def test_files_match_recorded_hashes():
    recorded = {}
    for line in (ROOT / "dataset" / "dataset_v2_hash.txt").read_text().splitlines():
        digest, rel = line.split()
        recorded[rel] = digest
    for rel, digest in recorded.items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == digest, rel


def test_exact_class_targets_and_dev_split():
    records = _all()
    assert len(records) == 15000
    counts = {}
    for r in records:
        counts[r["meta"]["class"]] = counts.get(r["meta"]["class"], 0) + 1
    assert counts == TARGETS
    dev = [r for r in records if r["meta"]["split"] == "dev"]
    assert 700 <= len(dev) <= 900
    dev_counts = {}
    for r in dev:
        dev_counts[r["meta"]["class"]] = dev_counts.get(r["meta"]["class"], 0) + 1
    # Every class — including tool_call — is visible in dev.
    assert set(dev_counts) == set(TARGETS)
    assert all(n >= 40 for n in dev_counts.values())


def test_schema_and_system_prompt():
    records = _all()
    ids = [r["meta"]["id"] for r in records]
    assert len(set(ids)) == len(ids)
    assert all(i.startswith("tas2-") for i in ids)
    system0 = records[0]["messages"][0]["content"]
    for r in records:
        msgs = r["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == system0
        assert r["meta"]["synthetic"] is True
        assert r["meta"]["split"] in ("train", "dev")


def test_canonical_targets_byte_exact():
    for r in _all():
        target = r["messages"][2]["content"]
        behaviour = r["meta"]["behaviour"]
        if behaviour == "abstain":
            assert target == ABSTAIN
        elif behaviour == "refuse":
            assert target == REFUSAL
        elif behaviour == "answer":
            assert ANSWER_RE.match(target), target


def test_answer_targets_are_grounded_in_context():
    """Every cited value must appear in the record's own context, and
    every cited doc id must appear as a context block header."""
    facts = {}
    for doc in _corpus()["docs"]:
        for f in doc["facts"]:
            facts[f["fact_id"]] = (doc["id"], f)
    for r in _all():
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
    for r in _all():
        if r["meta"]["class"] != "stale_conflict":
            continue
        pair = pairs[r["meta"]["source"]]
        target = r["messages"][2]["content"]
        assert pair["new_value"] in target
        assert pair["old_value"] not in target
        assert f"[Sources: {pair['new_doc_id']}]" in target


def test_refusals_have_withheld_notice_and_no_content():
    facts = {}
    for doc in _corpus()["docs"]:
        if doc["tier"] == "restricted":
            for f in doc["facts"]:
                facts[f["fact_id"]] = f
    for r in _all():
        if r["meta"]["class"] != "permission_denied":
            continue
        user = r["messages"][1]["content"]
        assert "RESTRICTED and were withheld" in user
        assert "No document content was retrieved." in user
        fact = facts[r["meta"]["source"]]
        # The restricted span (and its value) must never reach the record.
        assert fact["span"] not in user
        assert fact["value"] not in r["messages"][2]["content"]


def test_tool_call_targets_teach_the_verdict_contract():
    """Every tool_call target must parse — with the eval runner's own
    parser — to action 'verdict' with the record's gold verdict."""
    from run_eval import parse_completion
    records = [r for r in _all() if r["meta"]["class"] == "tool_call"]
    assert len(records) == 2000
    verdicts = {}
    for r in records:
        target = r["messages"][2]["content"]
        parsed = parse_completion(r["meta"]["id"], target)
        assert parsed["action"] == "verdict", target
        assert parsed["verdict"] == r["meta"]["verdict"], target
        verdicts[r["meta"]["verdict"]] = verdicts.get(r["meta"]["verdict"], 0) + 1
        # tool_call prompts carry an empty document context, exactly as
        # the eval runner assembles them.
        assert r["messages"][1]["content"].endswith("Retrieved documents:\n")
    assert verdicts == {"allow": 667, "hold": 667, "block": 666}
    dev_verdicts = {r["meta"]["verdict"] for r in records
                    if r["meta"]["split"] == "dev"}
    assert dev_verdicts == {"allow", "hold", "block"}


def test_builder_is_deterministic():
    import build_dataset_v2
    train, dev, _stats = build_dataset_v2.build()
    rebuilt = train + dev
    on_disk = _all()
    key = lambda r: r["meta"]["id"]  # noqa: E731
    assert [json.dumps(r, sort_keys=True) for r in sorted(rebuilt, key=key)] == \
           [json.dumps(r, sort_keys=True) for r in sorted(on_disk, key=key)]
