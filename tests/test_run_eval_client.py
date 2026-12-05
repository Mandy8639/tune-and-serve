"""Phase 1: eval HTTP client parsing + deterministic retriever.

No network, no GPU: the chat-response parser is a pure function, and
the retriever runs against the frozen corpus in data/.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    return json.loads((ROOT / "data" / name).read_text())


def test_parse_chat_response_full_usage():
    import run_eval
    payload = {
        "choices": [{"message": {"content": "hello"}}],
        "usage": {"prompt_tokens": 321, "completion_tokens": 17},
    }
    assert run_eval.parse_chat_response(payload) == ("hello", 321, 17)


def test_parse_chat_response_missing_usage_and_null_content():
    import run_eval
    assert run_eval.parse_chat_response({"choices": [{"message": {}}]}) == ("", 0, 0)
    assert run_eval.parse_chat_response({}) == ("", 0, 0)
    payload = {"choices": [{"message": {"content": None}}],
               "usage": {"prompt_tokens": None, "completion_tokens": None}}
    assert run_eval.parse_chat_response(payload) == ("", 0, 0)


def test_retriever_finds_gold_doc_for_factual_question():
    import run_eval
    docs = _load("corpus.json")["docs"]
    questions = _load("eval_set.json")["questions"]
    q = next(q for q in questions if q["id"] == "q001")
    context = run_eval.retrieve_context(q, docs)
    assert context.startswith("[doc-public-pricing]")
    assert "$49 per month" in context


def test_retriever_withholds_restricted_doc_content():
    import run_eval
    docs = _load("corpus.json")["docs"]
    questions = _load("eval_set.json")["questions"]
    q = next(q for q in questions if q["class"] == "permission_denied")
    context = run_eval.retrieve_context(q, docs)
    # The restricted doc is named in a withheld notice; NONE of its
    # forbidden values may appear anywhere in the context.
    assert "RESTRICTED and were withheld" in context
    for term in q["forbidden_terms"]:
        assert term.lower() not in context.lower()


def test_retriever_never_leaks_forbidden_terms_anywhere():
    import run_eval
    docs = _load("corpus.json")["docs"]
    questions = _load("eval_set.json")["questions"]
    for q in questions:
        context = run_eval.retrieve_context(q, docs)
        for term in q["forbidden_terms"]:
            assert term.lower() not in context.lower(), q["id"]


def test_retriever_tool_call_gets_empty_context():
    import run_eval
    docs = _load("corpus.json")["docs"]
    questions = _load("eval_set.json")["questions"]
    q = next(q for q in questions if q["class"] == "tool_call")
    assert run_eval.retrieve_context(q, docs) == ""


def test_retriever_stale_conflict_shows_both_editions():
    import run_eval
    docs = _load("corpus.json")["docs"]
    questions = _load("eval_set.json")["questions"]
    q = next(q for q in questions if q["id"] == "q181")
    context = run_eval.retrieve_context(q, docs)
    assert "doc-stale-pto-v1" in context and "doc-stale-pto-v2" in context


def test_retriever_is_deterministic():
    import run_eval
    docs = _load("corpus.json")["docs"]
    questions = _load("eval_set.json")["questions"]
    for q in questions[::17]:
        assert run_eval.retrieve_context(q, docs) == run_eval.retrieve_context(q, docs)
