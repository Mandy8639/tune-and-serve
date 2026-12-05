"""Phase 1: benchmark SSE parsing + run-summary statistics.

Pure functions only — the raw-log -> summary path that
results/smoke_benchmark.json is recomputed from.
"""
import json

import load_harness


def test_parse_sse_line_variants():
    assert load_harness.parse_sse_line('data: {"a": 1}') == {"a": 1}
    assert load_harness.parse_sse_line("data: [DONE]") is None
    assert load_harness.parse_sse_line("") is None
    assert load_harness.parse_sse_line(": keep-alive") is None
    assert load_harness.parse_sse_line("data: not-json") is None


def test_extract_stream_metrics_with_usage():
    events = [
        (12.0, {"choices": [{"delta": {"role": "assistant"}}]}),
        (30.0, {"choices": [{"delta": {"content": "According"}}]}),
        (55.0, {"choices": [{"delta": {"content": " to"}}]}),
        (80.0, {"choices": [{"delta": {}}],
                "usage": {"completion_tokens": 9, "prompt_tokens": 321}}),
    ]
    m = load_harness.extract_stream_metrics(events, total_ms=82.0)
    assert m == {"ttft_ms": 30.0, "total_ms": 82.0, "output_tokens": 9,
                 "prompt_tokens": 321}


def test_extract_stream_metrics_without_usage_counts_chunks():
    events = [
        (10.0, {"choices": [{"delta": {"content": "a"}}]}),
        (20.0, {"choices": [{"delta": {"content": "b"}}]}),
        (30.0, None),
    ]
    m = load_harness.extract_stream_metrics(events, total_ms=31.0)
    assert m["ttft_ms"] == 10.0 and m["output_tokens"] == 2
    assert m["prompt_tokens"] is None


def test_percentile_nearest_rank():
    assert load_harness.percentile([], 50) == 0.0
    assert load_harness.percentile([5.0], 95) == 5.0
    vals = [float(i) for i in range(1, 17)]  # 1..16
    assert load_harness.percentile(vals, 50) == 8.0
    assert load_harness.percentile(vals, 95) == 16.0


def test_summarize_run_math():
    records = [
        {"ttft_ms": 100.0, "total_ms": 600.0, "output_tokens": 11, "error": None},
        {"ttft_ms": 200.0, "total_ms": 1200.0, "output_tokens": 21, "error": None},
        {"ttft_ms": None, "total_ms": 5.0, "output_tokens": 0,
         "error": "URLError: boom"},
    ]
    s = load_harness.summarize_run(records, wall_ms=2000.0)
    assert s["n_requests"] == 3 and s["n_errors"] == 1
    assert abs(s["error_rate"] - 1 / 3) < 1e-9
    assert s["ttft_p50_ms"] == 100.0 and s["ttft_p95_ms"] == 200.0
    # TPOT: (600-100)/10 = 50 ; (1200-200)/20 = 50 -> mean 50
    assert s["tpot_ms"] == 50.0
    assert s["output_tokens"] == 32
    assert s["output_tokens_per_sec"] == 16.0
    assert s["requests_per_sec"] == 1.0


def test_summarize_run_empty():
    s = load_harness.summarize_run([], wall_ms=0.0)
    assert s["n_requests"] == 0 and s["error_rate"] == 0.0
    assert s["ttft_p50_ms"] == 0.0 and s["tpot_ms"] == 0.0
    assert s["latency_p50_ms"] == 0.0 and s["prompt_tokens_mean"] == 0.0


def test_summarize_run_latency_and_prompt_tokens():
    records = [
        {"ttft_ms": 100.0, "total_ms": 600.0, "output_tokens": 11,
         "prompt_tokens": 300, "error": None},
        {"ttft_ms": 200.0, "total_ms": 1200.0, "output_tokens": 21,
         "prompt_tokens": 340, "error": None},
        {"ttft_ms": None, "total_ms": 5.0, "output_tokens": 0,
         "prompt_tokens": None, "error": "URLError: boom"},
    ]
    s = load_harness.summarize_run(records, wall_ms=2000.0)
    # End-to-end latency percentiles over the two successful requests.
    assert s["latency_p50_ms"] == 600.0 and s["latency_p95_ms"] == 1200.0
    # Prompt tokens counted from successful requests only.
    assert s["prompt_tokens"] == 640 and s["prompt_tokens_mean"] == 320.0


def test_long_context_prompts_deterministic_and_sized():
    """Long prompts: same seed -> identical prompts; context reaches
    the token target under the injected counter."""
    count_words = lambda text: len(text.split())  # noqa: E731
    a = load_harness.long_context_prompts(4, target_tokens=300,
                                          count_tokens=count_words)
    b = load_harness.long_context_prompts(4, target_tokens=300,
                                          count_tokens=count_words)
    assert a == b and len(a) == 4
    for messages in a:
        assert messages[0]["role"] == "system"
        user = messages[1]["content"]
        assert user.startswith("Role: ")
        context = user.split("Retrieved documents:\n", 1)[1]
        assert count_words(context) >= 300
        # Long means long: far beyond the ~360-token eval prompt shape.
        assert len(context) > 1500


def test_phase3_cells_plan():
    cells = load_harness.phase3_cells()
    assert len(cells) == 20
    names = [c["cell"] for c in cells]
    assert len(set(names)) == 20
    assert {c["served_model_name"] for c in cells} == {
        "qwen3-8b-base", "qwen3-8b-tuned"}
    by_key = {(c["model_key"], c["profile"], c["concurrency"]) for c in cells}
    assert len(by_key) == 20
    # Base and tuned sit adjacent at each (profile, concurrency).
    for i in range(0, 20, 2):
        pair = cells[i:i + 2]
        assert pair[0]["profile"] == pair[1]["profile"]
        assert pair[0]["concurrency"] == pair[1]["concurrency"]
        assert {pair[0]["model_key"], pair[1]["model_key"]} == {"base", "tuned"}


def test_smoke_raw_log_shape_roundtrip(tmp_path):
    """A raw log written by the harness re-summarises to itself."""
    records = [
        {"ttft_ms": 50.0, "total_ms": 250.0, "output_tokens": 5, "error": None},
    ]
    summary = load_harness.summarize_run(records, wall_ms=250.0)
    path = tmp_path / "smoke.json"
    path.write_text(json.dumps({"summary": summary, "records": records}))
    loaded = json.loads(path.read_text())
    assert load_harness.summarize_run(
        loaded["records"], loaded["summary"]["wall_ms"]) == loaded["summary"]
