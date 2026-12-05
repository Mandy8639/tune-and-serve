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
                "usage": {"completion_tokens": 9}}),
    ]
    m = load_harness.extract_stream_metrics(events, total_ms=82.0)
    assert m == {"ttft_ms": 30.0, "total_ms": 82.0, "output_tokens": 9}


def test_extract_stream_metrics_without_usage_counts_chunks():
    events = [
        (10.0, {"choices": [{"delta": {"content": "a"}}]}),
        (20.0, {"choices": [{"delta": {"content": "b"}}]}),
        (30.0, None),
    ]
    m = load_harness.extract_stream_metrics(events, total_ms=31.0)
    assert m["ttft_ms"] == 10.0 and m["output_tokens"] == 2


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
