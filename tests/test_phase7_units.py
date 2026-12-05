"""Phase 7: shared-prefix profile, cell plan, open-loop traffic math.

Pure functions only — the Phase 7 raw-log -> summary path that
results/phase7_benchmarks.json is recomputed from.
"""
import load_harness


def test_shared_prefix_prompts_share_one_context():
    """Every prompt carries the SAME context; only the question tail
    differs — the property the prefix-caching cells measure."""
    count_words = lambda text: len(text.split())  # noqa: E731
    prompts = load_harness.shared_prefix_prompts(
        6, target_tokens=300, count_tokens=count_words)
    assert len(prompts) == 6
    contexts = set()
    for messages in prompts:
        assert messages[0]["role"] == "system"
        user = messages[1]["content"]
        assert user.startswith("Retrieved documents:\n")
        context, _, tail = user.partition("\n\nRole: ")
        contexts.add(context)
        assert "Question: " in tail
    assert len(contexts) == 1  # one shared prefix for all requests
    context = contexts.pop()
    assert count_words(context) >= 300
    # Deterministic: a second build is byte-identical.
    again = load_harness.shared_prefix_prompts(
        6, target_tokens=300, count_tokens=count_words)
    assert again == prompts


def test_phase7_cells_plan():
    cells = load_harness.phase7_cells()
    names = [c["cell"] for c in cells]
    assert len(names) == len(set(names)) == 19
    assert {c["stage"] for c in cells} == {"fp8", "awq", "prefix", "serve32"}
    short = [c for c in cells if c["profile"] == "short"]
    assert len(short) == 15
    assert {c["concurrency"] for c in short} == {1, 8, 32}
    assert {c["model_key"] for c in short} == {
        "merged_bf16", "fp8", "awq", "base32", "tuned32"}
    assert all(c["n_requests"] == 96 for c in short)
    prefix = [c for c in cells if c["profile"] == "shared_prefix"]
    assert len(prefix) == 4
    assert {c["concurrency"] for c in prefix} == {8, 32}
    assert {c["model_key"] for c in prefix} == {"prefix_off", "prefix_on"}


def test_poisson_arrivals_deterministic_and_shaped():
    a = load_harness.poisson_arrivals(500, rate_per_s=2.0, seed=7)
    b = load_harness.poisson_arrivals(500, rate_per_s=2.0, seed=7)
    assert a == b and len(a) == 500
    assert all(x < y for x, y in zip(a, a[1:]))  # strictly increasing
    mean_gap = a[-1] / len(a)
    assert abs(mean_gap - 0.5) < 0.08  # ~1/rate, loose statistical bound
    # Horizon truncates: nothing past it, count is the random part.
    h = load_harness.poisson_arrivals(100000, rate_per_s=1.0, seed=42,
                                      horizon_s=1800.0)
    assert h and max(h) <= 1800.0 and len(h) < 100000


def _traffic_record(arrival, total, ttft=100.0, error=None, profile="short"):
    return {"arrival_s": arrival, "start_s": arrival, "queue_ms": 0.0,
            "ttft_ms": None if error else ttft, "total_ms": total,
            "output_tokens": 0 if error else 10,
            "prompt_tokens": None if error else 300,
            "error": error, "profile": profile}


def test_summarize_traffic_buckets_and_slo():
    records = [
        _traffic_record(10.0, 2000.0),                    # bucket 0, ok
        _traffic_record(20.0, 9000.0, ttft=1500.0),       # bucket 0, slow
        _traffic_record(30.0, 5.0, error="URLError: x"),  # bucket 0, error
        _traffic_record(400.0, 3000.0, profile="long"),   # bucket 1
    ]
    s = load_harness.summarize_traffic(records, wall_ms=500000.0,
                                       bucket_s=300.0)
    overall = s["overall"]
    assert overall["n_requests"] == 4 and overall["n_errors"] == 1
    # SLO fractions over the 3 successful requests.
    assert abs(overall["slo"]["latency_le_5000ms"] - 2 / 3) < 1e-9
    assert abs(overall["slo"]["latency_le_10000ms"] - 1.0) < 1e-9
    assert abs(overall["slo"]["ttft_le_1000ms"] - 2 / 3) < 1e-9
    assert set(s["profiles"]) == {"short", "long"}
    assert s["profiles"]["long"]["n_requests"] == 1
    assert [b["bucket_start_s"] for b in s["buckets"]] == [0.0, 300.0]
    assert s["buckets"][0]["n_requests"] == 3
    assert s["buckets"][0]["n_errors"] == 1
    assert s["buckets"][1]["latency_p50_ms"] == 3000.0


def test_run_open_load_with_stubbed_client(monkeypatch):
    """The open-loop driver stamps arrival/queue/profile onto the
    stream client's records and preserves job order."""
    def fake_stream(endpoint, model, messages, max_tokens=256):
        return {"ttft_ms": 50.0, "total_ms": 400.0, "output_tokens": 7,
                "prompt_tokens": 321, "error": None}

    monkeypatch.setattr(load_harness, "stream_completion", fake_stream)
    jobs = [
        {"arrival_s": 0.0, "model": "m", "messages": [], "profile": "short"},
        {"arrival_s": 0.05, "model": "m", "messages": [], "profile": "long"},
        {"arrival_s": 0.10, "model": "m", "messages": [], "profile": "short"},
    ]
    records, wall_ms = load_harness.run_open_load(
        "http://127.0.0.1:9", jobs, max_in_flight=4)
    assert wall_ms >= 100.0  # honoured the last arrival offset
    assert [r["profile"] for r in records] == ["short", "long", "short"]
    assert all(r["queue_ms"] >= 0.0 for r in records)
    assert records[0]["arrival_s"] == 0.0 and records[2]["arrival_s"] == 0.10
    summary = load_harness.summarize_traffic(records, wall_ms)
    assert summary["overall"]["n_requests"] == 3
    assert summary["overall"]["n_errors"] == 0
