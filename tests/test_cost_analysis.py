"""Phase 4 cost analysis: figures must recompute from the committed
Phase 1-3 artifacts and match hand-checkable values."""
import cost_analysis


def test_rate_matches_phase_ledgers():
    # Every phase ledger used Modal's published L4 rate, plan section 8.
    assert cost_analysis.L4_RATE_PER_GPU_S == 0.000206
    assert abs(cost_analysis.L4_RATE_PER_GPU_H - 0.7416) < 1e-9


def test_cell_cost_hand_computed():
    data = cost_analysis.build()
    cell = next(c for c in data["serving_cells"]
                if c["model"] == "base" and c["profile"] == "short"
                and c["concurrency"] == 32)
    # results/benchmarks.json: base short c32 requests_per_sec.
    expected = 0.000206 / 5.531170682839568 * 1000
    assert abs(cell["cost_per_1000_requests_usd"] - expected) < 1e-9
    assert cell["n_requests"] == 96


def test_project_total_is_sum_of_phase_estimates():
    total = cost_analysis.build()["project_reproduce_total"]
    # Phase 1 manifest $0.06 + Phase 2 ledger $0.8744 + Phase 3 ledger $0.7307.
    assert abs(total["total_estimate_usd"] - 1.6651) < 1e-6
    assert abs(total["total_gpu_s"] - (290.6 + 4244.5 + 3547.0)) < 1e-6
    assert total["total_estimate_usd"] < total["budget_usd"]


def test_selected_adapter_cost_from_ledger():
    sel = cost_analysis.build()["training"]["selected_adapter"]
    assert sel["train_gpu_s"] == 3133.5
    assert sel["train_estimate_usd"] == 0.6455
    assert abs(sel["train_plus_dev_eval_estimate_usd"] - 0.7065) < 1e-6


def test_hosted_comparison_shape_and_bounds():
    data = cost_analysis.build()
    assert data["hosted_reference"]["kind"] == (
        "external_price_reference_not_a_measurement")
    assert len(data["hosted_comparison"]) == 4
    for h in data["hosted_comparison"]:
        assert 0.0 < h["breakeven_utilization"] < 1.0
        assert h["hosted_api"]["cost_per_1000_requests_usd"] > 0
