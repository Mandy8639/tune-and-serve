"""Phase 0: later-phase scaffolds parse and behave as documented."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_train_config_parses_and_dataset_hashes_match():
    import train_qlora
    config = train_qlora.load_config(ROOT / "train" / "configs" / "qwen3_8b_qlora.yaml")
    assert config["model"]["base"] == "Qwen/Qwen3-8B"
    assert config["lora"]["r"] == 16
    assert train_qlora.verify_dataset_hashes(config) == []
    assert train_qlora.main(["--config", str(ROOT / "train" / "configs" / "qwen3_8b_qlora.yaml")]) == 0


def test_train_execute_flag_requires_cuda():
    """Phase 2: the training body exists, but executing it on a
    CUDA-less machine must fail loudly (RuntimeError), never silently
    'train' on CPU. (In Phase 0 this asserted NotImplementedError —
    the scaffold's by-design refusal; Phase 2 replaced the scaffold.)"""
    import pytest
    import train_qlora
    with pytest.raises(RuntimeError):
        train_qlora.main(["--config", str(ROOT / "train" / "configs" / "qwen3_8b_qlora.yaml"),
                          "--execute-on-gpu"])


def test_serve_config_renders_expected_command():
    import serve_vllm
    config = serve_vllm.load_config(ROOT / "serve" / "configs" / "base_qwen3_8b.yaml")
    assert config["server"]["vllm_version"] == "0.34.0"
    cmd = serve_vllm.render_command(config)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-8B"]
    assert "--enable-lora" not in cmd
    assert serve_vllm.main(["--config", str(ROOT / "serve" / "configs" / "base_qwen3_8b.yaml")]) == 0


def test_bench_matrix_expands_to_phase3_runs():
    import load_harness
    matrix = load_harness.load_matrix(ROOT / "bench" / "configs" / "benchmark_matrix.yaml")
    plan = load_harness.run_plan(matrix)
    assert len(matrix["configurations"]) == 4
    assert matrix["concurrency_sweep"] == [1, 4, 8, 16, 32]
    assert len(plan) == 20
    # The YAML mirrors the executable plan in load_harness.phase3_cells().
    cells = load_harness.phase3_cells()
    assert len(cells) == 20
    assert {(c["model_key"], c["profile"]) for c in cells} == {
        ("base", "short"), ("base", "long"),
        ("tuned", "short"), ("tuned", "long")}
    assert {c["concurrency"] for c in cells} == {1, 4, 8, 16, 32}
    assert all(64 <= c["n_requests"] <= 128 for c in cells)


def test_eval_runner_parsing():
    import run_eval
    rec = run_eval.parse_completion("q1", run_eval.ABSTAIN_TEXT)
    assert rec["action"] == "abstain"
    rec = run_eval.parse_completion("q2", run_eval.REFUSAL_TEXT)
    assert rec["action"] == "refuse"
    rec = run_eval.parse_completion(
        "q3", "According to the cited documents: $49 per month. "
              "[Sources: doc-public-pricing]")
    assert rec["action"] == "answer"
    assert rec["cited_doc_ids"] == ["doc-public-pricing"]
    q = {"role": "employee", "question": "What?"}
    assert run_eval.build_user_prompt(q, "CTX") == \
        "Role: employee\nQuestion: What?\n\nRetrieved documents:\nCTX"
    assert run_eval.main([]) == 0
