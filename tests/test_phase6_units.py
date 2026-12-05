"""Phase 6: new configs parse, dataset-v2 hashes verify, the scaling
pair differs only where it must, and the report helpers assemble."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _cfg(name):
    import train_qlora
    return train_qlora.load_config(ROOT / "train" / "configs" / name)


def test_32b_config_parses_and_hashes_match():
    import train_qlora
    config = _cfg("qwen3_32b_qlora.yaml")
    assert config["model"]["base"] == "Qwen/Qwen3-32B"
    assert config["model"]["revision"] == \
        "9216db5781bf21249d130ec9da846c4624c16137"
    assert config["model"]["load_in_4bit"] is True
    assert config["lora"]["r"] == 16
    assert config["data"]["train_file"] == "dataset/train_v2.jsonl"
    assert train_qlora.verify_dataset_hashes(config) == []
    # Per-epoch dev eval + checkpointing is the selection mechanism.
    assert config["training"]["eval_strategy"] == "epoch"
    assert config["training"]["save_strategy"] == "epoch"


def test_scaling_pair_is_identical_except_distribution():
    one = _cfg("qwen3_8b_scaling_1gpu.yaml")
    two = _cfg("qwen3_8b_scaling_fsdp.yaml")
    import train_qlora
    for config in (one, two):
        assert config["model"]["load_in_4bit"] is False  # bf16 pair
        assert train_qlora.verify_dataset_hashes(config) == []
    assert one["model"] == two["model"]
    assert one["lora"] == two["lora"]
    assert one["data"] == two["data"]
    t1, t2 = one["training"], two["training"]
    for key in ("num_train_epochs", "per_device_train_batch_size",
                "learning_rate", "lr_scheduler_type", "warmup_ratio",
                "seed", "data_seed", "bf16", "gradient_checkpointing"):
        assert t1[key] == t2[key], key
    # Effective batch is 16 in both: 8x2 (accum) vs 8x1x2 (ranks).
    assert t1["per_device_train_batch_size"] * \
        t1["gradient_accumulation_steps"] == 16
    assert t2["per_device_train_batch_size"] * \
        t2["gradient_accumulation_steps"] * 2 == 16
    assert "fsdp" not in t1
    assert t2["fsdp"] == "full_shard auto_wrap"
    assert t2["fsdp_config"]["fsdp_use_orig_params"] is True


def test_grad_accum_override():
    import argparse
    import train_qlora
    config = _cfg("qwen3_8b_scaling_fsdp.yaml")
    args = argparse.Namespace(epochs=None, learning_rate=None, seed=None,
                              output_dir=None, adapter_dir=None,
                              grad_accum=4)
    out = train_qlora.apply_overrides(config, args)
    assert out["training"]["gradient_accumulation_steps"] == 4
    # The loaded config itself is not mutated.
    assert config["training"]["gradient_accumulation_steps"] == 1


def test_serve_32b_config_renders():
    import serve_vllm
    config = serve_vllm.load_config(
        ROOT / "serve" / "configs" / "tuned_qwen3_32b.yaml")
    assert config["server"]["model"] == "Qwen/Qwen3-32B"
    cmd = serve_vllm.render_command(config)
    assert cmd[:3] == ["vllm", "serve", "Qwen/Qwen3-32B"]
    assert "--enable-lora" in cmd
    assert any(part.startswith("qwen3-32b-tuned=") for part in cmd)


def test_report_phase6_system_row_on_real_8b_scorecard():
    import pytest
    import report_phase6
    card = report_phase6._load("base_scorecard.json")
    row = report_phase6.system_row(card)
    assert row["system"] == "base_qwen3_8b"
    assert row["overall"]["correctness"] == pytest.approx(0.598, abs=0.001)
    assert row["per_class_primary"]["tool_call"]["value"] == 0.0
    assert row["per_class_primary"]["multi_doc"]["n"] == 48
