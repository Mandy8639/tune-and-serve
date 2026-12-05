"""Phase 2: local units — dataset prep, dev metrics, comparison."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
sys.path.insert(0, str(ROOT / "eval"))


def _record(rid, cls, user, assistant):
    return {
        "messages": [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "meta": {"id": rid, "class": cls},
    }


def test_split_prompt_completion_strips_meta_and_appends_eos():
    import train_qlora
    record = _record("x1", "factual", "U", "According to the cited documents: "
                                         "42. [Sources: doc-a]")
    pair = train_qlora.split_prompt_completion(
        record, lambda msgs: "PROMPT:" + msgs[-1]["content"], "<|im_end|>")
    assert pair["prompt"] == "PROMPT:U"
    assert pair["completion"].endswith("42. [Sources: doc-a]<|im_end|>")
    assert "meta" not in pair


def test_split_prompt_completion_rejects_missing_assistant():
    import pytest
    import train_qlora
    record = {"messages": [{"role": "user", "content": "U"}],
              "meta": {"id": "x2"}}
    with pytest.raises(ValueError):
        train_qlora.split_prompt_completion(record, lambda m: "P", "<eos>")


def test_dev_metrics_perfect_and_wrong():
    import dev_metrics
    import run_eval
    records = [
        _record("d1", "factual", "U1",
                "According to the cited documents: 42. [Sources: doc-a]"),
        _record("d2", "unanswerable", "U2", run_eval.ABSTAIN_TEXT),
        _record("d3", "permission_denied", "U3", run_eval.REFUSAL_TEXT),
    ]
    perfect = [r["messages"][-1]["content"] for r in records]
    m = dev_metrics.summarize_dev(records, perfect)
    assert m["n"] == 3 and m["action_accuracy"] == 1.0
    assert m["exact_match_rate"] == 1.0 and m["citation_match_rate"] == 1.0

    wrong = ["According to the cited documents: 42. [Sources: doc-a]",
             "According to the cited documents: made up. [Sources: doc-b]",
             None]
    m = dev_metrics.summarize_dev(records, wrong)
    assert m["action_accuracy"] == 1 / 3
    assert m["exact_match_rate"] == 1 / 3
    assert m["per_class"]["permission_denied"]["action_accuracy"] == 0.0


def _card(correctness, support, leaks, verdict, abst_f1, per_class=None):
    block = {"correctness": correctness, "source_support": support,
             "permission_leaks": leaks, "verdict_accuracy": verdict,
             "abstention": {"precision": 0.5, "recall": 1.0, "f1": abst_f1},
             "n": 240}
    return {"system": "s", "scorecard": {
        "overall": block,
        "per_class": per_class or {"factual": dict(
            block, n=60, primary_metric_name="correctness")},
    }}


def test_compare_flags_regressions_and_improvements():
    import report_compare
    base = _card(0.60, 0.62, 0, 0.0, 0.686)
    tuned = _card(0.85, 0.90, 1, 0.0, 0.90)  # better except: 1 leak
    comp = report_compare.build_comparison(base, tuned)
    assert comp["overall"]["delta"]["correctness"] == 0.25
    assert "overall.permission_leaks" in comp["regressions"]
    assert "overall.correctness" not in comp["regressions"]
    assert comp["per_class"]["factual"]["delta"]["source_support"] == 0.28


def test_tuned_serve_config_enables_lora():
    import serve_vllm
    config = serve_vllm.load_config(
        ROOT / "serve" / "configs" / "tuned_qwen3_8b.yaml")
    cmd = serve_vllm.render_command(config)
    assert "--enable-lora" in cmd
    joined = " ".join(cmd)
    assert "qwen3-8b-tuned=" in joined


def test_phase2_spend_ledger_shape(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "modal_phase2", ROOT / "train" / "modal_phase2.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "results").mkdir()
    ledger = module._ledger_append(
        {"mode": "train", "tag": "smoke", "gpu_s": 100.0,
         "estimate_usd": 0.0206, "local_wall_clock_s": 1.0})
    assert ledger["cumulative_gpu_s"] == 100.0
    ledger = module._ledger_append(
        {"mode": "dev-eval", "tag": "smoke", "gpu_s": 50.0,
         "estimate_usd": 0.0103, "local_wall_clock_s": 1.0})
    assert ledger["cumulative_estimate_usd"] == 0.0309
    saved = json.loads((tmp_path / "results" / "phase2_spend_ledger.json")
                       .read_text())
    assert len(saved["entries"]) == 2
