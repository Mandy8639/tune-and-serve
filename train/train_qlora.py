#!/usr/bin/env python3
"""QLoRA fine-tuning entry point — tune-and-serve Phase 2.

=====================================================================
STATUS: Phase 2 — the training body is implemented and is executed
on a rented GPU via train/modal_phase2.py (see PHASE2_REPORT.md for
the runs it produced). Locally (no CUDA) it still only dry-runs:
--execute-on-gpu on a CUDA-less machine raises a clear RuntimeError.
=====================================================================

What it does (plan §3 Phase 2):
  1. Load train/configs/qwen3_8b_qlora.yaml; verify the dataset file
     hashes against the config before touching the GPU.
  2. Load Qwen/Qwen3-8B in 4-bit (bitsandbytes NF4), attach the LoRA
     adapter (PEFT), and train with TRL SFTTrainer on
     dataset/train.jsonl (meta stripped), evaluating on dev.jsonl.
     Records are converted to prompt/completion pairs with the
     model's own chat template, so the trainer masks the prompt and
     the loss lands on the assistant turn only.
  3. Save the adapter + training log + an environment manifest (GPU
     model, library versions, effective config, dataset hashes) next
     to the run output, for the repo cost log.

Checkpoint selection is on the DEV split (loss + behaviour metrics),
never on the frozen 240-question eval — the eval runner only ever
sees the one adapter selected on dev.

Usage (on the rented GPU box, or via train/modal_phase2.py /
train/modal_phase6.py):
  python3 train/train_qlora.py --config train/configs/qwen3_8b_qlora.yaml \
      --execute-on-gpu [--max-examples N] [--epochs F] [--learning-rate F]
      [--grad-accum N] [--run-name TAG] [--output-dir DIR] [--adapter-dir DIR]

Phase 6 additions (all config-driven, Phase 2 path unchanged):
  * ``model.load_in_4bit: false`` loads the base in bf16 and pre-wraps
    it with PEFT here (the QLoRA path keeps the 4-bit load +
    SFTTrainer-side wrap). The Phase 6b scaling pair uses bf16
    because FSDP cannot shard bitsandbytes-quantized weights.
  * ``training.fsdp`` / ``training.fsdp_config`` are passed through
    to the trainer (FSDP via Accelerate, launched under torchrun);
    file writes and the manifest are rank-0-only under torchrun.
  * The manifest additionally records the trainer's own throughput
    metrics (train_runtime, samples/steps per second), peak GPU
    memory, and the distributed world size — the Phase 6b scaling
    comparison reads them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyYAML is required to read the training config") from exc
    return yaml.safe_load(path.read_text())


def verify_dataset_hashes(config: dict) -> list[str]:
    """Return a list of hash problems (empty == dataset intact)."""
    problems = []
    for key, file_key, hash_key in (
        ("train", "train_file", "train_sha256"),
        ("dev", "dev_file", "dev_sha256"),
    ):
        rel = config["data"][file_key]
        expected = config["data"][hash_key]
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if actual != expected:
            problems.append(f"{key}: {rel} sha256 {actual} != config {expected}")
    return problems


def load_records(config: dict, split: str, max_examples: int | None = None) -> list[dict]:
    """Load one dataset split as raw records (meta still attached)."""
    rel = config["data"][f"{split}_file"]
    records = [json.loads(line) for line in (ROOT / rel).read_text().splitlines()
               if line.strip()]
    if max_examples is not None:
        records = records[:max_examples]
    return records


def split_prompt_completion(record: dict, render_prompt, eos_token: str) -> dict:
    """Convert one chat record to a TRL prompt/completion pair.

    ``render_prompt`` maps the messages *without* the assistant turn
    to the templated prompt string (production: the tokenizer's
    apply_chat_template with add_generation_prompt=True; tests inject
    a stub). The completion is the assistant text plus the template's
    end-of-turn token, so the model learns to stop where the chat
    template stops. The bookkeeping ``meta`` key is dropped here —
    this is the config's ``strip_meta`` step.
    """
    messages = record["messages"]
    if messages[-1]["role"] != "assistant":
        raise ValueError(f"record {record.get('meta', {}).get('id')}: "
                         "last message is not the assistant turn")
    prompt = render_prompt(messages[:-1])
    completion = messages[-1]["content"] + eos_token
    return {"prompt": prompt, "completion": completion}


def build_pairs(records: list[dict], render_prompt, eos_token: str) -> list[dict]:
    return [split_prompt_completion(r, render_prompt, eos_token) for r in records]


def apply_overrides(config: dict, args) -> dict:
    """Apply CLI overrides to a deep copy of the config (run variants)."""
    import copy
    cfg = copy.deepcopy(config)
    training = cfg["training"]
    if args.epochs is not None:
        training["num_train_epochs"] = args.epochs
    if args.learning_rate is not None:
        training["learning_rate"] = args.learning_rate
    if args.seed is not None:
        training["seed"] = args.seed
        training["data_seed"] = args.seed
    if args.output_dir is not None:
        training["output_dir"] = args.output_dir
    if args.adapter_dir is not None:
        cfg["output"]["adapter_dir"] = args.adapter_dir
    if getattr(args, "grad_accum", None) is not None:
        training["gradient_accumulation_steps"] = args.grad_accum
    return cfg


def run_training(config: dict, args) -> dict:
    """Execute QLoRA SFT. GPU-only: imports torch/TRL lazily so this
    module stays importable (and unit-testable) on CPU machines."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed here, and training requires a "
            "CUDA GPU regardless. Run via train/modal_phase2.py "
            "(rented Modal GPU) — no training has happened in this "
            "invocation."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for --execute-on-gpu; none is visible. "
            "Run via train/modal_phase2.py (rented Modal GPU) — no "
            "training has happened in this invocation."
        )

    import time

    import bitsandbytes  # noqa: F401  (import = version evidence for the manifest)
    import datasets
    import peft
    import transformers
    import trl
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    from trl import SFTConfig, SFTTrainer

    started = time.time()
    model_cfg = config["model"]
    lora_cfg = config["lora"]
    train_cfg = config["training"]
    data_cfg = config["data"]

    # Distributed context (Phase 6b): under torchrun every rank runs
    # this script; only rank 0 writes artifacts at the end.
    import os
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    quantized = bool(model_cfg.get("load_in_4bit"))

    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["base"], revision=model_cfg.get("revision"))
    eos_token = tokenizer.eos_token or "<|im_end|>"

    def render_prompt(messages):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)

    train_records = load_records(config, "train", args.max_examples)
    dev_records = load_records(config, "dev")
    train_pairs = build_pairs(train_records, render_prompt, eos_token)
    dev_pairs = build_pairs(dev_records, render_prompt, eos_token)
    train_ds = datasets.Dataset.from_list(train_pairs)
    dev_ds = datasets.Dataset.from_list(dev_pairs)

    load_kwargs: dict = dict(dtype=torch.bfloat16,
                             attn_implementation="sdpa")
    if quantized:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=model_cfg["load_in_4bit"],
            bnb_4bit_quant_type=model_cfg["bnb_4bit_quant_type"],
            bnb_4bit_use_double_quant=model_cfg["bnb_4bit_use_double_quant"],
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    if world_size == 1:
        # Single process: place the model on the visible GPU now.
        # Under torchrun/FSDP there is deliberately no device_map —
        # Trainer/Accelerate places and shards the model per rank.
        load_kwargs["device_map"] = "auto"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base"], revision=model_cfg.get("revision"),
            **load_kwargs)
    except TypeError:  # older transformers kwarg spelling
        load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(
            model_cfg["base"], revision=model_cfg.get("revision"),
            **load_kwargs)
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=lora_cfg["r"], lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"], bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"])

    if quantized:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=train_cfg["gradient_checkpointing"])
        peft_arg = peft_config  # SFTTrainer wraps, as in Phase 2
    else:
        # bf16 path (Phase 6b): pre-wrap here so trainable-parameter
        # dtypes can be normalized to bf16 — FSDP flat-parameter
        # groups require one dtype per wrapped module, and a stray
        # fp32 LoRA tensor would break sharding.
        model = get_peft_model(model, peft_config)
        for param in model.parameters():
            if param.requires_grad and param.dtype != torch.bfloat16:
                param.data = param.data.to(torch.bfloat16)
        if train_cfg["gradient_checkpointing"]:
            model.enable_input_require_grads()
        peft_arg = None

    # Pass only the SFTConfig fields the installed TRL actually has —
    # TRL renames fields between releases; the manifest records the
    # resolved versions so the run stays interpretable.
    import dataclasses
    sft_kwargs = dict(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"],
        logging_steps=train_cfg["logging_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        eval_steps=train_cfg["eval_steps"],
        save_strategy=train_cfg["save_strategy"],
        seed=train_cfg["seed"],
        data_seed=train_cfg["data_seed"],
        bf16=train_cfg["bf16"],
        gradient_checkpointing=train_cfg["gradient_checkpointing"],
        report_to=train_cfg["report_to"],
        max_length=data_cfg["max_length"],
        packing=False,
        completion_only_loss=True,
    )
    if train_cfg.get("fsdp"):
        # Phase 6b: FSDP via the Accelerate plugin; non-reentrant
        # gradient checkpointing is the FSDP-compatible mode.
        sft_kwargs["fsdp"] = train_cfg["fsdp"]
        sft_kwargs["fsdp_config"] = train_cfg.get("fsdp_config") or {}
        sft_kwargs["gradient_checkpointing_kwargs"] = {
            "use_reentrant": False}
    known = {f.name for f in dataclasses.fields(SFTConfig)}
    sft_config = SFTConfig(**{k: v for k, v in sft_kwargs.items() if k in known})

    trainer = SFTTrainer(
        model=model, args=sft_config,
        train_dataset=train_ds, eval_dataset=dev_ds,
        peft_config=peft_arg, processing_class=tokenizer)
    train_output = trainer.train()
    final_dev = trainer.evaluate()

    # Adapter save runs on every rank (FSDP state-dict gathering is
    # collective); a failure is recorded in the manifest rather than
    # allowed to destroy the run's measurements.
    adapter_dir = Path(config["output"]["adapter_dir"])
    adapter_dir.mkdir(parents=True, exist_ok=True)
    adapter_save_error = None
    try:
        trainer.save_model(str(adapter_dir))
        if rank == 0:
            tokenizer.save_pretrained(str(adapter_dir))
    except Exception as exc:  # noqa: BLE001 — recorded, not hidden
        adapter_save_error = f"{type(exc).__name__}: {exc}"

    manifest = {
        "run_name": args.run_name,
        "model": model_cfg["base"],
        "model_revision": model_cfg.get("revision"),
        "gpu": torch.cuda.get_device_name(0),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "trl": trl.__version__,
            "bitsandbytes": bitsandbytes.__version__,
            "datasets": datasets.__version__,
        },
        "dataset_sha256": {
            "train": config["data"]["train_sha256"],
            "dev": config["data"]["dev_sha256"],
        },
        "n_train_examples": len(train_pairs),
        "n_dev_examples": len(dev_pairs),
        "max_examples_cap": args.max_examples,
        "effective_training_config": {
            k: train_cfg[k] for k in sorted(train_cfg)},
        "lora_config": {k: lora_cfg[k] for k in sorted(lora_cfg)},
        "final_dev_metrics": {k: final_dev[k] for k in sorted(final_dev)
                              if isinstance(final_dev[k], (int, float))},
        "train_output_metrics": {
            k: train_output.metrics[k] for k in sorted(train_output.metrics)
            if isinstance(train_output.metrics[k], (int, float))},
        "world_size": world_size,
        "max_memory_allocated_gb": round(
            torch.cuda.max_memory_allocated() / (1024 ** 3), 2),
        "adapter_save_error": adapter_save_error,
        "wall_clock_s": round(time.time() - started, 1),
    }
    if rank == 0:
        out_dir = Path(train_cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "train_log.json").write_text(json.dumps(
            {"log_history": trainer.state.log_history}, indent=1) + "\n")
        (out_dir / "train_manifest.json").write_text(
            json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"trained {len(train_pairs)} examples; final dev loss "
          f"{final_dev.get('eval_loss')}; adapter -> {adapter_dir}; "
          f"wall clock {manifest['wall_clock_s']}s")
    return manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "configs" / "qwen3_8b_qlora.yaml"))
    parser.add_argument("--execute-on-gpu", action="store_true",
                        help="Actually run training (needs CUDA).")
    parser.add_argument("--run-name", default="unnamed")
    parser.add_argument("--max-examples", type=int, default=None,
                        help="Cap the train split (smoke runs).")
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--adapter-dir", default=None)
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    problems = verify_dataset_hashes(config)
    if problems:
        for p in problems:
            print("DATASET HASH MISMATCH:", p)
        return 1
    print("config OK; dataset hashes match the Phase 0 freeze.")

    if not args.execute_on_gpu:
        print("DRY RUN: training not executed (no --execute-on-gpu). "
              "Use train/modal_phase2.py to run it on a rented GPU.")
        return 0

    effective = apply_overrides(config, args)
    run_training(effective, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
