# train/ — Phase 2 (not yet run)

QLoRA fine-tuning of `Qwen/Qwen3-8B` with PyTorch + PEFT + TRL
`SFTTrainer`, per the build plan §2–§3.

**Status: scaffold only.** The config
(`configs/qwen3_8b_qlora.yaml`) and entry point (`train_qlora.py`) are
written and locally tested for config parsing and dataset-hash
verification. **No training run has been executed** — training needs a
rented 40 GB-class GPU (plan §4) and Mani's Phase 2 go-ahead, and the
training body of `train_qlora.py` is deliberately unimplemented in
Phase 0 (it raises `NotImplementedError` even with `--execute-on-gpu`).

Budget per the plan: 3 runs (smoke, full, corrective), ~10 GPU-hours,
~$20–22 of the $75 project cap.
