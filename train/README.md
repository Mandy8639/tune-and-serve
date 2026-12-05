# train/ — Phase 2 (executed Dec 5, 2026)

QLoRA fine-tuning of `Qwen/Qwen3-8B` with PyTorch + PEFT + TRL
`SFTTrainer`, per the build plan §2–§3. Full record:
`PHASE2_REPORT.md`.

**Status: executed.** Two training runs (smoke + full) ran on a
rented Modal L4 via `modal_phase2.py`; the full run's adapter was
selected on the dev split and scored on the frozen eval
(correctness 0.598 → 0.712, with named regressions — see the
report). The plan's third (corrective) run was deliberately not
executed: dev metrics saturated, leaving nothing dev-measurable
to correct.

Files:

- `configs/qwen3_8b_qlora.yaml` — the run config (base revision
  pinned to the Phase 1 snapshot).
- `train_qlora.py` — the training entry point (hash-verified
  dataset, prompt-masked SFT, adapter + manifest out). Locally it
  dry-runs; `--execute-on-gpu` requires CUDA.
- `modal_phase2.py` — the Modal driver (train / dev-eval /
  frozen-eval functions + `modal run` entrypoint).
- `modal_call.py` / `pull_results.py` — spawn a function on the
  deployed app and pull its artifacts from the volume afterwards;
  this pair exists because the `modal run` client's connection
  through this VM's proxy dies at ~366 s (report §6).
- `published/qwen3-8b-qlora-v1/` — the selected adapter's committed
  metadata + model card; weights are the GitHub release asset
  `phase2-adapter-v1`, fetched by `fetch_adapter.py`.
- `runs/`, `adapters/` — local run outputs (gitignored; adapters
  ship via releases, per the Phase 0 layout decision).

Actual spend: $0.87 estimated for the whole phase (L4 throughout)
— the plan's ~$20–22 A100 estimate was not needed; measured
GPU-seconds are in `results/phase2_spend_ledger.json`.
