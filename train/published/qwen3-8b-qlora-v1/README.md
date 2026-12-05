# Model card — qwen3-8b-qlora-v1 (Phase 2 adapter)

**What this is.** A QLoRA adapter for `Qwen/Qwen3-8B` (revision
`b968826d9c46dd6066d109eabc6255188de91218`, Apache 2.0), fine-tuned
in this repo's Phase 2 on the Phase 0 SFT dataset (1,593 train
examples: grounded answering with exact citation format, abstention,
and permission-aware refusal over a synthetic permission-aware
corpus). Selected on the DEV split (dev loss 1.57e-05; dev behaviour
metrics 1.000 action accuracy / exact match / citation match,
n=149) — never on the frozen eval. Full record: `PHASE2_REPORT.md`.

**Weights.** `adapter_model.safetensors` (84 MB, LoRA r=16,
alpha=32, dropout 0.05, all linear modules; base loaded in 4-bit
NF4 during training) is a **GitHub release asset**, not a git blob:

- Release: `phase2-adapter-v1` in this repo's Releases
- sha256: `1ef0ba8f540da83381e348fd758f60f22b1e5203f2c12ab357a9830d890ee600`
- Fetch + verify: `python3 train/fetch_adapter.py`
  (downloads into `train/adapters/qwen3-8b-qlora-v1/` and assembles
  the full adapter directory with the config/tokenizer files kept
  alongside this card)
- Also in the Modal volume `tune-and-serve-hf-cache` at
  `phase2_out/full-v1/adapter/`.
- Hugging Face Hub: https://huggingface.co/Mandy8639/qwen3-8b-qlora-v1
  (published 2026-12-05, Phase 8b — same weights, sha256 above).

**Measured effect** (frozen 240-question contract, inherited
unmodified scorer; `results/base_vs_tuned_scorecard.json`):
correctness 0.598 → 0.712, source support 0.617 → 0.742,
stale-conflict correctness 0.250 → 0.875, abstention F1
0.686 → 0.735, permission leaks 0 → 0. **Regressions, stated
plainly:** multi-doc correctness 0.771 → 0.729 and source support
0.865 → 0.854. Tool-call verdict accuracy 0.000 → 0.000 — the SFT
dataset contains no tool-call examples, so the tuned model keeps
abstaining on that class; no verdict behaviour was taught or is
claimed.

**License.** Apache 2.0, inherited from the base model. The
training corpus is the author's own synthetic data (see
`data/ATTRIBUTION.md`); no third-party dataset or frontier-model
outputs were used.
