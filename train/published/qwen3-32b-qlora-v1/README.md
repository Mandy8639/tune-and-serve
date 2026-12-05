# Model card — qwen3-32b-qlora-v1 (Phase 6 adapter)

**What this is.** A QLoRA adapter for `Qwen/Qwen3-32B` (revision
`9216db5781bf21249d130ec9da846c4624c16137`, Apache 2.0), fine-tuned
in this repo's Phase 6 on the Phase 5 SFT dataset v2 (14,191 train
examples, six classes: grounded answering with exact citation
format, abstention, permission-aware refusal, stale-conflict
handling, multi-document synthesis, and — new in v2 — tool-call
verdicts, over a synthetic corpus disjoint from the eval corpus).
Selected on the DEV v2 split only (epoch-2 checkpoint of 2; dev
loss 0.0122; dev behaviour metrics on n=809: action accuracy
0.969, exact match 0.879, citation match 1.000, tool-call verdict
accuracy 0.790 on n=124) — never on the frozen eval. Full record:
`PHASE6_REPORT.md`.

**Weights.** `adapter_model.safetensors` (257 MB, LoRA r=16,
alpha=32, dropout 0.05, all linear modules; base loaded in 4-bit
NF4 during training) is a **GitHub release asset**, not a git blob:

- Release: `phase6-adapter-v1` in this repo's Releases
- sha256: `271ffeb0b68ecb800f156df5ea32c550b131242594ad7e7779b2d75f3164dc8a`
- Fetch + verify: `python3 train/fetch_adapter_32b.py`
  (downloads into `train/adapters/qwen3-32b-qlora-v1/` and
  assembles the full adapter directory with the config/tokenizer
  files kept alongside this card)
- Also in the Modal volume `tune-and-serve-hf-cache` at
  `phase6_out/p6a-full/adapter/`.
- Hugging Face Hub: https://huggingface.co/Mandy8639/qwen3-32b-qlora-v1
  (published 2026-12-05, Phase 8b — same weights, sha256 above).

**Measured effect** (frozen 240-question contract, inherited
unmodified scorer; `results/base_vs_tuned_32b_scorecard.json`):
correctness 0.621 → 0.727, source support 0.671 → 0.735,
tool-call verdict accuracy 0.000 → 0.694, abstention F1
0.720 → 0.900, stale-conflict correctness 0.208 → 0.750,
permission leaks 0 → 0. **Regression, stated plainly:**
multi-doc source support 0.906 → 0.896 (multi-doc correctness
unchanged at 0.813 → 0.813 — the Phase 2 multi-doc correctness
regression does not recur at 32B on dataset v2). Factual remains
the weakest answering class (correctness 0.633 → 0.650).

**License.** Apache 2.0, inherited from the base model. The
training corpus is the author's own synthetic data (see
`data/ATTRIBUTION.md`); no third-party dataset or frontier-model
outputs were used.
