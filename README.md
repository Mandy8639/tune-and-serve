# Tune & Serve — a measured open-weights fine-tune and vLLM serving loop

**Status: Phases 0–3 complete (contract + dataset, base served and
scored, QLoRA fine-tune trained and scored base-vs-tuned, benchmark
matrix executed). The cost analysis/dashboard (Phase 4) has not
run — see the honesty section and the claim map.**

One coherent industry-shaped loop, built to close two specific gaps
with measured, reproducible, project-level evidence:

```
frozen corpus + 240-question contract (inherited, hashed)
        │
        ▼
SFT dataset from a train split disjoint from the frozen eval   ← Phase 0 ✅
        │
        ▼
FINE-TUNE  Qwen3-8B, QLoRA (PyTorch + PEFT + TRL SFTTrainer)  ← Phase 2 ✅
        │
        ▼
FROZEN EVAL  base vs tuned, same contract, deterministic scorer ← Phase 2 ✅
        │
        ▼
SERVE BOTH  vLLM, base + LoRA adapter side by side             ← Phases 1–2 ✅
        │
        ▼
BENCHMARK  TTFT/TPOT/throughput, base vs LoRA-served tuned       ← Phase 3 ✅
        │
        ▼
COST ANALYSIS + static dashboard from the frozen result JSON   ← Phase 4 ⬜
```

The fine-tuning task is **grounded answering with exact citation
format, abstention, and permission-aware refusal** over a synthetic
permission-aware document corpus — chosen because the failure modes
are already measured on this contract (in the predecessor project, a
small open model answered with 86.4% correctness but only 9.1% source
support: right answers, almost no citations — exactly the
format-and-discipline failure SFT is used to fix). Every dimension is
scored by a deterministic scorer. No LLM judge.

## Phase 0 deliverables (this commit)

- `data/` — the frozen corpus + 240-question contract + deterministic
  scorer, copied byte-for-byte from
  [swapproof](https://github.com/Mandy8639/swapproof) /
  [own-your-intelligence](https://github.com/Mandy8639/own-your-intelligence)
  with attribution (`data/ATTRIBUTION.md`). The scorer **reproduces
  the published scorecard bit-for-bit** from the cached answer files
  (`python3 eval/report.py`; `results/inherited_scorecard.json`).
- `dataset/` — 1,742 SFT examples (train 1,593 / dev 149) built by
  template + gold-label generation from a train split **disjoint from
  the frozen eval**, with a leak scan proving it: 0 forbidden terms,
  0 duplicate questions, 0 shared question 8-grams
  (`dataset/DATASET.md`, `dataset/leak_scan.py`).
- `train/`, `serve/`, `bench/`, `eval/run_eval.py` — configs and
  entry points for the GPU phases, written and locally tested,
  **deliberately unimplemented past the dry-run point** and marked
  NOT YET RUN in every file.
- `tests/` — 19 local tests, all passing, no GPU required:
  `python3 -m venv .venv && .venv/bin/pip install pyyaml pytest &&
  .venv/bin/python -m pytest tests/ -q`

## Claim → proof map

House rule: **no eval case / no executed benchmark, no claim.** This
table is the plan's map with each row's current status.

| Claim | Proved by | Status |
|---|---|---|
| The inherited scorer + contract are intact here | `eval/report.py` bit-for-bit reproduction vs `results/published_swapproof_scorecard.json` | ✅ Phase 0 |
| The SFT dataset is disjoint from the frozen eval | `dataset/leak_scan.py` over train+dev: 0 / 0 / 0 | ✅ Phase 0 |
| "Fine-tuned Qwen3-8B with QLoRA (PyTorch/PEFT/TRL)" | `train/` configs + logs + published adapter | ✅ Phase 2 — full run: 1,593 examples, 3 epochs, dev loss 1.57e-05; adapter in release `phase2-adapter-v1` + `train/published/` (`PHASE2_REPORT.md`) |
| "Tuning improved citation discipline / abstention by X" | Frozen 240 base-vs-tuned scorecard, deterministic scorer | ✅ Phase 2 — correctness 0.598→0.712, source support 0.617→0.742, stale-conflict 0.250→0.875, abstention F1 0.686→0.735, leaks 0→0; **regressions: multi_doc correctness 0.771→0.729, source support 0.865→0.854; tool_call verdicts unchanged 0.000 (no tool-call training data)** (`results/base_vs_tuned_scorecard.json`) |
| "Served base and tuned models with vLLM" | `serve/` configs + eval/benchmark raw logs against the live endpoint | ✅ Both halves — Phase 1: base served + evaluated (`results/phase1_run_manifest.json`). Phase 2: base + adapter served side by side in one vLLM server, tuned model evaluated on the full frozen 240 (`results/phase2_frozen_eval_full-v1.json`) |
| "Measured LoRA-serving trade-offs (base vs adapter-served)" | Benchmark matrix with per-cell raw logs (`bench/raw/phase3_*.json`, recomputed into `results/benchmarks.json`) | ✅ Phase 3 — 20 cells (short ~324 tok / long ~4,556 tok prompts × concurrency 1–32), 1,600 requests, 0 errors: LoRA TPOT overhead ~+5% at concurrency 1 → +12–20% under load, outweighed in end-to-end latency by the tuned model's shorter outputs (26 vs 39 tok/req short); long-context throughput is KV-bound on the L4 from concurrency 4 (`PHASE3_REPORT.md`) |
| "Measured FP8/AWQ quantization, prefix caching" | Benchmark matrix cells for those configurations | ⬜ NOT RUN — descoped from Phase 3 (see `PHASE3_REPORT.md` §5); no claim |
| "Self-hosting costs $Y/1M tokens; break-even at W% utilisation" | Cost model from measured throughput + logged GPU bills | ⬜ Phase 4 |

## Stack (pinned in `requirements.txt`)

- **Model:** `Qwen/Qwen3-8B` (instruct), Apache 2.0, ungated — chosen
  over Llama 3.x deliberately (no Community License surface).
- **Training:** PyTorch + Transformers + PEFT (QLoRA, 4-bit NF4) +
  TRL `SFTTrainer`.
- **Serving:** vLLM **0.34.0** (pinned), OpenAI-compatible API,
  `--enable-lora`, structured outputs via `structured_outputs`.
- **Hardware:** rented GPU only. Neither the author's Macs (Apple
  Silicon — vLLM does not run natively on it) nor the dev VM has a
  CUDA GPU. Everything so far ran on a Modal L4 (serving *and*
  training — measured GPU-seconds justified it over a 40 GB card,
  see `PHASE2_REPORT.md`); cumulative spend after Phase 3 is
  **≈ $1.67–1.73 estimated** against the owner's rule that the
  whole build finish within the $30 free Modal credits.

## Honesty section — what this project is and is not

- **Industry method, portfolio scale.** The workflow (data curation
  with leak scans, QLoRA training, frozen-eval gating, vLLM serving,
  benchmark matrix, cost model) is the real production workflow. The
  scale is one 8B model, one rented GPU, a synthetic corpus.
- **Not production serving experience.** No real users, no SLA, no
  on-call. Nothing here should be read as an employment claim; it is
  project-level, hands-on evidence.
- **Not large-scale training.** Single-GPU QLoRA SFT on ~1.7K examples
  teaches the training workflow, not distributed training or RLHF.
- **The eval is self-authored.** The corpus is synthetic and the
  contract is the author's own — a real measurement, disclosed as such,
  same as the predecessor repos.
- **The endpoint is not live 24/7.** Serving runs on rented GPUs on
  recorded dates. When the dashboard ships (Phase 4) it will say so
  plainly and include the one-command launch script instead of
  pretending to be a live demo.
- **Phase 0's inherited answer files are simulator outputs** (see
  `data/ATTRIBUTION.md`). They prove the scorer is intact; they are
  not results for any real model, and no number from them describes
  Qwen3-8B.

## Layout

```
data/      frozen corpus + contract + hashes (inherited)
dataset/   SFT build script, leak scan, dataset card, train/dev JSONL
train/     QLoRA training (executed, Phase 2) + Modal drivers + published adapter metadata
eval/      inherited scorer, reproduction report, endpoint runner, dev metrics, comparison
serve/     vLLM launch configs (base + tuned) + renderer (Phases 1–3)
bench/     benchmark matrix + load harness (Phase 3)
results/   published source scorecard + Phase 0 reproduction
docs/      GitHub Pages dashboard (Phase 4 — placeholder)
tests/     19 local tests, no GPU required
```

## Cost log

| Phase | Provider | GPU | Minutes | $ |
|---|---|---|---|---|
| 0 | local | — | — | $0 |
| 1 | Modal | L4 | ~4.8 GPU-min (290.6 s successful attempt; one preempted attempt adds an unmeasured partial — estimate covers $0.06–0.12) | ~$0.06 (estimate) |
| 2 | Modal | L4 | ~70.7 GPU-min (4,244.5 s: smoke train + dev-eval, full train 3,133.5 s, dev-eval, frozen eval — per-run ledger in `results/phase2_spend_ledger.json`) | ~$0.87 (estimate) |
| 3 | Modal | L4 | ~59.1 GPU-min (3,547.0 s: measured matrix run 2,617.0 s + ~930 s unmeasured estimate for two killed attempts and a diagnostic probe — ledger in `results/phase3_spend_ledger.json`) | ~$0.73 (estimate) |

(GPU phases append rows as they run. Spend figures are estimates from
GPU-seconds × the provider's published per-second rate — see
`PHASE1_REPORT.md` — not billing exports.)
