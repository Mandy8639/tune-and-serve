# Tune & Serve — a measured open-weights fine-tune and vLLM serving loop

**Status: COMPLETE — Phases 0–8 all done, including Phase 8b,
Hugging Face Hub publishing (2026-12-05) — see `PHASE8_REPORT.md`
§5. The adapters and dataset v2 are live under the owner's HF
account: `Mandy8639/qwen3-8b-qlora-v1`,
`Mandy8639/qwen3-32b-qlora-v1`, `Mandy8639/tune-and-serve-sft-v2`.** Contract + dataset, base
served and scored, QLoRA fine-tune trained and scored base-vs-tuned,
benchmark matrix executed, and the cost analysis + static dashboard
(Phase 4) shipped in `docs/`; the scale-up (dataset v2, 32B tune,
FSDP measurement, serving matrix v2) followed in Phases 5–7 and
the dashboard was extended to render it in Phase 8a. Every claim
below points at the artifact that proves it; configurations that
never ran are marked NOT RUN and claimed nowhere.

**Dashboard (static snapshot, verified live 2026-12-05):**
https://mandy8639.github.io/tune-and-serve/ — renders the frozen
scorecards (four systems), both benchmark matrices, the
quantization / prefix-caching / simulated-traffic results and the
full cost analysis from data bundled at build time. It is **not**
a live endpoint demo; the vLLM server existed only inside the
recorded runs.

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
COST ANALYSIS + static dashboard from the frozen result JSON   ← Phase 4 ✅
        │
        ▼
SCALE-UP  dataset v2 (15K, six classes) → Qwen3-32B QLoRA     ← Phases 5–6 ✅
          + a measured 1-vs-2-GPU FSDP scaling comparison
        │
        ▼
SERVE v2  FP8/AWQ (quality-checked), prefix caching, 32B      ← Phase 7 ✅
          serving, SIMULATED traffic soak
        │
        ▼
PUBLISH   dashboard v2 + final write-up                       ← Phase 8a ✅
          HF Hub publishing (adapters + dataset + cards)      ← Phase 8b ✅
```

The fine-tuning task is **grounded answering with exact citation
format, abstention, and permission-aware refusal** over a synthetic
permission-aware document corpus — chosen because the failure modes
are already measured on this contract (in the predecessor project, a
small open model answered with 86.4% correctness but only 9.1% source
support: right answers, almost no citations — exactly the
format-and-discipline failure SFT is used to fix). Every dimension is
scored by a deterministic scorer. No LLM judge.

## Scale-up summary (Phases 5–7)

The first build (Phases 0–4) closed the serving/fine-tuning gaps at
8B scale for ≈ $1.67. The scale-up attacked its four named limits —
small data, no tool-call behaviour, unmeasured quantization/prefix
caching, single-GPU only — with the same discipline: frozen eval
untouched, selection on dev only, regressions named.

- **Phase 5 — dataset v2** (`PHASE5_REPORT.md`): 15,000 examples
  (train 14,191 / dev 809) over a *new* synthetic corpus, adding the
  **tool_call** class (2,000 verdict-balanced examples). Leak scan v2
  passed with 0 hits on all five checks — after the first scan run
  **failed** (4 forbidden-term hits, 1,095 content 8-gram overlaps)
  and the generators, never the scan, were rewritten.
- **Phase 6 — scaled training** (`PHASE6_REPORT.md`): Qwen3-32B
  QLoRA on v2 (one H100, chosen from measured smoke rates),
  epoch-2 checkpoint selected on dev v2 only. Frozen 240, graded
  once: correctness **0.621→0.727**, abstention F1 0.720→0.900,
  **tool_call verdicts 0.000→0.694**, stale-conflict 0.208→0.750,
  leaks 0→0; the Phase 2 multi_doc correctness regression does not
  recur (0.813→0.813), one regression remains and is named
  (multi_doc source support 0.906→0.896). The 6b side experiment
  measured 1-vs-2-GPU FSDP on an identical shortened schedule:
  **negative scaling** (43.3% of ideal efficiency) with a real
  memory win (17.0→12.3 GB/device), reported as measured.
- **Phase 7 — serving matrix v2** (`PHASE7_REPORT.md`): 19 cells,
  0 errors. **FP8** of the merged tuned 8B: correctness delta
  **0.000** at 2.3× c32 throughput; **AWQ** is the fastest mode
  (658 tok/s c32) at a measured −0.023 correctness, and the
  merged-bf16 control isolated a real merge cost (−0.008) that a
  naive comparison would have blamed on quantization. **Prefix
  caching**: TTFT p50 41× faster at c8, 112× at c32 on a
  shared-~4.6K-token-context workload. **32B serving** on one
  A100-80GB, tuned faster end-to-end than base at every
  concurrency. A 30-minute **SIMULATED** traffic soak (synthetic
  Poisson arrivals, no real users): 1,772 requests, 0 errors,
  99.6% inside a 10 s budget.
- **Phase 8a — dashboard v2 + this write-up** (`PHASE8_REPORT.md`):
  the Pages dashboard now renders all of the above from the same
  frozen snapshot mechanism. **Final project cost: ≈ $14.4–15.1
  estimated (≈ $15.2 at the Phase 1 worst case) of the $30 cap.**
  Phase 8b (HF Hub) followed — next bullet.
- **Phase 8b — Hugging Face Hub publishing** (`PHASE8_REPORT.md`
  §5): both adapters and dataset v2 published under the owner's
  account and verified byte-identical against the committed
  hashes — https://huggingface.co/Mandy8639/qwen3-8b-qlora-v1,
  https://huggingface.co/Mandy8639/qwen3-32b-qlora-v1,
  https://huggingface.co/datasets/Mandy8639/tune-and-serve-sft-v2.
  The project is complete.

## Phase 0 deliverables (the foundation the GPU phases built on)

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
  entry points for the GPU phases. In Phase 0 these were written and
  locally tested but deliberately unimplemented past the dry-run
  point; Phases 1–3 executed them as designed (see the phase
  reports).
- `tests/` — 19 local tests at Phase 0, all passing, no GPU required
  (the suite has grown with each phase; current count in
  `PHASE8_REPORT.md`):
  `python3 -m venv .venv && .venv/bin/pip install pyyaml pytest &&
  .venv/bin/python -m pytest tests/ -q`

## Claim → proof map

House rule: **no eval case / no executed benchmark, no claim.** This
table is the plan's map with each row's current status.

| Claim | Proved by | Status |
|---|---|---|
| The inherited scorer + contract are intact here | `eval/report.py` bit-for-bit reproduction vs `results/published_swapproof_scorecard.json` | ✅ Phase 0 |
| The SFT dataset is disjoint from the frozen eval | `dataset/leak_scan.py` over train+dev: 0 / 0 / 0 | ✅ Phase 0 |
| SFT dataset v2 (15,000 examples, all six classes incl. tool_call) exists and is disjoint from the frozen eval | `dataset/build_corpus_v2.py` + `dataset/build_dataset_v2.py`; `dataset/leak_scan_v2.py` over train+dev v2: 0 hits on all five checks (forbidden terms, exact duplicates, question 8-grams, content 8-grams, substring) | ✅ Phase 5 — dataset built (`PHASE5_REPORT.md`); **models trained on v2 in Phase 6** (rows below) |
| "Fine-tuned Qwen3-32B with QLoRA on dataset v2" | `train/configs/qwen3_32b_qlora.yaml` + run manifest + published adapter | ✅ Phase 6 — full run: 14,191 examples, 2 epochs on one H100, epoch-2 checkpoint selected on dev v2 only (dev loss 0.0122; dev tool-call verdict accuracy 0.790, n=124); adapter in release `phase6-adapter-v1` + `train/published/qwen3-32b-qlora-v1/` (`PHASE6_REPORT.md`) |
| "32B tuning improved the frozen-contract metrics, incl. tool-call verdicts" | Frozen 240 base-vs-tuned 32B scorecard, deterministic scorer, graded once | ✅ Phase 6 — correctness 0.621→0.727, source support 0.671→0.735, **tool_call verdicts 0.000→0.694**, abstention F1 0.720→0.900, stale-conflict 0.208→0.750, leaks 0→0; **regression: multi_doc source support 0.906→0.896 (multi_doc correctness unchanged 0.813→0.813 — the Phase 2 regression does not recur)** (`results/base_vs_tuned_32b_scorecard.json`; four-model table in `results/scaling_comparison.json`) |
| "Measured distributed (FSDP) scaling, 1 vs 2 GPUs" | Identical shortened schedule (1,600 v2 examples, 100 steps) on 1 vs 2×A100-40GB, run manifests | ✅ Phase 6 — **negative scaling at this workload**: 8.98 vs 7.78 samples/s (2-GPU efficiency 43.3% of ideal), per-device memory 17.0→12.3 GB, dev losses match (1.176/1.183). Reported as measured; the 6b adapters are labelled scaling experiments, not shipped (`PHASE6_REPORT.md`) |
| "Fine-tuned Qwen3-8B with QLoRA (PyTorch/PEFT/TRL)" | `train/` configs + logs + published adapter | ✅ Phase 2 — full run: 1,593 examples, 3 epochs, dev loss 1.57e-05; adapter in release `phase2-adapter-v1` + `train/published/` (`PHASE2_REPORT.md`) |
| "Tuning improved citation discipline / abstention by X" | Frozen 240 base-vs-tuned scorecard, deterministic scorer | ✅ Phase 2 — correctness 0.598→0.712, source support 0.617→0.742, stale-conflict 0.250→0.875, abstention F1 0.686→0.735, leaks 0→0; **regressions: multi_doc correctness 0.771→0.729, source support 0.865→0.854; tool_call verdicts unchanged 0.000 (no tool-call training data)** (`results/base_vs_tuned_scorecard.json`) |
| "Served base and tuned models with vLLM" | `serve/` configs + eval/benchmark raw logs against the live endpoint | ✅ Both halves — Phase 1: base served + evaluated (`results/phase1_run_manifest.json`). Phase 2: base + adapter served side by side in one vLLM server, tuned model evaluated on the full frozen 240 (`results/phase2_frozen_eval_full-v1.json`) |
| "Measured LoRA-serving trade-offs (base vs adapter-served)" | Benchmark matrix with per-cell raw logs (`bench/raw/phase3_*.json`, recomputed into `results/benchmarks.json`) | ✅ Phase 3 — 20 cells (short ~324 tok / long ~4,556 tok prompts × concurrency 1–32), 1,600 requests, 0 errors: LoRA TPOT overhead ~+5% at concurrency 1 → +12–20% under load, outweighed in end-to-end latency by the tuned model's shorter outputs (26 vs 39 tok/req short); long-context throughput is KV-bound on the L4 from concurrency 4 (`PHASE3_REPORT.md`) |
| "Measured FP8/AWQ quantization, prefix caching" | Benchmark matrix cells for those configurations + frozen-eval quality checks (`results/phase7_benchmarks.json`, `results/quantization_comparison.json`) | ✅ Phase 7 — 19 cells, 0 errors. **FP8** (merged tuned 8B, L4): c32 throughput 210.9→483.4 tok/s vs the merged-bf16 control, frozen-240 correctness **0.705→0.705 (delta 0.000)**, support −0.008, leaks 0. **AWQ** (llm-compressor W4A16 of the merged checkpoint, SFT-train calibration): fastest cells (658.0 tok/s c32) at a measured quality cost — correctness 0.705→0.682, regressions in stale_conflict. **Prefix caching** (shared ~4.6K-token context, base 8B): TTFT p50 10,175→248 ms at c8 (41×) and 58,736→526 ms at c32 (112×), throughput 5.3×/11.4×; effective setting verified from engine logs. Also in Phase 7: 32B base+tuned serving cells (A100-80GB) and a 30-min SIMULATED traffic soak (1,772 requests, 0 errors, 99.6% ≤10 s) — see `PHASE7_REPORT.md` |
| "Self-hosting costs $Y/1M tokens; break-even at W% utilisation" | Cost model derived from the measured Phase 3 cells + phase ledgers (`bench/cost_analysis.py` → `results/cost_analysis.json`) | ✅ Phase 4 — total reproduce cost **≈ $1.67 estimated** (8,082 GPU-s; ≈ $1.76 at the Phase 1 worst case). Self-host blended cost at peak cells: short $0.081 (tuned) / $0.101 (base) per 1M tokens, long $0.106 / $0.113. Vs OpenRouter's list price for hosted Qwen3-8B (external price reference, retrieved 2026-12-05 — not a measurement): break-even utilisation **57% (tuned) / 66% (base)** on the short mix, **89% / 94%** on the long mix — the KV-bound L4 barely wins on long-context traffic |
| "Final project cost ≈ $14.4–15.1 of the $30 cap, all phases" | Sum of the per-phase spend ledgers (`results/phase{2,3,6,7}_spend_ledger.json` + Phase 1/4 accounting in `bench/cost_analysis.py`) | ✅ Phase 8a — 25,468.5 GPU-s total; **$14.22** in measured-stage estimates, **≈ $14.4–15.1** including failed/superseded attempts, ≈ $15.2 at the Phase 1 worst case (cost log below; `PHASE8_REPORT.md`) |
| "Adapters + dataset v2 + model cards published on Hugging Face Hub" | Hub repos, verified via the public API against the committed `SHA256SUMS` / dataset card hashes (`PHASE8_REPORT.md` §5) | ✅ Phase 8b — published 2026-12-05 under the owner's account: [qwen3-8b-qlora-v1](https://huggingface.co/Mandy8639/qwen3-8b-qlora-v1), [qwen3-32b-qlora-v1](https://huggingface.co/Mandy8639/qwen3-32b-qlora-v1), [tune-and-serve-sft-v2](https://huggingface.co/datasets/Mandy8639/tune-and-serve-sft-v2). LFS sha256 of both adapters and of `train_v2.jsonl` match the committed hashes exactly; `dev_v2.jsonl` verified by download hash. The adapters also remain in GitHub releases `phase2-adapter-v1` / `phase6-adapter-v1` |

## Stack (pinned in `requirements.txt`)

- **Model:** `Qwen/Qwen3-8B` (instruct), Apache 2.0, ungated — chosen
  over Llama 3.x deliberately (no Community License surface).
  Phase 6 adds `Qwen/Qwen3-32B` (same family/license) for the
  scaled run.
- **Training:** PyTorch + Transformers + PEFT (QLoRA, 4-bit NF4) +
  TRL `SFTTrainer`.
- **Serving:** vLLM **0.34.0** (pinned), OpenAI-compatible API,
  `--enable-lora`, structured outputs via `structured_outputs`.
- **Hardware:** rented GPU only. Neither the author's Macs (Apple
  Silicon — vLLM does not run natively on it) nor the dev VM has a
  CUDA GPU. Phases 1–3 ran on a Modal L4 (serving *and* training —
  measured GPU-seconds justified it over a 40 GB card,
  see `PHASE2_REPORT.md`); Phase 6 ran on Modal A100-40GB /
  A100-80GB / H100, with the H100 chosen from measured smoke rates
  ($0.000454 vs $0.000524 per example-pass); Phase 7 ran on L4 /
  A100-80GB. The whole build's final spend is **≈ $14.4–15.1
  estimated** (cost log below), inside the owner's rule that the
  build finish within the $30 free Modal credits.

## Honesty section — what this project is and is not

- **Industry method, portfolio scale.** The workflow (data curation
  with leak scans, QLoRA training, frozen-eval gating, vLLM serving,
  benchmark matrices, quantization, cost model) is the real
  production workflow. The scale is two model sizes (8B, 32B),
  rented single GPUs, synthetic corpora.
- **Not production serving experience.** No real users, no SLA, no
  on-call. The Phase 7 traffic test is **simulated** (synthetic
  Poisson arrivals against a local server) and is labelled as such
  everywhere, including in its raw data file. Nothing here should
  be read as an employment claim; it is project-level, hands-on
  evidence.
- **Not large-scale training.** Single-GPU QLoRA SFT (8B on ~1.7K
  examples in Phase 2; 32B on 14.2K in Phase 6) teaches the
  training workflow. The one distributed measurement (Phase 6b,
  2-GPU FSDP) came out *negative* at this workload and is reported
  as such; nothing here is RLHF or multi-node training.
- **The eval is self-authored.** The corpus is synthetic and the
  contract is the author's own — a real measurement, disclosed as such,
  same as the predecessor repos.
- **The endpoint is not live 24/7.** Serving runs on rented GPUs on
  recorded dates. The dashboard in `docs/` says so plainly at the
  top and prints the exact serve command instead of pretending to
  be a live demo.
- **On Hugging Face Hub.** The adapters and dataset v2 are
  published on the Hub under the owner's account (Phase 8b,
  2026-12-05) as well as in GitHub releases + committed metadata:
  https://huggingface.co/Mandy8639/qwen3-8b-qlora-v1,
  https://huggingface.co/Mandy8639/qwen3-32b-qlora-v1,
  https://huggingface.co/datasets/Mandy8639/tune-and-serve-sft-v2.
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
results/   published source scorecard + per-phase result JSON (scorecards, benchmarks, ledgers, cost analysis)
dashboard/ Vite source for the dashboard (data snapshot generated from results/ by bench/build_dashboard_data.py)
docs/      built GitHub Pages dashboard (Phases 4 + 8a) — static, data bundled at build time, no runtime requests
tests/     local tests, no GPU required (count in PHASE8_REPORT.md)
```

## Cost log

| Phase | Provider | GPU | Minutes | $ |
|---|---|---|---|---|
| 0 | local | — | — | $0 |
| 1 | Modal | L4 | ~4.8 GPU-min (290.6 s successful attempt; one preempted attempt adds an unmeasured partial — estimate covers $0.06–0.12) | ~$0.06 (estimate) |
| 2 | Modal | L4 | ~70.7 GPU-min (4,244.5 s: smoke train + dev-eval, full train 3,133.5 s, dev-eval, frozen eval — per-run ledger in `results/phase2_spend_ledger.json`) | ~$0.87 (estimate) |
| 3 | Modal | L4 | ~59.1 GPU-min (3,547.0 s: measured matrix run 2,617.0 s + ~930 s unmeasured estimate for two killed attempts and a diagnostic probe — ledger in `results/phase3_spend_ledger.json`) | ~$0.73 (estimate) |
| 4 | local | — | — | $0 |
| 5 | local | — | — | $0 (dataset v2 build + leak scan, fully programmatic) |
| 6 | Modal | A100-40GB / A100-80GB / H100 | ~171.7 GPU-min (10,300.1 s: 6b scaling pair, two 32B smokes, full 32B train 6,870.2 s, three dev-evals, frozen eval — per-run ledger in `results/phase6_spend_ledger.json`) | ~$10.79 (estimate) |
| 7 | Modal | L4 / A100-80GB | ~118.1 GPU-min measured (7,086.3 s: merge, FP8+control, AWQ quantize+serve, prefix pair, 32B cells, traffic soak — ledger in `results/phase7_spend_ledger.json`) + ~8.7–68.7 min failed/superseded attempts (accounted in `PHASE7_REPORT.md` §7) | ~$1.77 measured; ~$1.92–2.62 with attempts (estimate) |
| 8a | local | — | — | $0 (dashboard v2 + write-up) |
| 8b | local | — | — | $0 (HF Hub publishing via API; no GPU) |
| **Total** | | | **~433.2–493.2 GPU-min** | **~$14.4–15.1 (estimate; ≈ $15.2 at the Phase 1 worst case)** |

(GPU phases append rows as they run. Spend figures are estimates from
GPU-seconds × the provider's published per-second rate — see
`PHASE1_REPORT.md` — not billing exports.)
