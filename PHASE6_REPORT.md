# Phase 6 report — scaled training: 32B QLoRA (6a) + FSDP scaling measurement (6b)

Phase 6 of the scale-up plan (`~/workspace/your_files/tune-and-serve-scale-up-plan.md`),
executed 2026-12-05 on Modal (workspace `mandy8639`). Two sub-runs:
**6b first** (the cheaper distributed-scaling measurement), then
**6a** (the headline Qwen3-32B QLoRA run on dataset v2). All runs
used the deployed-app + spawn + volume-polling pattern (the
`modal run` client connection dies at ~366 s through this VM's
proxy — Phases 2/3 lesson); every function wrote its artifacts to
the `tune-and-serve-hf-cache` volume and returned only a status
string. Spend ledger: `results/phase6_spend_ledger.json`.

**Phase 6 spend: 10,300.1 GPU-s ≈ $10.79 estimated.**
**Project cumulative (Phases 0–6): ≈ $12.46 estimated** — inside
the $30 Modal-credit cap with room to spare; the pre-launch budget
gate (below) projected ≈ $17.9 worst case before the full run was
allowed to start.

## 6b — distributed run: 1 GPU vs 2-GPU FSDP (A100-40GB)

The Phase 2 8B recipe re-run on dataset v2 as a **shortened,
identical schedule on both arms**: 1,600 train_v2 examples, 1
epoch, 100 steps, effective batch 16. This measures distributed
scaling; it is not a quality run, and neither adapter is shipped —
both are labelled scaling-experiment artifacts
(`train/adapters/p6b-1gpu`, `train/adapters/p6b-fsdp2`).

| | 1 × A100-40GB | 2 × A100-40GB, FSDP |
|---|---|---|
| train_runtime | 178.2 s | 205.8 s |
| samples/s | 8.981 | 7.776 |
| steps/s | 0.561 | 0.486 |
| peak memory / device | 17.03 GB | 12.31 GB |
| final dev loss | 1.1759 | 1.1825 |
| container / cost | 240.0 s / $0.146 | 300.0 s (600 GPU-s) / $0.365 |

**Result: negative scaling at this workload.** The 2-GPU FSDP run
is *slower* than the 1-GPU run — throughput ratio 0.866×, i.e.
**43.3% of the ideal 2× efficiency**. Per-device memory fell 28%
(17.0 → 12.3 GB), so the sharding itself works; at 100 short steps
on an 8B model with tiny per-step compute, FSDP's all-gather /
reduce-scatter traffic and torchrun startup dominate. Dev losses
match (1.176 vs 1.183 — same training, different hardware noise).
Reported as measured: at this scale, a second GPU is a cost, not
a speedup. The honest fix at larger scale would be bigger
per-device batches / longer schedules, not more ranks — not
pursued here; the measurement was the deliverable.

**Deviation (documented in the configs):** the FSDP arm trains
the bf16 base, not the 4-bit QLoRA base — FSDP cannot shard
bitsandbytes-quantized weights. The 1-GPU arm uses the same bf16
config so the comparison stays apples-to-apples; both arms are
LoRA r16, lr 1e-4, same data, same seed, same effective batch.

## 6a — Qwen3-32B QLoRA on dataset v2

### Smoke first, budget gate before the full run

Two 480-example, 1-epoch smokes (30 steps) validated the 32B
pipeline end to end and produced the measured rate the full run
was projected from:

| | A100-80GB | H100 |
|---|---|---|
| train_runtime (480 passes) | 336.7 s | 183.0 s |
| $ / example-pass | $0.000524 | **$0.000454** |
| container total | 650 s / $0.486 | 340 s / $0.405 |
| dev loss after 30 steps | 0.889 | 0.922 |

**H100 is ~13% cheaper per example-pass and 1.84× faster** — the
full run went on H100, justified from these measured rates (not
list prices). Projection at the gate: 2 epochs train-only $12.90
+ checkpoint dev-evals ≈ $0.9 + frozen eval ≈ $0.55 + spend to
date ≈ $3.35 → **≈ $17.7 cumulative, under the ~$28 stop**; the
run was launched. (Actual full-train cost came in lower, $8.19 —
the smoke's short schedule amortized warmup worse than the full
run's steady state: 4.24 vs 2.62 samples/s.) A 200-record dev-eval
of the smoke adapter additionally validated the 32B vLLM serving +
dev-metrics path before the full run depended on it (action
accuracy 0.990 on the factual-only first 200 — the limit takes a
class-ordered prefix, so the full-dev runs below are the real
selection numbers).

### Full run and checkpoint selection (dev v2 ONLY)

Config `train/configs/qwen3_32b_qlora.yaml`: Qwen/Qwen3-32B @
`9216db57…`, 4-bit NF4 QLoRA r16/alpha 32, lr 1e-4 cosine,
effective batch 16, max_length 1024, 2 epochs over 14,191 train
examples (1,774 steps), per-epoch checkpoints. Epochs = 2 chosen
at the gate: the smoke's dev loss was already < 1.0 after 30
steps and the Phase 2 v1 run saturated dev well before its third
epoch; per-epoch checkpoints make the 1-vs-2-epoch choice a
dev-measured one instead of a guess. Container 6,870.2 s on one
H100 ($8.19); peak memory 29.79 GB.

Dev v2 generation metrics (full 809, `eval/dev_metrics.py`
protocol), the only selection signal used:

| | epoch 1 (ckpt-887) | epoch 2 (ckpt-1774) |
|---|---|---|
| dev loss (in-training) | 0.01261 | **0.01224** |
| action accuracy | 0.9691 | 0.9691 |
| exact match | 0.8789 | 0.8789 |
| citation match | 1.0000 | 1.0000 |
| tool_call verdict acc. (n=124) | 0.7742 | **0.7903** |

**Selected: epoch 2** — identical on the headline metrics, better
on the two discriminators (dev loss, tool-call verdicts). Per
class, both checkpoints score action accuracy 1.000 on five of six
classes; tool_call is the hard class (action 0.798, exact 0.218 —
the verdict *token* is right 79% of the time; the free-text
reason rarely matches verbatim).

### Frozen 240-question eval — graded ONCE

Base and tuned 32B served side by side in one vLLM server
(Phase 2 pattern), 240/240 records, 0 errors, scored with the
unmodified inherited scorer. `results/base_vs_tuned_32b_scorecard.json`:

| metric | base 32B | tuned 32B | Δ |
|---|---|---|---|
| correctness | 0.6212 | **0.7273** | +0.106 |
| source support | 0.6705 | **0.7348** | +0.064 |
| **tool_call verdict accuracy** | 0.0000 | **0.6944** | **+0.694** |
| abstention F1 | 0.7200 | **0.9000** | +0.180 |
| abstention precision | 0.5625 | 0.8182 | +0.256 |
| permission leaks | 0 | 0 | — |
| stale_conflict correctness | 0.2083 | **0.7500** | +0.542 |
| multi_doc correctness | 0.8125 | 0.8125 | 0.000 |
| multi_doc source support | 0.9063 | 0.8958 | **−0.010** |
| factual correctness | 0.6333 | 0.6500 | +0.017 |

The two questions the brief named, answered directly:

- **Tool-call verdicts moved off 0.000** — to 0.6944. Both 8B
  models and the 32B base score exactly 0.000 (they abstain or
  free-form; the scorer's verdict parser never matches). The v2
  dataset's 2,000 tool_call examples taught the format; this is
  the single largest delta in the phase.
- **The Phase 2 multi_doc regression is gone.** At 8B, tuning
  cost multi_doc correctness 0.771 → 0.729; at 32B on v2 it holds
  at 0.8125 → 0.8125. The one remaining regression is named:
  **multi_doc source support 0.9063 → 0.8958 (−0.010, roughly one
  answer's worth of support)** — small, real, and reported.
- Factual remains the weakest answering class (0.633 → 0.650):
  the tune teaches format and discipline, not new knowledge.

### Three-way (four-model) comparison

`results/scaling_comparison.json` — same frozen contract, same
scorer, all four systems:

| system | correctness | source support | tool_call verdicts | multi_doc correctness |
|---|---|---|---|---|
| Qwen3-8B base | 0.598 | 0.617 | 0.000 | 0.771 |
| Qwen3-8B tuned (v1 data) | 0.712 | 0.742 | 0.000 | 0.729 |
| Qwen3-32B base | 0.621 | 0.671 | 0.000 | 0.813 |
| **Qwen3-32B tuned (v2 data)** | **0.727** | 0.735 | **0.694** | 0.813 |

Confound, stated in the artifact itself: the 8B tuned model
trained on dataset v1 and the 32B tuned model on v2, so the
tuned-vs-tuned comparison mixes a model-size effect with a
dataset effect (v2 is ~9× larger and adds the tool_call class).
The clean comparisons are base-vs-tuned within each size.

## §5 — The adapter

`qwen3-32b-qlora-v1` (the selected epoch-2 adapter, 257 MB,
sha256 `271ffeb0…dc8a`) published exactly like Phase 2:

- GitHub release **`phase6-adapter-v1`** (weights asset);
  `python3 train/fetch_adapter_32b.py` downloads, sha256-verifies
  and assembles it — run end-to-end as the publication proof.
- Committed metadata + model card:
  `train/published/qwen3-32b-qlora-v1/` (README, SHA256SUMS,
  adapter/tokenizer configs).
- Copy in the Modal volume at `phase6_out/p6a-full/adapter/`.
- Hugging Face Hub: not published — no HF token exists (Phase 8
  needs Mani's account; no account was created).

## §6 — Deviations and failures (recorded, not hidden)

1. **FSDP arm is bf16, not 4-bit QLoRA** — FSDP cannot shard
   bitsandbytes weights; both 6b arms use the bf16 config so the
   comparison is internally clean. Documented in both configs.
2. **Negative FSDP scaling is the measured result**, reported
   as-is (43.3% efficiency) rather than tuned until it looked
   good. The 6b schedule was deliberately short; a longer,
   larger-batch schedule might scale positively — untested, and
   claimed nowhere.
3. **Smoke dev-eval limit takes a class-ordered prefix** (first
   200 dev records are all factual), so the smoke validation
   exercised no tool_call records; the verdict metric first ran
   for real on the full-dev checkpoint evals. Noted here because
   the smoke's 0.990 action accuracy is not comparable to the
   full-dev numbers.
4. **Two runtime restarts interrupted local waiter processes**
   during the full run; the Modal-side run was unaffected (the
   deployed-app pattern is precisely the Phase 2/3 lesson), and
   every state claim in this report was re-verified from the
   volume artifacts and function-call results afterward.
5. No run errors: every Phase 6 function returned "ok"; no
   `error.json` was written by any run; the frozen eval graded
   240/240 records with 0 generation errors, once.

## Spend ledger (estimates: container GPU-seconds × published rates)

| run | GPU | GPU-s | $ est |
|---|---|---|---|
| p6b-1gpu | A100-40GB ×1 | 240.0 | 0.146 |
| p6b-fsdp2 | A100-40GB ×2 | 600.0 | 0.365 |
| p6a-smoke-a10080 | A100-80GB | 650.0 | 0.486 |
| p6a-smoke-h100 | H100 | 340.0 | 0.405 |
| p6a-smoke-dev (dev-eval) | A100-80GB | 371.9 | 0.278 |
| p6a-full (2 epochs) | H100 | 6,870.2 | 8.189 |
| p6a-dev-ep1 / ep2 | A100-80GB | 477.7 / 380.1 | 0.357 / 0.284 |
| p6a-frozen (frozen eval) | A100-80GB | 370.2 | 0.277 |
| **Phase 6 total** | | **10,300.1** | **≈ $10.79** |
| **Project cumulative (Phases 0–6)** | | **18,382.2** | **≈ $12.46** |

## What Phase 6 proves — and does not

Proves, with artifacts: a 32B QLoRA fine-tune on a 14K-example
six-class dataset, selected on dev only, improves every headline
metric on the frozen contract (correctness +0.106, abstention F1
+0.180) and teaches an entirely new behaviour class (tool-call
verdicts 0.000 → 0.694) that neither the base models nor the v1
tune had; the Phase 2 multi_doc correctness regression does not
recur at this scale/data; a measured 1-vs-2-GPU FSDP comparison
whose honest answer at this workload is "slower, with 28% less
memory per device"; and an H100-vs-A100-80GB serving decision
made from measured $/example-pass, not list prices.

Does not prove: production training at scale (one rented H100,
one run, synthetic data — the same honesty limits as every prior
phase); that FSDP never pays (only that it does not pay here);
or anything about the Phase 7 serving cells (FP8/AWQ/prefix
caching at 32B), which remain NOT RUN.
