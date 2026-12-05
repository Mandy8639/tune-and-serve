# Phase 7 Report — Serving Matrix v2 (FP8, AWQ, Prefix Caching, 32B Serving, Simulated Traffic)

**Date:** 2026-12-05
**Status:** COMPLETE — all 19 benchmark cells ran, all three
quantization quality checks graded on the frozen 240, traffic test
completed. 0 not-run cells.
**Spend:** $1.77 measured stages (7,086.3 GPU-s); ≈ $1.92–2.62
including failed/superseded attempts (see §7). Project cumulative
≈ $14.4–15.1 of the $30 cap.
**Code:** `bench/modal_phase7.py` (Modal app `tune-and-serve-phase7`,
deployed-app + spawn + volume polling, as in Phases 3/6),
`bench/load_harness.py` (Phase 7 cells + open-loop traffic),
`bench/summarize_phase7.py` → `results/phase7_benchmarks.json`,
`eval/report_phase7.py` → `results/quantization_comparison.json`.

All cells: vLLM 0.34.0, same harness discipline as Phase 3 — fixed
request counts, greedy decoding, percentiles recomputed from the
committed raw logs (`bench/raw/phase7_*.json`) by
`bench/summarize_phase7.py`, which refuses to publish if a
recomputed summary differs from the manifest. Short profile =
Phase 3's short prompts (~324 tok). The frozen eval, its corpus,
and its scorer were never edited; quantization quality was graded
on the frozen 240 exactly as served.

---

## 1. FP8 serving (tuned 8B, L4) — quality-neutral, ~2.3× throughput

The FP8 cells serve the **merged** tuned checkpoint (Phase 2
adapter merged into the bf16 base) with vLLM's dynamic FP8
(`--quantization fp8`). The same stage also served the merged
checkpoint **unquantized** (`tuned_qwen3_8b_merged`) — a merge
control, so the FP8 delta is isolated from merge rounding.

| Cell (short) | TTFT p50 | Latency p50 | TPOT | Out tok/s |
|---|---|---|---|---|
| merged bf16 c1 | 167 ms | 1,497 ms | 60.2 ms | 15.6 |
| merged bf16 c8 | 203 ms | 1,666 ms | 65.6 ms | 108.4 |
| merged bf16 c32 | 645 ms | 3,500 ms | 116.3 ms | 210.9 |
| **FP8 c1** | 96 ms | 928 ms | 37.7 ms | 25.1 |
| **FP8 c8** | 122 ms | 1,016 ms | 39.6 ms | 179.5 |
| **FP8 c32** | 173 ms | 1,366 ms | 49.3 ms | 483.4 |

**Quality (frozen 240, unmodified scorer):**

| System | Correctness | Source support | Abstention F1 | Leaks |
|---|---|---|---|---|
| Phase 2 tuned, LoRA-served (Phase 3) | 0.712 | 0.742 | 0.735 | 0 |
| Merged bf16 (merge control) | 0.705 | 0.735 | 0.735 | 0 |
| **FP8 (of merged)** | **0.705** | 0.727 | 0.735 | 0 |

- Merge cost (control vs LoRA-served): correctness −0.008,
  support −0.008 — one stale_conflict question; the merge is not
  free, and the control is what makes that visible.
- **FP8 delta vs the merged control: correctness 0.000**,
  source support −0.008 (one multi_doc citation), abstention
  identical, leaks 0. At the resolution of 240 questions, FP8
  serving costs no measurable correctness while cutting c32
  latency p50 by 61% and raising throughput 2.3×.

## 2. AWQ serving (tuned 8B, L4) — fastest cells, small real quality cost

Path (documented because the brief required a working one):
**llm-compressor** `oneshot` with `AWQModifier(targets="Linear",
scheme="W4A16_ASYM", ignore=["lm_head"])`, applied to the merged
bf16 checkpoint. Calibration: the first 512 prompts of
`dataset/train.jsonl` — the adapter's own SFT train data,
chat-rendered — **never eval data** (calibrating on the frozen
eval would contaminate the quality check). Quantization took
2,413 s on an L4 ($0.50). The checkpoint is served with
`--quantization awq_marlin`.

| Cell (short) | TTFT p50 | Latency p50 | TPOT | Out tok/s |
|---|---|---|---|---|
| **AWQ c1** | 93 ms | 563 ms | 21.3 ms | 41.8 |
| **AWQ c8** | 73 ms | 622 ms | 23.6 ms | 298.4 |
| **AWQ c32** | 154 ms | 1,062 ms | 36.4 ms | 658.0 |

**Quality (frozen 240):** correctness 0.705 → **0.682** (−0.023),
source support 0.735 → 0.712 (−0.023), abstention F1 +0.011,
leaks 0. The regressions concentrate in `stale_conflict`
(correctness + support). Unlike FP8, AWQ W4A16's speed is bought
with a small, measured quality loss — the trade-off is now a
number, not an assumption: AWQ is 36% faster than FP8 at c32
(658 vs 483 tok/s) for −2.3 points of frozen-eval correctness.

## 3. Prefix caching (base 8B, L4) — the support-assistant shape lives or dies on it

Workload: 96 prompts sharing one ~4,581-token prefix (system
prompt + a ~4.4K-token policy context + role line), differing only
in the trailing question — the shape of a support assistant with a
fixed policy context. The effective engine setting was verified
from each server's log (`enable_prefix_caching=False/True`); see
§8 for why the first attempt at this stage was discarded.

| Cell | TTFT p50 | Latency p50 | Out tok/s |
|---|---|---|---|
| caching OFF c8 | 10,175 ms | 16,866 ms | 18.1 |
| caching ON c8 | 248 ms | 2,840 ms | 96.1 |
| caching OFF c32 | 58,736 ms | 65,055 ms | 18.1 |
| caching ON c32 | 526 ms | 4,754 ms | 205.8 |

With caching off, every request re-prefills 4.6K tokens; the GPU
saturates and the queue explodes (TTFT p50 ~59 s at c32).
**Prefix caching: TTFT p50 −97.6% at c8 (41×) and −99.1% at c32
(112×); throughput 5.3× / 11.4×.** For this workload shape,
prefix caching is not an optimisation — it is the difference
between a viable and a non-viable deployment.

## 4. 32B serving (base + tuned, A100-80GB) — size curve extended

| Cell (short) | TTFT p50 | Latency p50 | TPOT | Out tok/s |
|---|---|---|---|---|
| base 32B c1 / c8 / c32 | 123 / 140 / 177 ms | 1,590 / 1,717 / 2,142 ms | 41.9 / 45.0 / 51.2 ms | 22.7 / 159.2 / 470.5 |
| tuned 32B c1 / c8 / c32 | 144 / 156 / 198 ms | 1,316 / 1,415 / 1,889 ms | 46.9 / 49.5 / 57.2 ms | 19.9 / 144.1 / 399.3 |

Tuned 32B (Phase 6 adapter, LoRA-served) has *lower* end-to-end
latency than base 32B at every concurrency despite slightly
higher TPOT — the same Phase 3 effect: the tuned model emits
shorter answers (it answers or abstains instead of rambling).
Cross-phase size curve (Phase 3 8B on L4 vs Phase 7 32B on
A100-80GB — different hardware, labelled as such in
`results/phase7_benchmarks.json`): the 32B on the A100 beats the
8B on the L4 on every cell, i.e. at these sizes the hardware
step dominates the parameter step. The honest within-phase
comparison is base-vs-tuned on the same A100, above.

## 5. Traffic test — SIMULATED (no real users exist)

**SIMULATED production-shaped traffic — synthetic Poisson
arrivals against a local vLLM server; no real users, no
production system.** Tuned 8B (LoRA-served, Phase 3 config),
open-loop Poisson arrivals at λ = 1.0/s over a 1,800 s horizon,
85% short / 15% long prompt mix (long = unique ~4.6K-token
contexts, so prefix caching does not help them), seeds fixed
(42 arrivals / 123 mix), in-flight cap 192, max 256 output
tokens. SLO budgets stated in advance: latency ≤ 5 s and ≤ 10 s,
TTFT ≤ 1 s (fractions of successful requests).

| Metric (SIMULATED) | Overall | Short (1,490) | Long (282) |
|---|---|---|---|
| Requests / errors | 1,772 / **0 (0.0%)** | — | — |
| Latency p50 / p95 | 2,686 / 5,875 ms | 2,489 / 5,343 ms | 4,335 / 8,264 ms |
| TTFT p50 / p95 | 242 / 2,932 ms | 231 / 2,185 ms | 1,720 / 5,013 ms |
| ≤ 5 s latency | 89.2% | 91.9% | 74.8% |
| ≤ 10 s latency | 99.6% | 99.8% | 98.6% |
| TTFT ≤ 1 s | 70.0% | 83.2% | 0.0% |

Stability: six 5-minute buckets, error rate 0.0% in every
bucket, latency p50 between 2.59 s and 3.08 s — no degradation
over the soak. Client-side queue wait averaged 0.56 ms (the
in-flight cap never bound). The long profile's TTFT ≤ 1 s = 0%
is physics, not failure: an uncached 4.6K-token prefill takes
~1.7 s at p50 on an L4; §3 shows the fix when the context is
shared. Raw per-request records: `bench/raw/
phase7_traffic_tuned8b.json` (labelled SIMULATED in the file).

## 6. What Phase 7 establishes

- FP8 is the free lunch on this stack: 2.3× c32 throughput,
  zero measured correctness cost on the frozen 240.
- AWQ is the fastest serving mode measured (658 tok/s c32) and
  the only one with a measured quality cost (−0.023
  correctness) — a priced trade-off.
- Prefix caching is existential for shared-context support
  workloads (up to 112× TTFT).
- The 32B serves production-shaped numbers on one A100-80GB,
  and the tuned 32B is faster end-to-end than base despite
  higher per-token cost.
- The tuned 8B sustains a 30-minute SIMULATED 1 req/s mixed
  load with zero errors and 99.6% of requests inside a 10 s
  budget.

## 7. Spend ledger (estimates, GPU-s × published per-second rates)

| Stage | GPU | GPU-s | $ est. |
|---|---|---|---|
| prepare_merged | CPU | 125.1 | 0.00 |
| fp8 (merged control + FP8 cells + 2 evals) | L4 | 789.4 | 0.1626 |
| awq_quantize (attempt 3, successful) | L4 | 2,413.4 | 0.4972 |
| awq (cells + eval) | L4 | 298.4 | 0.0615 |
| prefix (attempt 2, valid) | L4 | 775.6 | 0.1598 |
| serve32 | A100-80GB | 624.2 | 0.4669 |
| traffic (SIMULATED soak) | L4 | 2,060.2 | 0.4244 |
| **Measured stages total** | | **7,086.3** | **1.7724** |
| prefix attempt 1 (discarded, §8) | L4 | 466.9 | 0.0962 |
| awq_quantize attempt 1 (list bug, §8) | L4 | ~53 | ~0.011 |
| awq_quantize attempt 2 (no result, §8) | L4 | unrecorded (~180–3,600) | ~0.04–0.74 |
| **Phase 7 total** | | | **≈ 1.92–2.62** |

Project cumulative: ≈ $12.46 (Phases 0–6) + Phase 7 ≈
**$14.4–15.1 of the $30 cap**. Ledger:
`results/phase7_spend_ledger.json` (measured stages; the
superseded attempts above are accounted here, per the Phase 3
precedent).

## 8. Deviations and failures (all disclosed, nothing hidden)

1. **Prefix attempt 1 discarded.** The stage discovered the
   caching flags by grepping `vllm serve --help`; in vLLM 0.34
   that prints only frontend args, so neither flag was "found"
   and both arms ran with the V1 default (caching ON) —
   producing identical numbers. The cells were invalid as an
   off/on comparison and were **re-run**, not published. The fix
   passes `--no-enable-prefix-caching` / `--enable-prefix-
   caching` (a `BooleanOptionalAction` pair, verified by
   grepping the installed `vllm/engine/arg_utils.py`) and the
   stage now **fails loudly** unless the engine log's effective
   setting matches the intended arm (verified: off=False,
   on=True).
2. **AWQ attempt 1** failed in seconds: llm-compressor's
   `oneshot` requires a `datasets.Dataset`, not a list
   (`AttributeError: 'list' object has no attribute
   'column_names'`). Fixed by wrapping the calibration texts in
   `Dataset.from_dict({"text": ...})` — the scan/recipe were
   never weakened.
3. **AWQ attempt 2** produced no result and no usable error
   record; its `error.json` was removed by an operator cleanup
   mistake before inspection, so its traceback is
   unrecoverable and its duration unrecorded. Attempt 3 —
   recipe unchanged, only step logging added — completed in
   2,413 s. Recorded here rather than silently retried.
4. **Merged-model control.** FP8/AWQ serve the merged
   checkpoint, so a bf16 merged control was added to the FP8
   stage (cells + frozen eval). This surfaced a real merge cost
   (−0.008 correctness) that a naive Phase-3 comparison would
   have misattributed to quantization.
5. **Traffic bucketing** is 300 s (six buckets), not 60 s — the
   summary's per-bucket series is labelled `bucket_s: 300` in
   the raw file.
6. `modal volume get` refuses to overwrite existing local
   files; `bench/pull_results7.py` now passes `--force` (found
   when re-pulling the corrected prefix cells).

## 9. Artefacts

- `results/phase7_benchmarks.json` — 19 cells + 5 comparison
  groups + SIMULATED traffic summary, recomputed from raw logs.
- `results/quantization_comparison.json` + three new scorecards
  (`tuned_qwen3_8b_merged/fp8/awq`) — frozen-240 quality deltas
  with named regressions.
- `results/phase7_run_manifest.json`,
  `results/phase7_spend_ledger.json`.
- `bench/raw/phase7_*.json` (19 cell logs + traffic raw),
  `eval/answers/tuned_qwen3_8b_{merged,fp8,awq}.json`.
- Code: `bench/modal_phase7.py`, `bench/modal_call7.py`,
  `bench/pull_results7.py`, `bench/summarize_phase7.py`,
  `eval/report_phase7.py`, `bench/load_harness.py` (Phase 7
  additions), `tests/test_phase7_units.py`.
- The merged and AWQ checkpoints live in the Modal volume
  (`phase7_out/merged_tuned_bf16`, `phase7_out/awq_tuned`) for
  Phase 8 to publish; they are not in git (16 GB / ~5 GB).

Phase 8 (publishing + dashboard v2) is a separate assignment
and was not started.
