# Phase 3 report — benchmark matrix: base vs tuned serving

Date: 2026-12-05. Status: **complete.** Everything below was
produced by one executed run on this date (the third attempt —
see §5); the artifacts named are committed in this repo (raw cell
logs in `bench/raw/`, force-added past the Phase 2+ gitignore
exactly as the Phase 1 smoke logs were).

## What ran

One Modal driver (`bench/modal_phase3.py`, deployed app +
spawned function per the Phase 2 pattern) served **both models in
one vLLM server** on an L4 — base `qwen3-8b-base` and the Phase 2
adapter as the LoRA module `qwen3-8b-tuned`, the same
side-by-side arrangement Phase 2's frozen eval used — and ran the
20-cell matrix of `bench/load_harness.phase3_cells()` against it
over localhost:

- **Models:** base Qwen3-8B (bf16) vs tuned (adapter
  `qwen3-8b-qlora-v1` served via `--enable-lora`, weights NOT
  merged).
- **Prompt profiles (fixed sets, seed 42, identical for both
  models):** *short* = the first 96 frozen-eval prompts (the
  Phase 1 prompt shape; measured 324 tokens mean, 296–356);
  *long* = the first 64 eval questions over a whole-corpus context
  stuffed to a ~4,400-token target (measured 4,556 tokens mean,
  4,514–4,601). Long prompts are a serving workload only — no
  completion was scored; quality was graded in Phases 1–2.
- **Concurrency:** 1, 4, 8, 16, 32 (closed loop, each prompt sent
  exactly once per cell). 96 requests per short cell, 64 per long
  cell — 1,600 requests total, **0 errors in every cell**.
- **Generation:** max_tokens 256, temperature 0, seed 42, Qwen3
  thinking disabled — identical for every cell. Two warmup
  requests per model preceded the matrix and are not reported.

## Environment (from `results/phase3_run_manifest.json`)

| Item | Value |
|---|---|
| GPU | NVIDIA L4, driver 620.70.06, 23,034 MiB |
| GPU memory used | 19,392 MiB after server start; 19,694 MiB after all cells |
| vLLM | 0.34.0 (pinned) · torch 2.14.0+cu130 |
| Serve command | `vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b-base --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.9 --seed 42 --enable-lora --lora-modules qwen3-8b-tuned=/hf-cache/phase2_out/full-v1/adapter` |
| Timings | server start 220.1 s · warmup 6.6 s · cells 2,372.8 s · total 2,617.0 GPU-s |

Prefix caching is **off** in this config (the Phase 1 baseline
choice, kept for comparability). Results are recomputed from the
raw logs by `bench/summarize_benchmarks.py` into
`results/benchmarks.json`; the aggregator refuses to publish if a
recomputed summary disagrees with a stored one, and none did.

## The matrix

### Short prompts (~324 tokens in, ~39 base / ~26 tuned tokens out)

| Model | Conc | TTFT p50 | TTFT p95 | Lat p50 | Lat p95 | TPOT | Out tok/s | Req/s | Err |
|---|---|---|---|---|---|---|---|---|---|
| base | 1 | 162 ms | 168 ms | 2206 ms | 4015 ms | 60.0 ms | 16.0 | 0.41 | 0 |
| base | 4 | 235 ms | 344 ms | 2588 ms | 4544 ms | 66.9 ms | 54.7 | 1.40 | 0 |
| base | 8 | 263 ms | 548 ms | 2812 ms | 4796 ms | 71.9 ms | 96.5 | 2.48 | 0 |
| base | 16 | 314 ms | 982 ms | 3413 ms | 5433 ms | 83.0 ms | 157.2 | 4.03 | 0 |
| base | 32 | 495 ms | 1989 ms | 4598 ms | 6714 ms | 110.7 ms | 215.6 | 5.53 | 0 |
| tuned | 1 | 175 ms | 179 ms | 1562 ms | 2383 ms | 63.0 ms | 14.9 | 0.57 | 0 |
| tuned | 4 | 245 ms | 360 ms | 1878 ms | 2700 ms | 70.8 ms | 50.8 | 1.92 | 0 |
| tuned | 8 | 280 ms | 598 ms | 2093 ms | 2938 ms | 77.7 ms | 89.0 | 3.39 | 0 |
| tuned | 16 | 403 ms | 1074 ms | 2673 ms | 3584 ms | 93.1 ms | 140.5 | 5.35 | 0 |
| tuned | 32 | 665 ms | 2170 ms | 3934 ms | 5883 ms | 126.9 ms | 185.8 | 7.08 | 0 |

### Long prompts (~4,556 tokens in, ~34 base / ~25 tuned tokens out)

| Model | Conc | TTFT p50 | TTFT p95 | Lat p50 | Lat p95 | TPOT | Out tok/s | Req/s | Err |
|---|---|---|---|---|---|---|---|---|---|
| base | 1 | 1511 ms | 1540 ms | 3405 ms | 4519 ms | 62.5 ms | 9.4 | 0.28 | 0 |
| base | 4 | 6492 ms | 8240 ms | 9855 ms | 12308 ms | 100.5 ms | 13.4 | 0.39 | 0 |
| base | 8 | 16230 ms | 18186 ms | 19906 ms | 21570 ms | 105.5 ms | 13.3 | 0.40 | 0 |
| base | 16 | 36828 ms | 39380 ms | 40067 ms | 43374 ms | 103.0 ms | 13.4 | 0.39 | 0 |
| base | 32 | 74317 ms | 78267 ms | 77666 ms | 81954 ms | 105.4 ms | 13.2 | 0.40 | 0 |
| tuned | 1 | 1630 ms | 1658 ms | 3030 ms | 4039 ms | 65.3 ms | 7.8 | 0.31 | 0 |
| tuned | 4 | 6242 ms | 7576 ms | 9081 ms | 11092 ms | 120.1 ms | 10.5 | 0.42 | 0 |
| tuned | 8 | 15630 ms | 17294 ms | 18446 ms | 20413 ms | 121.5 ms | 10.5 | 0.42 | 0 |
| tuned | 16 | 34282 ms | 36711 ms | 37153 ms | 39609 ms | 118.7 ms | 10.5 | 0.42 | 0 |
| tuned | 32 | 70571 ms | 73115 ms | 72651 ms | 75767 ms | 117.1 ms | 10.4 | 0.43 | 0 |

## Base vs tuned — what the adapter does to serving

- **Per-token cost is real and grows with concurrency.** TPOT
  (tuned vs base): short +5.0% at concurrency 1 → +14.6% at 32;
  long +4.5% at 1 → +11–20% at 4–32. Serving the adapter as a
  LoRA module is not free: the extra low-rank matmuls cost
  ~5% per token unloaded and ~12–20% under load. TTFT at
  concurrency 1 is likewise ~8% higher for the tuned model on
  both profiles (162→175 ms short, 1511→1630 ms long).
- **But the tuned model writes less, and that dominates the
  user-visible numbers.** It answers in the taught concise format:
  26.3 vs 39.0 output tokens/request (short, −33%) and 24.8 vs
  33.7 (long, −26%). End-to-end latency p50 is therefore *lower*
  for the tuned model in **every** cell (e.g. short c1: 1562 vs
  2206 ms; long c32: 72,651 vs 77,666 ms), and request throughput
  is higher in every cell despite lower token throughput —
  a serving comparison that ignored output length would
  misreport both directions of this.
- **Long-context concurrency is KV-cache-bound, not
  compute-bound.** A 4,556-token prompt needs ~0.66 GB of KV
  cache; with bf16 weights resident, the L4's KV budget admits
  only ~5 such sequences at once. From concurrency 4 up, added
  client concurrency mostly queues: TTFT p50 climbs to 74 s
  (base) / 71 s (tuned) at concurrency 32 while output
  throughput plateaus (13.4 / 10.5 tok/s) and per-request latency
  is dominated by queue wait. Those TTFT numbers measure
  queueing on this hardware/config — stated plainly so nobody
  reads them as prefill speed (prefill-only TTFT is the
  concurrency-1 row: ~1.5–1.6 s for 4.5K tokens).
- **Consistency check vs Phase 1 smoke:** the Phase 1 smoke run
  (base only, no LoRA in the server, 16 prompts) measured TTFT
  p50 154/205 ms and TPOT 60.1/64.5 ms at concurrency 1/8; this
  matrix's base short cells read 162/263 ms and 60.0/71.9 ms —
  same serving behaviour, with the small deltas consistent with
  the larger prompt set (96 vs 16, harder tail) and the
  LoRA-enabled server.

## Time and cost

| Item | Value |
|---|---|
| Measured run (attempt 3) | 2,617.0 GPU-s → **$0.54 estimated** |
| Killed attempts 1–2 + diagnostic probe (unmeasured, app lifetimes) | ~930 GPU-s → ~$0.19 estimated |
| **Phase 3 total** | **~$0.73 estimated** (`results/phase3_spend_ledger.json`) |
| Project cumulative (Phases 1–3) | **≈ $1.67–1.73 estimated** of the $30 credit budget |

All spend figures are estimates (GPU-seconds × Modal's published
L4 rate $0.000206/s), not billing exports.

## §5 — Deviations and failures (recorded, not hidden)

1. **The Phase 0 plan's wider matrix did not run.** The scaffolded
   `benchmark_matrix.yaml` listed FP8, AWQ, prefix-caching and
   merged-weights configurations at concurrency 1/8/32/64, plus a
   structured-outputs run. Phase 3 as executed is the
   base-vs-tuned matrix above (2 models × 2 profiles × concurrency
   1/4/8/16/32). The FP8/AWQ/prefix-caching/merged cells remain
   **unrun and unclaimed**; the config file now describes the
   executed matrix and says so.
2. **Attempt 1 was killed during server start — a real bug.**
   The manifest's prompt-token stats used
   `len(tokenizer.apply_chat_template(...))`; the transformers
   v5 line resolved by vLLM 0.34.0 returns a BatchEncoding, so
   every prompt "measured" exactly 2 tokens (the dict's key
   count). Spotted in the run's own log print before any cell
   ran; fixed with a shape-tolerant counter
   (`bench/modal_phase3.py::_chat_token_count`); the re-run's
   measured profiles (324 / 4,556 tokens) match Phase 1's
   usage-reported input tokens. No data from attempt 1 exists.
3. **Attempt 2 was killed by operator error — mine.** Polling
   output for the collection script reports *cumulative* elapsed
   times; summing them as if they were intervals made the run
   look ~4× slower than it was, and it was stopped while
   progressing normally through its first cell. A diagnostic
   probe (identical server; non-streaming + streaming +
   mini-matrix per model) then verified every operation at full
   speed before attempt 3 ran the identical code unchanged
   except per-cell progress prints. No data from attempt 2 or
   the probe is used anywhere; their GPU time is in the ledger
   as an unmeasured estimate.
4. **Observation lag is not run behaviour.** Modal log/volume
   views lagged the function by minutes throughout (one cell
   appeared to run 9.5 minutes; its own generation timer read
   203.8 s). All durations in this report come from in-container
   timers and the raw logs, never from wall-clock observation.

## What Phase 3 proves — and does not

Proved (README claim map updated): base and LoRA-served tuned
Qwen3-8B benchmarked head-to-head on one vLLM 0.34.0 server
across short and long prompt profiles and a 1–32 concurrency
sweep — TTFT/TPOT/latency/throughput/error rate per cell, with
the LoRA serving overhead measured (~5% per token at
concurrency 1, ~12–20% under load) and shown to be outweighed
in end-to-end latency by the tuned model's shorter outputs on
this workload.

Not proved: FP8/AWQ quantization trade-offs, prefix-caching
effects, merged-vs-LoRA serving, structured-outputs overhead —
none of those configurations ran. Nothing here is a claim about
any other GPU, model size, or a multi-replica deployment.
