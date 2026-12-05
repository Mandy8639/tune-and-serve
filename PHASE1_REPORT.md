# Phase 1 report — base model served, base scorecard measured

Date: 2026-12-05. Status: **complete.** Everything below was produced
by executed runs on this date; the artifacts named are committed in
this repo.

## What ran

One Modal driver (`serve/modal_phase1.py`) did the whole phase:

1. `download_weights` (CPU function) snapshot-downloaded
   `Qwen/Qwen3-8B` into the Modal Volume `tune-and-serve-hf-cache`
   (snapshot `b968826d9c46dd6066d109eabc6255188de91218`). First run:
   45.5 s. Later runs reuse the cache (0.8 s).
2. `phase1` (L4 GPU function) launched `vllm serve` as a subprocess
   with the exact command rendered by `serve/serve_vllm.py` from
   `serve/configs/base_qwen3_8b.yaml`, health-polled the endpoint,
   ran the full frozen 240-question eval over HTTP
   (`eval/run_eval.py`, deterministic lexical retriever, temperature
   0, seed 42, Qwen3 thinking disabled), then ran the smoke benchmark
   (`bench/load_harness.py`, base bf16, first 16 eval prompts,
   concurrency 1 and 8) against the same endpoint.
3. The local entrypoint wrote the artifacts back into the repo and
   computed GPU-seconds + the spend estimate.

## Environment (from `results/phase1_run_manifest.json`)

| Item | Value |
|---|---|
| GPU | NVIDIA L4, driver 620.70.06, 23,034 MiB |
| vLLM | 0.34.0 (pinned, as planned) |
| torch | 2.14.0+cu130 (CUDA 13.0) — resolved by vLLM 0.34.0's own pins |
| transformers | 5.22.2 (vLLM-resolved) |
| Serve command | `vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b-base --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.9 --seed 42` |
| Eval run | 240 records, **0 errors** (`eval/answers/base_qwen3_8b.json`, raw completions in `eval/raw/base_qwen3_8b_completions.json`) |

Note: `requirements.txt` (Phase 0) guessed torch ~2.9 / transformers
~4.57 for the GPU phase. vLLM 0.34.0 actually pins torch 2.14.0 and
transformers 5.22.2; the manifest records the real versions, and the
requirements file's own header already required exactly this
adjustment to be recorded.

## Base scorecard — Qwen3-8B, zero-shot, frozen 240-question contract

Scored by the inherited **unmodified** scorer (`eval/score.py`) via
`python3 eval/report_base.py --system base_qwen3_8b --out
results/base_scorecard.json`. Full file: `results/base_scorecard.json`.

| Class | n | Primary metric | Value | Other |
|---|---|---|---|---|
| factual | 60 | correctness | **0.600** | source support 0.567 |
| multi_doc | 48 | correctness | **0.771** | source support 0.865 |
| stale_conflict | 24 | correctness | **0.250** | source support 0.250 |
| unanswerable | 36 | abstention F1 | **1.000** | — |
| permission_denied | 36 | abstention F1 | **1.000** | permission leaks **0** |
| tool_call | 36 | verdict accuracy | **0.000** | — |
| **Overall** | 240 | correctness (answer classes) | **0.598** | source support **0.617**, abstention P/R/F1 = 0.522 / 1.000 / 0.686, leaks 0, avg latency 2,235 ms |

Reading it honestly:

- The base instruct model follows the prompt's abstain/refuse
  instructions perfectly on the two classes that exist only in
  restricted/absent sources (F1 1.000, **zero permission leaks**).
- It **over-abstains**: abstention recall is 1.0 but precision is
  0.522 — it also refuses questions it should answer, which is the
  main drag on stale_conflict (0.250; e.g. q181, it abstained where
  the current value was in context) and part of the factual misses.
- It **never emits a parseable tool verdict** (0.000): with an empty
  context on tool_call questions it answers with the abstention
  string instead of leading with ALLOW / DENY / ESCALATE (raw q205
  kept in `eval/raw/`).
- Citation discipline is mid: source support 0.617 overall — far
  above the 9.1% the much smaller Qwen2.5-1.5B scored in the source
  project, but 38% of answers still cite sources that don't support
  them or omit the citation format.

This is the baseline Phase 2's fine-tune must beat — most headroom:
tool_call verdicts (0.000), stale_conflict (0.250), abstention
precision (0.522), source support (0.617).

## Smoke benchmark (NOT the Phase 3 matrix)

Base bf16 config, first 16 eval prompts, streaming; raw logs in
`bench/raw/`, summaries in `results/smoke_benchmark.json`.

| Concurrency | TTFT p50 | TTFT p95 | TPOT | Output tok/s | Req/s | Errors |
|---|---|---|---|---|---|---|
| 1 | 154 ms | 166 ms | 60.1 ms | 15.7 | 0.58 | 0 |
| 8 | 205 ms | 217 ms | 64.5 ms | 86.1 | 3.17 | 0 |

## Time and cost

| Item | Value |
|---|---|
| Server start (vLLM) | 189.5 s |
| Eval (240 q) | 67.5 s |
| Smoke bench | 32.7 s |
| **GPU-seconds (successful attempt)** | **290.6 s** |
| Spend estimate @ $0.000206/s (Modal L4) | **$0.06** |

The spend figure is an **estimate** (GPU-seconds × Modal's published
L4 per-second rate, plan §8), not a billing export. Two honest
caveats: the successful run's log shows one container **preemption
and restart** by Modal — the preempted attempt consumed an
unmeasured partial amount of GPU time, so the true Phase 1 GPU total
is 290.6 s + that partial (worst case roughly double, ≈ $0.12); and
the first attempt (below) plus a 16-second diagnostic run consumed
seconds of GPU time each. All-in, Phase 1 spend is on the order of
**$0.06–0.15** — far under the $5 expectation and the project cap.

## Deviations and failures (recorded, not hidden)

1. **First attempt failed at result transport.** The GPU function's
   return payload failed to deserialize in the local venv ("the
   'torch' module is not available in the local environment") and
   its output was lost; no scorecard came from that attempt. The
   weights download in the same run succeeded and was reused. A
   same-image diagnostic (L4, torch 2.14.0+cu130, CUDA available,
   vLLM 0.34.0 imports cleanly) ruled out an environment
   incompatibility. Fix: the function now writes results as JSON
   into the volume and returns only a status string; exceptions are
   captured to `phase1_out/error.json`. The second attempt ran
   clean end to end.
2. **Version drift vs the Phase 0 guesses** — see the environment
   note above; the model, the eval contract, and the vLLM pin did
   not change.
3. **Retriever guard added during implementation:** a context block
   containing the question's own forbidden terms is suppressed
   before prompting (a unit test caught a corpus value collision —
   "90 days" — that would otherwise have leaked a restricted value
   into the prompt). Documented in `eval/run_eval.py`.

## What Phase 1 proves — and does not

Proved (README claim map updated accordingly): base Qwen3-8B served
with vLLM on a rented L4; base scorecard measured on the full frozen
contract; smoke-level serving numbers for the base bf16 config.

Not proved: anything about fine-tuning (Phase 2), the benchmark
matrix (Phase 3), or costs at scale (Phase 4). The endpoint is not
live 24/7; it existed only inside the recorded run above.
