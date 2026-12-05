# bench/ — Phase 3 (not yet run)

Load harness + benchmark matrix for the vLLM serving configurations
(bf16 vs FP8 vs AWQ, prefix caching, LoRA-served vs merged, concurrency
1–64, one structured-outputs run).

**Status: load generation implemented; Phase 3 matrix NOT run.**
`load_harness.py` loads the matrix and prints the run plan (6
configurations × 4 concurrency levels = 24 runs), and its streaming
load generator (TTFT / TPOT / throughput from SSE streams) is
implemented and was exercised in the Phase 1 smoke runs
(`bench/raw/smoke_base_bf16_c{1,8}.json` — 16 prompts, base bf16,
labelled smoke). **The full matrix has not been executed; the only
performance numbers in this repo are those two smoke runs.**

Raw logs land in `bench/raw/` with an environment manifest per run;
`results/benchmarks.json` will be recomputed from them, never
hand-written.
