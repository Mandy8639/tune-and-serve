# bench/ — Phase 3 (not yet run)

Load harness + benchmark matrix for the vLLM serving configurations
(bf16 vs FP8 vs AWQ, prefix caching, LoRA-served vs merged, concurrency
1–64, one structured-outputs run).

**Status: skeleton only.** `load_harness.py` loads the matrix and
prints the run plan (6 configurations × 4 concurrency levels = 24
runs); the load-generation body is Phase 3 work and raises
`NotImplementedError`. **No benchmark has been executed and no
performance number is claimed anywhere in this repo.**

Raw logs will land in `bench/raw/` with an environment manifest per
run; `results/benchmarks.json` will be recomputed from them, never
hand-written.
