# bench/ — Phase 3 (executed Dec 5, 2026)

Load harness + benchmark matrix for vLLM serving configurations.

**Status: Phase 3 EXECUTED — see `PHASE3_REPORT.md`.**
`modal_phase3.py` (deployed app, spawned via `modal_call.py`,
collected by `pull_results.py`) served base + the Phase 2 adapter
in one vLLM server and ran the 20-cell matrix defined by
`load_harness.phase3_cells()`: base vs LoRA-served tuned ×
{short (~324 tok), long (~4,556 tok)} prompt profiles ×
concurrency {1, 4, 8, 16, 32} — 96 requests per short cell, 64
per long cell, 1,600 requests, 0 errors. Raw logs are in
`bench/raw/phase3_*.json` (force-added past the Phase 2+
gitignore, as the Phase 1 smoke logs were);
`results/benchmarks.json` is recomputed from them by
`summarize_benchmarks.py`, never hand-written.

The Phase 0 plan's wider matrix (bf16 vs FP8 vs AWQ, prefix
caching, merged weights, concurrency 1–64, a structured-outputs
run) was **descoped** from Phase 3 and has NOT run — no number in
this repo comes from those configurations.
`configs/benchmark_matrix.yaml` describes the executed matrix.
