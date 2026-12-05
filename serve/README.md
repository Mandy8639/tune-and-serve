# serve/ — Phases 1 and 3

vLLM serving for base Qwen3-8B (Phase 1) and for the benchmark matrix
— bf16 vs FP8 vs AWQ, prefix caching on/off, LoRA adapter vs merged
weights (Phase 3).

**Status: Phase 1 RUN (2026-12-05).** `modal_phase1.py` is the Phase 1
driver: it caches the weights in a Modal Volume, launches
`vllm serve` (command rendered by `serve_vllm.py` from
`configs/base_qwen3_8b.yaml`) on a Modal L4, runs the frozen eval and
the smoke bench against the live endpoint, and writes the artifacts
back into the repo. The base model has been served and measured —
see `PHASE1_REPORT.md`. **The endpoint is not live 24/7** and the
dashboard must never describe it as such — serving runs on rented
GPUs on recorded dates (plan §5). The Phase 3 matrix configs remain
unrun.
