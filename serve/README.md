# serve/ — Phases 1–3

vLLM serving for base Qwen3-8B (Phase 1), the base + adapter
server (Phase 2), and the Phase 3 benchmark matrix.

**Status: Phase 1 RUN (2026-12-05); Phase 3 RUN (2026-12-05) with
`configs/tuned_qwen3_8b.yaml`** — `bench/modal_phase3.py` served
base + the Phase 2 adapter side by side from that config for the
benchmark matrix (see `PHASE3_REPORT.md`). `modal_phase1.py` is the Phase 1
driver: it caches the weights in a Modal Volume, launches
`vllm serve` (command rendered by `serve_vllm.py` from
`configs/base_qwen3_8b.yaml`) on a Modal L4, runs the frozen eval and
the smoke bench against the live endpoint, and writes the artifacts
back into the repo. The base model has been served and measured —
see `PHASE1_REPORT.md`. **The endpoint is not live 24/7** and the
dashboard must never describe it as such — serving runs on rented
GPUs on recorded dates (plan §5). The Phase 0 plan's FP8/AWQ/
prefix-caching serving variants were descoped from Phase 3 and
remain unrun (see `PHASE3_REPORT.md` §5).
