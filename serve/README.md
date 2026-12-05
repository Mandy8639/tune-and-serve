# serve/ — Phases 1 and 3 (not yet run)

vLLM serving for base Qwen3-8B (Phase 1) and for the benchmark matrix
— bf16 vs FP8 vs AWQ, prefix caching on/off, LoRA adapter vs merged
weights (Phase 3).

**Status: scaffold only.** `serve_vllm.py` renders the exact
`vllm serve` command from `configs/base_qwen3_8b.yaml` and nothing
more; the launch path is deliberately unimplemented in Phase 0.
**No server has been started, no endpoint exists, and the dashboard
must never describe the endpoint as live 24/7** — serving runs on
rented GPUs on recorded dates (plan §5).

Phase 1 needs Mani to create a Modal account first (recommended —
per-second billing, $30 Starter credit covers the ~$0–5 slice), then
the base-model eval run happens against the live endpoint.
