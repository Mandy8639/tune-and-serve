# Phase 0 report — contract, dataset, scaffolding

Date: Dec 4, 2026 · Spend: **$0** (no GPU rented, no account created or
used) · Plan: `open-model-serving-finetuning-build-plan.md` §3 Phase 0.

## 1. Inherited contract — verified

Copied byte-for-byte from `Mandy8639/swapproof` (see
`data/ATTRIBUTION.md`):

- `data/corpus.json` sha256
  `f5f52836663992df5436a41a62ca04d971d41d080e2fb4e1910de915b9c270a9`
  — equals the frozen `data/corpus_hash.txt` from the source repo.
- `data/eval_set.json` sha256
  `662e2089932ee5aa29ed44536b9b12232970bfc7686fcab50a559f2c1a5c7e24`
  (240 questions: factual 60, multi_doc 48, unanswerable 36,
  permission_denied 36, tool_call 36, stale_conflict 24).
- `eval/score.py` sha256
  `7017b24ea1a8b187e4a851e0a6e1b8889dbf91dc22282927e85f5f8f001ef71f`
  (unmodified).

Scorer reproduction (`python3 eval/report.py`):

```
Wrote results/inherited_scorecard.json
REPRODUCTION: bit-for-bit identical to the published SwapProof scorecard for all 5 systems (overall + per-class).
  frontier_naive   correctness=0.4394 source_support=0.6212 permission_leaks=31 verdict_accuracy=0.4444
  frontier_tuned   correctness=0.9621 source_support=0.9697 permission_leaks=0 verdict_accuracy=0.9167
  open_tuned       correctness=0.8636 source_support=0.8939 permission_leaks=0 verdict_accuracy=0.8611
  open_b_tuned     correctness=0.9015 source_support=0.9280 permission_leaks=0 verdict_accuracy=0.8889
  routed           correctness=0.9242 source_support=0.9318 permission_leaks=0 verdict_accuracy=0.8333
```

(The five systems are the source repo's deterministic simulators —
this proves the scorer and contract are intact, nothing more.)

## 2. SFT dataset — built, leak scan PASS

```
$ python3 dataset/build_dataset.py
facts excluded for forbidden-term value collision: 3 ['retention.chat_logs', 'retention.email_archive', 'security.password_rotation_internal']
train.jsonl: 1593 records, sha256=7ffd8d2b0cc11fe118d7794d045707c4ba72c3fb1db585d9dc1dca09ddd8e8e5
  by class: {'factual': 659, 'multi_doc': 495, 'permission_denied': 159, 'stale_conflict': 67, 'unanswerable': 213}
dev.jsonl: 149 records, sha256=9c00063ae559822a21d655fc473f074b538abb878aa82f35806b50f5b4e4d000
  by class: {'factual': 61, 'multi_doc': 45, 'permission_denied': 11, 'stale_conflict': 5, 'unanswerable': 27}
total: 1742 records

$ python3 dataset/leak_scan.py
records scanned: 1742
forbidden terms checked: 49
forbidden-term hits: 0
exact question duplicates vs frozen eval: 0
questions sharing a word 8-gram with the frozen eval: 0
(informational) distinct shared word 5-grams: 4
LEAK SCAN: PASS
```

Full method, class table, and design notes: `dataset/DATASET.md`.

## 3. Scaffolds — dry-run outputs (nothing executed)

```
$ python3 train/train_qlora.py
config OK; dataset hashes match the Phase 0 freeze.
DRY RUN: training not executed (no --execute-on-gpu). Phase 0 scaffold — no training run is claimed.

$ python3 serve/serve_vllm.py
vLLM version pin: 0.34.0
command: vllm serve Qwen/Qwen3-8B --served-model-name qwen3-8b-base --host 0.0.0.0 --port 8000 --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.9 --seed 42
DRY RUN: server not started (no --launch). Phase 0 scaffold — no serving run is claimed.

$ python3 bench/load_harness.py
benchmark plan: 6 configurations x 4 concurrency levels = 24 runs
  ...

$ python3 eval/run_eval.py
DRY RUN: no endpoint given. Phase 0 scaffold — no model has been evaluated from this repo.
```

## 4. Local tests

```
$ python3 -m venv .venv && .venv/bin/pip install pyyaml pytest
$ .venv/bin/python -m pytest tests/ -q
19 passed in 21.38s
```

Coverage: corpus/eval/scorer hash integrity; bit-for-bit scorecard
reproduction; dataset hashes, schema, byte-exact canonical targets,
context grounding of every cited value, stale targets using the
current value only, refusal withheld-notice shape, plan-range class
counts, builder determinism (rebuild == shipped files); leak scan
pass + a planted-leak negative control; train/serve/bench/eval
scaffold config parsing, command rendering, run-plan expansion, and
response parsing.

## 5. What Phase 1 needs from Mani

Per plan §7, in order:

1. **Create a Modal account** (modal.com) — the recommended first
   account: Starter includes $30/mo free compute credit, per-second
   billing, no card needed for the credit. Sign-up is Mani's to do.
   (A Hugging Face account is also needed to pull Qwen3-8B weights in
   the serving environment and, in Phase 2, to publish the adapter;
   RunPod is the fallback serving option, not needed yet.)
2. **Phase 1 go-ahead** once the account exists: serve base
   Qwen3-8B under vLLM on an L4, run the full frozen 240 against the
   live endpoint, produce `results/base_scorecard.json` + smoke
   benchmark + the first cost-log row.
3. **Estimated Phase 1 cost: $0–5** (~2 GPU-hours on an L4; the Modal
   Starter credit is expected to cover it entirely). Project cap
   remains $75 total; expected total $30–60.
