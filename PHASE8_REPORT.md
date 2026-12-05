# Phase 8 report — publishing: dashboard v2 + final write-up (8a); HF Hub pending (8b)

Phase 8 of the scale-up plan splits in two. **Phase 8a — this
report — is COMPLETE**: the GitHub Pages dashboard extended to
render the whole scale-up (Phases 5–7) and the README brought to
its final state. **Phase 8b — Hugging Face Hub publishing — is NOT
DONE and was not attempted**: it is blocked on Mani creating his
own free HF account + write token. No HF account or token exists,
and none was created on his behalf. §3 lists exactly what will be
published when he does. **[Superseded the same day: Mani connected
his HF account, and Phase 8b completed — see §5.]**

Executed 2026-12-05, fully local: **$0 spent in Phase 8.**

## 1 — What shipped in 8a

### Dashboard v2 (`docs/`, source in `dashboard/`)

Same house pattern as Phase 4, unchanged mechanism: Vite
(`base: './'`), built into `docs/` for GitHub Pages (main branch),
all data bundled at build time from a generated static snapshot
(`bench/build_dashboard_data.py` → `dashboard/src/data.json`),
**zero runtime requests**. The data builder was extended with a
`scaleup` section sourced from the committed Phase 5–7 artifacts
(`results/scaling_comparison.json`, the two 32B/8B scorecards,
`dataset/dataset_v2_stats.json`, `dataset/leak_scan_v2_report.json`,
the two `train/runs/p6b-*` manifests,
`results/quantization_comparison.json`,
`results/phase7_benchmarks.json`, and the phase spend ledgers) —
no number in the dashboard is hand-typed where an artifact holds it.

New/updated content:

- **Header** — now describes both builds; the banner names the
  rented hardware (L4/A100/H100) and flags the simulated traffic.
- **§3 Four-model scorecard** — 8B base/tuned + 32B base/tuned on
  the same frozen 240: tool_call verdicts **0.000 → 0.694** (32B
  tune is the first system that emits scored verdicts), the
  Phase 2 multi_doc correctness regression shown as *not*
  recurring (0.813 → 0.813), and the one remaining regression
  named: **multi_doc source support 0.906 → 0.896** at 32B.
  The v1-vs-v2 dataset confound is stated on the section.
- **§4 Dataset v2** — 15,000 examples (train 14,191 / dev 809),
  six classes with per-class counts, tool_call verdict balance
  (667/667/666), leak scan v2 **PASS with 0 hits on all five
  checks** — and the first scan run's failure stated with its
  counts (4 forbidden-term hits, 110 question 8-gram overlaps,
  1,095 content 8-gram overlaps, from `PHASE5_REPORT.md`): the
  generators were rewritten, never the scan.
- **§5 FSDP scaling** — the negative result as measured:
  8.981 vs 7.776 samples/s, **43.3% of ideal 2× efficiency**,
  alongside the sharding win (peak memory 17.03 → 12.31 GB per
  device, −28%; dev losses match 1.176/1.183).
- **§6 Quantization** — the three frozen-240 comparisons with the
  merged-bf16 control: merge cost −0.008 correctness (isolated by
  the control, named per class); **FP8 delta 0.000 correctness**,
  −0.008 support, at 2.3× c32 throughput; **AWQ fastest**
  (658.0 tok/s c32) at **−0.023 correctness**, regressions
  concentrated in stale_conflict (−0.125 correctness/support).
  Serving cells for all three modes included.
- **§7 Prefix caching + 32B serving** — TTFT p50 **41× at c8,
  112× at c32** (throughput 5.3×/11.4×) on the shared-~4.6K-token
  prefix workload, with the discarded first attempt disclosed;
  32B base-vs-tuned cells on the A100-80GB (tuned lower end-to-end
  latency at every concurrency), cross-hardware caution stated.
- **§8 Traffic test** — labelled **SIMULATED** in the heading, in
  a banner, and in the findings: 1,772 requests, 0 errors,
  latency p50/p95 2,686/5,875 ms, SLO fractions 89.2% ≤ 5 s,
  99.6% ≤ 10 s, TTFT ≤ 1 s 70.0% overall and 0.0% on the long
  profile (uncached-prefill physics, stated as such).
- **§9 Cost** — the Phase 4 reproduce-cost analysis kept, plus
  the **final project cost table** summed from the phase ledgers
  (§2 below) and the KPI updated to the final total vs the cap.
- **§10 Limitations** — updated to what remains true: portfolio
  scale (two model sizes, single rented GPUs), simulated traffic
  only, structured-outputs overhead the one NOT RUN item left,
  the 8B tool_call gap and the 32B multi_doc support regression
  standing as measured, and HF Hub publishing pending (owner's
  account/token — §3).

The §1 finding that said "no verdict claim is made anywhere in
this project" was corrected: it now records the v1 gap as closed
by the scale-up in §3.

### README final write-up

- Status header: Phases 0–7 + 8a complete; 8b named as the one
  remaining step, with the reason.
- Loop diagram extended with the Phase 7 and Phase 8a/8b steps.
- New **Scale-up summary (Phases 5–7)** section with the headline
  numbers and report pointers.
- Claim map: only proved rows touched — added the final-cost row
  (✅ Phase 8a, with the tally) and the HF Hub row marked
  **⏳ NOT DONE** with the blocker stated; no other row's status
  changed (Phases 5–7 had already updated theirs).
- Honesty section: scale bullet updated (two model sizes, rented
  single GPUs, synthetic corpora), the simulated-traffic nature
  of the Phase 7 soak stated, and a **Not on Hugging Face Hub
  (yet)** bullet added.
- Stack section's spend line updated to the final figure; cost
  log gained the Phase 8a row ($0).

## 2 — Final project spend tally

Estimates from GPU-seconds × the provider's published per-second
rates (the phase ledgers' method) — not billing exports.

| Phase | GPU-s | $ est. | Source |
|---|---|---|---|
| 0 | 0 | 0.00 | local |
| 1 | 290.6 | 0.06 | `results/cost_analysis.json` (successful attempt; worst case ≈ $0.15) |
| 2 | 4,244.5 | 0.87 | `results/phase2_spend_ledger.json` |
| 3 | 3,547.0 | 0.73 | `results/phase3_spend_ledger.json` (incl. ~930 s estimate for killed attempts/probe) |
| 4 | 0 | 0.00 | local |
| 5 | 0 | 0.00 | local |
| 6 | 10,300.1 | 10.79 | `results/phase6_spend_ledger.json` |
| 7 | 7,086.3 | 1.77 | `results/phase7_spend_ledger.json` (measured stages) |
| 8a | 0 | 0.00 | local |
| **Total (measured stages)** | **25,468.5** | **$14.22** | |

Phase 7's failed/superseded attempts add ≈ $0.15–0.85
(`PHASE7_REPORT.md` §7), putting the all-in total at
**≈ $14.37–15.07**; taking the Phase 1 preempted attempt at its
worst case, **≈ $15.16**. Final figure against the cap:

> **≈ $14.4–15.1 estimated (≈ $15.2 worst case) of the $30 Modal
> credit — roughly half the cap, with every phase's ledger
> committed.**

## 3 — The exact remaining step: HF Hub publishing (Phase 8b)

**Blocker:** publishing to Hugging Face Hub requires Mani's own
HF account and a write token issued to it. Neither exists. Per
the project rule, no account or credential is created on his
behalf — this step is his to unlock, and it is the *only* step
left in the project.

**What Mani needs to do (once, ~5 minutes):**
1. Create a free account at https://huggingface.co/join.
2. Create a token with **write** scope (Settings → Access Tokens).
3. Hand the token to the build environment (or run the upload
   commands himself); the token is used for the upload only.

**What will be published when he does** (two model repos + one
dataset repo under his account namespace; repo names below are
the committed artifact names):

| Artifact | Source today | Contents |
|---|---|---|
| `qwen3-8b-qlora-v1` (model) | GitHub release `phase2-adapter-v1`; metadata in `train/published/qwen3-8b-qlora-v1/` | LoRA adapter weights (sha256 in `SHA256SUMS`), adapter + tokenizer configs, model card (`train/published/qwen3-8b-qlora-v1/README.md`) |
| `qwen3-32b-qlora-v1` (model) | GitHub release `phase6-adapter-v1`; metadata in `train/published/qwen3-32b-qlora-v1/` | LoRA adapter weights (257 MB, sha256 `271ffeb0…dc8a`), adapter + tokenizer configs, model card (`train/published/qwen3-32b-qlora-v1/README.md`) |
| `tune-and-serve-sft-v2` (dataset) | `dataset/train_v2.jsonl` + `dataset/dev_v2.jsonl` | 15,000 examples (train 14,191 / dev 809), dataset card (`dataset/DATASET_V2.md`), leak-scan report (`dataset/leak_scan_v2_report.json`) |

Not in the publish list: the Phase 7 merged-bf16 and AWQ
checkpoints (they live only in the Modal volume and were serving
artifacts for the quantization cells, not published adapters),
and the Phase 6b FSDP adapters (labelled scaling experiments,
not shipped). After the upload, this report and the README claim
map get a one-line update flipping the HF row to ✅ with the repo
URLs — nothing else in the project depends on it.

## 4 — Verification

- **Local tests:** `.venv/bin/python -m pytest tests/ -q` —
  **71 passed** (the Phase 7 count; Phase 8a adds no test-covered
  code paths beyond the data builder, which was run end-to-end to
  produce the snapshot below).
- **Data snapshot:** `bench/build_dashboard_data.py` regenerated
  `dashboard/src/data.json` (35,750 bytes); every scale-up figure
  in it was spot-checked against its source artifact (four-model
  metrics, scan counts, FSDP arms, quantization deltas, prefix
  ratios 41.0×/111.7×, traffic SLOs, ledger sums
  25,468.5 GPU-s / $14.22).
- **Build:** `cd dashboard && npm run build` → `docs/` (JS bundle
  `index-BMFqPj7G.js`, md5 `91c296aabc26b99e201bbc8c2f9b1e84`);
  the bundle was grepped for the new content (four-model
  scorecard, 0.694, leak-scan history, 43.3%, FP8 0.000 delta,
  prefix caching, SIMULATED labels, final cost range, HF Hub
  gap) — all present.
- **Live check (post-push, 2026-12-05):**
  https://mandy8639.github.io/tune-and-serve/ returns **HTTP 200**
  and references the new bundle `assets/index-BMFqPj7G.js`; the
  served bundle returns HTTP 200 and is **md5-identical to the
  local build** (`91c296aabc26b99e201bbc8c2f9b1e84`). The served
  bundle was executed against a DOM shim: it renders all **10
  sections** (41,572 chars of HTML) with every checked scale-up
  marker present — four-model scorecard, 0.694 verdict accuracy,
  leak-scan PASS + first-run failure history, 43.3% FSDP
  efficiency, FP8 0.000 delta, merge-cost finding, 112× prefix
  TTFT, SIMULATED traffic labels, final cost table, HF Hub gap.
  Dashboard v2 is live.

## 5 — Phase 8b addendum (2026-12-05): HF Hub publishing COMPLETE

Mani created his Hugging Face account and connected it (account
`Mandy8639`, write-role token, held in the `custom.huggingface`
connector — the credential itself never entered this repo or any
file). §3's blocker is resolved and everything §3 listed is now
published, public, under his namespace:

| Repo | URL | Contents |
|---|---|---|
| `Mandy8639/qwen3-8b-qlora-v1` (model) | https://huggingface.co/Mandy8639/qwen3-8b-qlora-v1 | `adapter_model.safetensors` (87,361,592 B) + adapter/tokenizer configs + `SHA256SUMS` + model card |
| `Mandy8639/qwen3-32b-qlora-v1` (model) | https://huggingface.co/Mandy8639/qwen3-32b-qlora-v1 | `adapter_model.safetensors` (268,557,056 B) + adapter/tokenizer configs + `SHA256SUMS` + model card |
| `Mandy8639/tune-and-serve-sft-v2` (dataset) | https://huggingface.co/datasets/Mandy8639/tune-and-serve-sft-v2 | `train_v2.jsonl` (14,191 records) + `dev_v2.jsonl` (809) + `leak_scan_v2_report.json` + the dataset card (as both `DATASET_V2.md` and the repo `README.md`, same bytes, so the Hub renders it as the card) |

**How.** The weights were re-fetched from the GitHub releases with
the repo's own `train/fetch_adapter.py` / `fetch_adapter_32b.py`
(both sha256-verified against the committed `SHA256SUMS` before
upload) and pushed with `huggingface_hub` through the connector
helper (`custom.huggingface/bin/publish.py`), Xet storage disabled
so uploads took the classic LFS path on huggingface.co. The two
model cards' "HF Hub: pending" lines were updated to the live URLs
(repo copies and Hub copies identical). As §3 stated, the Phase 7
merged/AWQ checkpoints and the Phase 6b FSDP adapters were NOT
published.

**Verification (public API, unauthenticated reads).**
`GET /api/models/<id>` and `GET /api/datasets/<id>` resolve for
all three repos with `private: false`, and every file list matches
the staged sets exactly (plus the Hub's automatic
`.gitattributes`). Byte-identity against the committed hashes:

- 8B adapter: Hub LFS sha256 `1ef0ba8f…ee600` = `SHA256SUMS` ✓,
  size 87,361,592 ✓
- 32B adapter: Hub LFS sha256 `271ffeb0…dc8a` = `SHA256SUMS` ✓,
  size 268,557,056 ✓
- `train_v2.jsonl`: Hub LFS sha256 `3f12a25a…71515` = the dataset
  card's hash ✓
- `dev_v2.jsonl` (stored as a regular file, no LFS record):
  downloaded from the resolve endpoint, sha256 `fbf53dfd…e31` =
  local file and card hash ✓

Phase 8b spent $0 (API only, no GPU). With this, **every phase of
the plan is complete** and the README claim map's HF row is ✅.
One known leftover: the GitHub Pages dashboard's limitations
section still carries the Phase 8a wording "HF Hub pending" —
the dashboard snapshot was not rebuilt for this status-only
change; the README and this report carry the current state.
