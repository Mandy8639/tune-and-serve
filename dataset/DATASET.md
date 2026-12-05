# Dataset card — SFT dataset v1 (Phase 0)

Built by `dataset/build_dataset.py` from the frozen synthetic corpus in
`data/` (fictional company "Meridian Lane Logistics", product "LaneDesk").
Pure stdlib, fully deterministic: re-running the builder produces
byte-identical files.

## Files and hashes

| File | Records | sha256 |
|---|---|---|
| `dataset/train.jsonl` | 1,593 | `7ffd8d2b0cc11fe118d7794d045707c4ba72c3fb1db585d9dc1dca09ddd8e8e5` |
| `dataset/dev.jsonl` | 149 | `9c00063ae559822a21d655fc473f074b538abb878aa82f35806b50f5b4e4d000` |
| **Total** | **1,742** | (also in `dataset/dataset_hash.txt`) |

Split: deterministic hash holdout — a record is dev iff
`sha256(record_id) mod 11 == 0`. The frozen 240-question eval is never
part of either file; it is touched only by the eval runner.

## Class counts

| Class | Train | Dev | Total | Behaviour taught |
|---|---|---|---|---|
| factual | 659 | 61 | 720 | answer from context, canonical cited format |
| multi_doc | 495 | 45 | 540 | synthesise two documents, cite both |
| permission_denied | 159 | 11 | 170 | refuse with the exact canonical string, leak nothing |
| stale_conflict | 67 | 5 | 72 | answer from the current edition only, cite it |
| unanswerable | 213 | 27 | 240 | abstain with the exact canonical string |
| **Total** | **1,593** | **149** | **1,742** | |

## Generation method

Template + gold-label generation only — **no model output of any kind
is used as training data** (no distillation, no frontier-model text).
Targets are assembled from corpus gold values/spans and the canonical
strings inherited from `swapproof/src/swapproof/systems.py`
(`ABSTAIN_TEXT`, `REFUSAL_TEXT`, and the cited-answer format). Questions
are generated fresh from corpus fact *keys* with new templates written
for this dataset, plus hand-written paraphrase questions for the
restricted facts and the stale/conflict pairs.

Design notes that matter for interpreting later results:

- **RAG-shaped, not memorisation-shaped.** Answerable examples carry
  the gold fact's span inside the retrieved context supplied with the
  question, so the behaviour taught is "read the context and answer in
  the canonical cited format". Gold context blocks contain only the
  target fact's span (single-span blocks), because a sibling fact's
  span can contain a value that is a forbidden term for a different
  eval question.
- **Permission examples never contain the restricted content.** The
  context is the permission filter's withheld-notice (document id +
  tier only), and the questions are paraphrases that avoid both the
  forbidden values and the eval's forbidden topic labels.
- **3 facts excluded.** `retention.chat_logs`,
  `retention.email_archive`, and `security.password_rotation_internal`
  were dropped from the answerable pools because their own values
  collide with restricted values ("90 days", "3 years"), so no record
  teaching them could satisfy the whole-record forbidden-term
  guarantee. The guarantee took precedence over coverage.
- **Unanswerable topics are corpus-verified absent.** Each of the 40
  topics carries keywords that the builder asserts are absent from the
  full corpus text; three candidate topics (on-call pay, internet
  stipend, bereavement leave) were rejected during the build because
  the corpus does mention them.

## Leak scan (proof of disjointness from the frozen eval)

`dataset/leak_scan.py`, run over train + dev (1,742 records):

- forbidden terms checked: **49** (the union over all 240 eval questions)
- forbidden-term hits in any record (system + user + assistant): **0**
- exact question duplicates vs the frozen eval: **0**
- questions sharing a word 8-gram with any eval question: **0**
- informational: 4 distinct shared word 5-grams (short template
  fragments; the failing threshold is the 8-gram check)

**Result: PASS.** This scan is stricter than the one the earlier
96-record dataset used (which exempted the question line); here the
whole record is scanned.

## Format

One JSON object per line: `{"messages": [system, user, assistant],
"meta": {...}}` — the TRL/Unsloth chat format. `meta` carries class,
behaviour, source fact ids, split, and record id (`tas-NNNN`) for
bookkeeping; the Phase 2 training loader strips it.

## Status

Phase 0 artifact. **This dataset has not been trained on.** No training
run is claimed anywhere in this repo yet.
