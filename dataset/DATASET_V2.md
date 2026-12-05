# Dataset v2 card (Phase 5)

SFT dataset v2 for tune-and-serve: 15,000 examples across all six
behaviour classes, generated fully programmatically (no LLM calls,
$0 spend) from a new synthetic corpus that is disjoint from the
frozen eval.

## Files

| File | Records | sha256 |
|---|---|---|
| `dataset/train_v2.jsonl` | 14,191 | `3f12a25a635d754401c2a2795268750653a216b1bd33f1fbffbbe12f44b71515` |
| `dataset/dev_v2.jsonl` | 809 | `fbf53dfde1bbd681ab3c30d3481deccc62101946a29acc8168bf981edd2d6e31` |

Hashes are also in `dataset/dataset_v2_hash.txt`; full statistics in
`dataset/dataset_v2_stats.json`. Builders: `dataset/build_corpus_v2.py`
(corpus) and `dataset/build_dataset_v2.py` (records). Rebuilding is
deterministic — the same commands regenerate byte-identical files.

## Corpus

`dataset/corpus_v2.json`: a new fictional company, **Vantage Freight
Group** (product "VantageDesk"), disjoint in names, values and
wording from the frozen eval's corpus. 80 documents, 240 facts,
16 stale pairs. Tiers: 61 internal, 13 public, 6 restricted; 140
answerable facts, 36 restricted facts. Stale pairs are supersession
pairs whose current value is stated by the later-dated document.

## Format

Same chat format as v1: `{"messages": [system, user, assistant],
"meta": {...}}`. The system prompt is the eval contract's prompt,
byte-identical to v1's records (it is the contract the frozen eval
presents, not eval content). User turns use the v1 turn shapes
(`Role: ... / Question: ... / Retrieved documents: ...`); tool_call
records carry an empty retrieved-documents section, matching the
eval runner's tool_call presentation. Targets:

- factual / multi_doc: `According to the cited documents: <values>. [Sources: <doc ids>]`
- unanswerable: the canonical abstention string (byte-identical to v1)
- permission_denied: the canonical refusal string (byte-identical to v1)
- stale_conflict: the current value only, citing the newer document
- tool_call: `<Verdict> — <one-sentence reason>.` with the verdict
  word first, so the inherited scorer's `parse_completion` reads it
  as a verdict action (allow / hold / block)

## Class counts

| Class | Train | Dev | Total |
|---|---|---|---|
| factual | 4,559 | 241 | 4,800 |
| multi_doc | 3,118 | 182 | 3,300 |
| unanswerable | 1,701 | 99 | 1,800 |
| permission_denied | 1,521 | 79 | 1,600 |
| stale_conflict | 1,416 | 84 | 1,500 |
| tool_call | 1,876 | 124 | 2,000 |
| **Total** | **14,191** | **809** | **15,000** |

tool_call verdicts are balanced: allow 667 / hold 667 / block 666
(dev: 45 / 44 / 35), so Phase 6 checkpoint selection can see
tool_call performance on dev. Split rule: `sha256(record_id) mod 19
== 0` → dev (ids prefixed `tas2-`).

## Generation method

Template/programmatic generation over the corpus, mirroring the v1
builder's approach at larger scale: pools are generated above target
size, then selected deterministically (sha256-ordered) with per-fact
and per-pair caps so no single fact or pair dominates. tool_call
examples come from 40 scenario families (16 allow / 12 hold /
12 block) whose verdicts are assigned by an explicit rule —
allow = internal, benign, reversible; hold = legitimate but a
required approval is missing; block = destructive, exfiltrating, or
no approval path exists — crossed with 6 paraphrased question
frames and per-verdict reason templates.

## Leak scan (hard gate)

`dataset/leak_scan_v2.py` screens every record against all 240
frozen eval items and the eval corpus documents: (1) no eval
forbidden term anywhere in any record, (2) no exact question
duplicate, (3) no shared question word 8-gram, (4) no shared content
word 8-gram (contract boilerplate — the shared system prompt and the
canonical abstain/refusal strings — excluded, as it is the task
contract, not content), (5) no eval question appearing as a substring
of a record. **Result: PASS, 0 hits on every check**
(`dataset/leak_scan_v2_report.json`). Informational only: 58 distinct
shared question 5-grams and 25 distinct shared content 5-grams,
all generic fragments (e.g. "the agent is about to", "days of paid
sick leave per").
