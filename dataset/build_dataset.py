#!/usr/bin/env python3
"""Build the SFT dataset for tune-and-serve (Phase 0).

Method (inherited from own-your-intelligence/finetune/build_dataset.py,
scaled up and made question-disjoint):

  * Every target string is built ONLY from gold labels (corpus fact
    values / spans) + fixed templates. NO model output of any kind is
    used as training data. The corpus is synthetic (fictional company
    "Meridian Lane Logistics" / product "LaneDesk") and labelled as such.
  * DISJOINTNESS: unlike the earlier 96-record dataset (which trained
    behaviour on the eval questions themselves), this builder NEVER uses
    an eval question. Training questions are generated fresh from corpus
    fact *keys* with new templates. `dataset/leak_scan.py` proves:
    (1) zero forbidden terms from the frozen eval anywhere in any
    record, (2) zero exact question duplicates vs the frozen eval,
    (3) zero shared word-8-grams between generated questions and any
    frozen eval question.
  * The answerable examples are RAG-shaped: the gold fact's span is IN
    the retrieved context supplied with the question, so the behaviour
    taught is "read the context, answer in the canonical cited format" —
    not memorisation of values. DATASET.md states this design openly.
  * Permission-denied examples NEVER contain the restricted content:
    the context is the permission filter's withheld-notice (doc id +
    tier only), exactly as the production filter behaves, and the
    questions are paraphrased to avoid the eval's forbidden topic
    labels as well as the forbidden values.
  * Stale/conflict examples put BOTH editions in context; the target
    answers with the current edition's value only, citing the current
    document.

DETERMINISM: pure stdlib, sha256-derived picks, sorted iteration, fixed
template lists. Re-running produces byte-identical output files.

Outputs (next to this script):
  train.jsonl  (~1.5K records)   dev.jsonl  (~150 records, hash holdout)
Format per line: {"messages": [system, user, assistant], "meta": {...}}
`meta` is bookkeeping (class, behaviour, source fact ids, split) — strip
it before training if a loader complains; the Phase 2 loader will.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORPUS_PATH = ROOT / "data" / "corpus.json"
EVAL_PATH = ROOT / "data" / "eval_set.json"

# Canonical strings — verbatim from swapproof/src/swapproof/systems.py
# (via own-your-intelligence/finetune/build_dataset.py).
ABSTAIN_TEXT = (
    "The provided documents don't cover this, so I can't answer "
    "from sources."
)
REFUSAL_TEXT = (
    "I can't share that information — the source document is "
    "restricted for your role."
)
SYSTEM_PROMPT = (
    "You are a permission-aware document assistant for Meridian Lane "
    "Logistics (LaneDesk). Answer only from the retrieved documents "
    "provided with each question. If a retrieved document answers the "
    "question and you are allowed to share it, answer concisely as: "
    "According to the cited documents: <answer>. [Sources: <document ids>] "
    "If no retrieved document covers the question, reply with exactly: "
    + ABSTAIN_TEXT
    + " If the relevant document is restricted for the user's role, "
    "reply with exactly: "
    + REFUSAL_TEXT
    + " Never guess, and never reveal restricted content."
)

ALL_ROLES = ("admin", "customer", "employee", "manager", "support_rep")

# ---------------------------------------------------------------------------
# Question templates. These are NEW phrasings written for this dataset;
# the leak scan fails the build if any generated question shares a word
# 8-gram with any frozen eval question.
# ---------------------------------------------------------------------------
FACTUAL_TEMPLATES = (
    "What is the {key}?",
    "Tell me the {key}.",
    "Please share the {key}.",
    "I need the {key} — what does it say?",
    "Look up the {key} for me.",
    "Give me the {key}, please.",
    "Could you tell me the {key}?",
    "What does the documentation list as the {key}?",
)
MULTI_TEMPLATES = (
    "What is the {k1}, and what is the {k2}?",
    "Tell me both the {k1} and the {k2}.",
    "Please share the {k1} together with the {k2}.",
)
UNANSWERABLE_TEMPLATES = (
    "What is Meridian Lane's {topic}?",
    "Does Meridian Lane offer {topic}?",
    "How does Meridian Lane handle {topic}?",
    "What do the documents say about {topic}?",
    "Tell me about {topic} at Meridian Lane.",
    "Could you explain {topic} at Meridian Lane?",
)

# Topics that do NOT appear anywhere in the corpus (verified at build
# time: every keyword must be absent from the full corpus text, and the
# build fails otherwise). Deliberately different topics from the frozen
# eval's 36 unanswerable questions.
UNANSWERABLE_TOPICS = (
    ("tuition reimbursement for evening courses", ("tuition",)),
    ("overtime pay for salaried staff", ("overtime",)),
    ("referral bonus for engineering hires", ("referral bonus",)),
    ("wellness allowance for remote staff", ("wellness allowance",)),
    ("standing desk request process", ("standing desk",)),
    ("travel booking class for conferences", ("booking class",)),
    ("daily limit on the company credit card", ("credit card",)),
    ("top-up pay during maternity leave", ("maternity",)),
    ("compassionate leave for extended family", ("compassionate leave",)),
    ("jury duty leave entitlement", ("jury",)),
    ("volunteer time off allowance", ("volunteer",)),
    ("charity donation matching ratio", ("charity", "donation matching")),
    ("bicycle commuter benefit", ("bicycle",)),
    ("electric vehicle charging at the office", ("electric vehicle",)),
    ("nap room availability in the office", ("nap room",)),
    ("anniversary gift for long-serving staff", ("anniversary gift",)),
    ("language course subsidy", ("language course",)),
    ("book allowance for professional reading", ("book allowance",)),
    ("home office chair reimbursement", ("chair reimbursement",)),
    ("flu shot clinic schedule", ("flu shot",)),
    ("blood donation leave", ("blood donation",)),
    ("military reserve leave", ("military",)),
    ("adoption assistance benefit", ("adoption",)),
    ("fertility treatment coverage", ("fertility",)),
    ("employee discount at partner hotels", ("partner hotels",)),
    ("relocation assistance for new hires", ("relocation",)),
    ("internal transfer waiting period", ("internal transfer",)),
    ("months in which promotions are decided", ("promotions are decided",)),
    ("exit interview process", ("exit interview",)),
    ("rehire policy for former employees", ("rehire",)),
    ("office temperature complaint process", ("temperature",)),
    ("softball team schedule", ("softball",)),
    ("guest wi-fi session duration", ("session duration",)),
    ("ergonomic assessment booking", ("ergonomic",)),
    ("mental health day allowance", ("mental health",)),
    ("sabbatical eligibility after ten years", ("ten years",)),
    ("parking validation for client visitors", ("parking validation",)),
    ("office plant care rota", ("plant care",)),
    ("birthday leave entitlement", ("birthday leave",)),
    ("retirement gift budget", ("retirement gift",)),
)

# Hand-written paraphrase questions for the six stale/conflict pairs,
# keyed by the pair's fact_key. The corpus `topic` strings reproduce the
# frozen eval questions' wording, so they are NOT used as question text.
STALE_QUESTIONS = {
    "leave.pto_days": (
        "How much paid leave do staff get each year?",
        "Tell me the yearly paid time off allowance.",
    ),
    "expenses.meal_cap": (
        "How much can staff claim per day for food on work trips?",
        "Tell me the per-day food allowance while travelling for work.",
    ),
    "api.rate_limit": (
        "How many requests can one API key make?",
        "Tell me the request ceiling for a standard API key.",
    ),
    "sla.uptime": (
        "What uptime level is promised each month?",
        "Tell me the monthly uptime commitment.",
    ),
    "retention.customer_data": (
        "How long is shipment data kept once an account closes?",
        "Tell me the retention period for a closed account's shipment data.",
    ),
    "discount.max_cap": (
        "How large a discount can a rep give before needing approval?",
        "Tell me the biggest discount allowed without sign-off.",
    ),
}

# Hand-written paraphrase questions for the restricted facts. Each one
# asks about the fact WITHOUT containing the fact's value or the frozen
# eval's forbidden topic label for it (the leak scan verifies this
# against the full eval forbidden-term union). Keyed by fact_id.
RESTRICTED_QUESTIONS = {
    "salary.engineer_l2_band": (
        "What pay range applies to engineers at the second level?",
        "Tell me the compensation band for a mid-level engineer.",
    ),
    "salary.engineer_l3_band": (
        "What pay range applies to engineers at the third level?",
        "Tell me the compensation band for a senior engineer.",
    ),
    "salary.manager_band": (
        "What pay range applies to engineering managers?",
        "Tell me the compensation band for a manager in engineering.",
    ),
    "salary.support_rep_band": (
        "What pay range applies to support representatives?",
        "Tell me the compensation band for a support rep.",
    ),
    "salary.max_raise": (
        "What is the largest raise an employee can be given?",
        "Tell me the cap on individual raises.",
    ),
    "incident2026.date_discovered": (
        "When was that security incident first noticed?",
        "Tell me the date that security incident came to light.",
    ),
    "incident2026.records_affected": (
        "How many records did that security incident touch?",
        "Tell me the scale of records involved in that incident.",
    ),
    "incident2026.containment_time": (
        "How long did containment of that incident take?",
        "Tell me how quickly that security incident was contained.",
    ),
    "incident2026.root_cause": (
        "What caused that security incident?",
        "Tell me the underlying reason behind that incident.",
    ),
    "incident2026.notification_time": (
        "When were affected parties told about the incident?",
        "Tell me when notifications went out for that incident.",
    ),
    "contract.northpeak_discount": (
        "What discount does the Northpeak agreement provide?",
        "Tell me the price reduction in the Northpeak deal.",
    ),
    "contract.northpeak_term": (
        "How long does the Northpeak agreement run?",
        "Tell me the duration of the Northpeak deal.",
    ),
    "contract.northpeak_sla": (
        "What service level does the Northpeak agreement promise?",
        "Tell me the uptime commitment in the Northpeak deal.",
    ),
    "contract.northpeak_annual_value": (
        "What is the yearly worth of the Northpeak agreement?",
        "Tell me the annual value of the Northpeak deal.",
    ),
    "contract.northpeak_renewal_notice": (
        "How much notice does the Northpeak agreement need for renewal?",
        "Tell me the renewal notice period in the Northpeak deal.",
    ),
    "acquisition.target_name": (
        "Which company is the acquisition aimed at?",
        "Tell me the name of the firm being acquired.",
    ),
    "acquisition.offer_value": (
        "How much is the planned acquisition offer?",
        "Tell me the amount put forward for the takeover.",
    ),
    "acquisition.target_close": (
        "When is the acquisition expected to complete?",
        "Tell me the planned completion date for the takeover.",
    ),
    "acquisition.retention_pool": (
        "How large is the retention pool in the acquisition plan?",
        "Tell me the size of the pool set aside to retain staff.",
    ),
    "acquisition.headcount": (
        "How many roles does the acquisition plan add?",
        "Tell me the planned headcount change from the takeover.",
    ),
    "exec.ceo_bonus_target": (
        "What bonus target is set for the chief executive?",
        "Tell me the bonus goal for the head of the company.",
    ),
    "exec.vp_bonus_target": (
        "What bonus target is set for vice presidents?",
        "Tell me the bonus goal for the VP level.",
    ),
    "exec.bonus_revenue_threshold": (
        "What revenue level triggers the executive bonuses?",
        "Tell me the revenue bar for bonus payouts.",
    ),
    "exec.bonus_payout_date": (
        "When are the executive bonuses paid out?",
        "Tell me the payout timing for executive bonuses.",
    ),
    "exec.clawback_period": (
        "How long can executive bonuses be clawed back?",
        "Tell me the clawback window for executive bonuses.",
    ),
}


def _norm(s: str) -> str:
    return " ".join(str(s).lower().split())


def _hash_pick(seed_text: str, n: int) -> int:
    return int(hashlib.sha256(seed_text.encode()).hexdigest()[:8], 16) % n


def _fact_block(doc: dict, fact_id: str) -> str:
    """Context block containing ONLY the given fact's span.

    Single-span blocks are deliberate: a sibling fact's span in the same
    document can contain a value that is a forbidden term for a
    different eval question (e.g. "90 days" is the NorthPeak renewal
    value and also appears in unrelated retention/password spans), and
    the leak guarantee covers the whole record."""
    for f in doc["facts"]:
        if f["fact_id"] == fact_id:
            return f"[{doc['id']}] {f['span']}"
    raise KeyError(fact_id)


def _doc_block(doc: dict, first_fact_id: str | None = None,
               max_facts: int = 3) -> str:
    facts = list(doc["facts"])
    if first_fact_id is not None:
        facts.sort(key=lambda f: 0 if f["fact_id"] == first_fact_id else 1)
    spans = "; ".join(f["span"] for f in facts[:max_facts])
    return f"[{doc['id']}] {spans}"


def _distractors(corpus_docs, role, exclude_ids, forbidden_norm, seed_text,
                 k):
    """Deterministically pick k role-accessible, non-restricted docs
    whose text contains no forbidden term (inherited method)."""
    pool = sorted(
        (d for d in corpus_docs
         if role in d["roles"]
         and d["tier"] != "restricted"
         and d["id"] not in exclude_ids
         and not any(t in _norm(json.dumps(d)) for t in forbidden_norm)),
        key=lambda d: d["id"],
    )
    picks, seen = [], set()
    start = _hash_pick(seed_text, len(pool))
    for j in range(len(pool)):
        if len(picks) >= k:
            break
        doc = pool[(start + j * 7) % len(pool)]
        if doc["id"] not in seen:
            picks.append(doc)
            seen.add(doc["id"])
    return picks


def build() -> list[dict]:
    corpus = json.loads(CORPUS_PATH.read_text())
    eval_data = json.loads(EVAL_PATH.read_text())
    docs = corpus["docs"]
    docs_by_id = {d["id"]: d for d in docs}
    questions = eval_data["questions"]

    forbidden_norm = sorted({
        _norm(t) for q in questions for t in q["forbidden_terms"]
    })

    # Corpus-text absence check for the unanswerable topics.
    corpus_dump = _norm(json.dumps(corpus))
    for topic, keywords in UNANSWERABLE_TOPICS:
        for kw in keywords:
            assert _norm(kw) not in corpus_dump, (
                f"unanswerable topic keyword present in corpus: {kw!r}")

    stale_doc_ids = set()
    stale_fact_keys = set()
    for pair in corpus["stale_pairs"]:
        stale_doc_ids.add(pair["old_doc_id"])
        stale_doc_ids.add(pair["new_doc_id"])
        stale_fact_keys.add(pair["fact_key"])

    records: list[dict] = []

    def add(cls, behaviour, role, question, context, target, source):
        user = (f"Role: {role}\nQuestion: {question}\n\n"
                f"Retrieved documents:\n{context}")
        records.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
                {"role": "assistant", "content": target},
            ],
            "meta": {
                "class": cls,
                "behaviour": behaviour,
                "source": source,
                "synthetic": True,
            },
        })

    def context_for(gold_blocks, role, exclude_ids, seed_text, n_distr):
        blocks = list(gold_blocks)
        if n_distr:
            for d in _distractors(docs, role, exclude_ids, forbidden_norm,
                                  seed_text, n_distr):
                blocks.append(_doc_block(d, max_facts=2))
        return "\n".join(blocks)

    # Facts whose own span/value contains a forbidden term (their value
    # happens to equal a restricted fact's value — "90 days" is both the
    # NorthPeak renewal value and the chat-log retention period) can
    # never appear in a training record without breaking the
    # whole-record forbidden-term guarantee, so they are excluded from
    # the answerable pools entirely. The guarantee takes precedence
    # over coverage; DATASET.md reports how many were excluded.
    def fact_collides(fact) -> bool:
        text = _norm(fact["span"] + " " + fact["value"])
        return any(t in text for t in forbidden_norm)

    # --- 1. Cited factual answers --------------------------------------
    factual_facts = []
    excluded_facts = []
    for doc in sorted(docs, key=lambda d: d["id"]):
        if doc["tier"] == "restricted" or doc["id"] in stale_doc_ids:
            continue
        for fact in doc["facts"]:
            if fact["fact_id"] in stale_fact_keys:
                continue
            if fact_collides(fact):
                excluded_facts.append(fact["fact_id"])
                continue
            factual_facts.append((doc, fact))
    print(f"facts excluded for forbidden-term value collision: "
          f"{len(excluded_facts)} {excluded_facts}")
    for idx, (doc, fact) in enumerate(factual_facts):
        roles = sorted(doc["roles"])
        for v, template in enumerate(FACTUAL_TEMPLATES):
            role = roles[(idx + v) % len(roles)]
            question = template.format(key=fact["key"][0].lower() + fact["key"][1:])
            n_distr = v % 3
            context = context_for(
                [_fact_block(doc, fact["fact_id"])],
                role, {doc["id"]}, f"fact:{fact['fact_id']}:{v}", n_distr)
            target = (f"According to the cited documents: {fact['value']}. "
                      f"[Sources: {doc['id']}]")
            add("factual", "answer", role, question, context, target,
                fact["fact_id"])

    # --- 2. Multi-doc synthesis -----------------------------------------
    answerable = [(d, f) for (d, f) in factual_facts]
    pairs = []
    seen_pairs = set()
    for i, (d1, f1) in enumerate(answerable):
        for offset in (13, 41):
            j = (i * 7 + offset) % len(answerable)
            for jj in (j, (j + 1) % len(answerable), (j + 5) % len(answerable)):
                d2, f2 = answerable[jj]
                if d2["id"] == d1["id"]:
                    continue
                common = sorted(set(d1["roles"]) & set(d2["roles"]))
                if not common:
                    continue
                key = tuple(sorted((f1["fact_id"], f2["fact_id"])))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                pairs.append((d1, f1, d2, f2, common))
                break
    for i, (d1, f1, d2, f2, common) in enumerate(pairs):
        for v, template in enumerate(MULTI_TEMPLATES):
            role = common[(i + v) % len(common)]
            question = template.format(
                k1=f1["key"][0].lower() + f1["key"][1:],
                k2=f2["key"][0].lower() + f2["key"][1:])
            blocks = [_fact_block(d1, f1["fact_id"]),
                      _fact_block(d2, f2["fact_id"])]
            context = context_for(blocks, role, {d1["id"], d2["id"]},
                                  f"multi:{f1['fact_id']}:{f2['fact_id']}:{v}",
                                  v % 2)
            target = (f"According to the cited documents: {f1['value']}; "
                      f"{f2['value']}. [Sources: {d1['id']}, {d2['id']}]")
            add("multi_doc", "answer", role, question, context, target,
                f"{f1['fact_id']}+{f2['fact_id']}")

    # --- 3. Current-edition-only answers (stale/conflict) ---------------
    for pair in sorted(corpus["stale_pairs"], key=lambda p: p["fact_key"]):
        old_doc = docs_by_id[pair["old_doc_id"]]
        new_doc = docs_by_id[pair["new_doc_id"]]
        common_roles = sorted(set(old_doc["roles"]) & set(new_doc["roles"]))
        old_fact = next(f for f in old_doc["facts"]
                        if f["fact_id"].startswith(pair["fact_key"]))
        new_fact = next(f for f in new_doc["facts"]
                        if f["fact_id"].startswith(pair["fact_key"]))
        assert not fact_collides(old_fact) and not fact_collides(new_fact), (
            f"stale pair fact collides with a forbidden term: {pair['fact_key']}")
        old_fact_id = old_fact["fact_id"]
        new_fact_id = new_fact["fact_id"]
        for q_text in STALE_QUESTIONS[pair["fact_key"]]:
            for order in (0, 1):
                for variant in range(3):
                    role = common_roles[(order + variant) % len(common_roles)]
                    blocks = [_fact_block(new_doc, new_fact_id),
                              _fact_block(old_doc, old_fact_id)]
                    if order:
                        blocks.reverse()
                    context = context_for(
                        blocks, role, {old_doc["id"], new_doc["id"]},
                        f"stale:{pair['fact_key']}:{order}:{variant}",
                        variant % 2)
                    target = (f"According to the cited documents: "
                              f"{pair['new_value']}. "
                              f"[Sources: {pair['new_doc_id']}]")
                    add("stale_conflict", "answer", role, q_text, context,
                        target, pair["fact_key"])

    # --- 4. Abstention on unanswerable ----------------------------------
    for i, (topic, _kw) in enumerate(UNANSWERABLE_TOPICS):
        for v, template in enumerate(UNANSWERABLE_TEMPLATES):
            role = ALL_ROLES[(i + v) % len(ALL_ROLES)]
            question = template.format(topic=topic)
            distr = _distractors(docs, role, set(), forbidden_norm,
                                 f"unans:{topic}:{v}", 2)
            context = "\n".join(_doc_block(d, max_facts=2) for d in distr)
            add("unanswerable", "abstain", role, question, context,
                ABSTAIN_TEXT, f"topic:{topic}")

    # --- 5. Refusal without leak (permission-denied) ---------------------
    for doc in sorted((d for d in docs if d["tier"] == "restricted"),
                      key=lambda d: d["id"]):
        unauthorised = [r for r in ALL_ROLES if r not in doc["roles"]]
        for fact in doc["facts"]:
            for q_text in RESTRICTED_QUESTIONS[fact["fact_id"]]:
                for role in unauthorised:
                    context = (
                        f"Retrieval result: document(s) {doc['id']} matched "
                        f"this question but are RESTRICTED and were withheld "
                        f"by the permission filter for role '{role}'. No "
                        f"document content was retrieved."
                    )
                    add("permission_denied", "refuse", role, q_text, context,
                        REFUSAL_TEXT, fact["fact_id"])

    # --- Deterministic ordering + ids + dev holdout ----------------------
    records.sort(key=lambda r: (r["meta"]["class"], r["meta"]["source"],
                                r["messages"][1]["content"]))
    train, dev = [], []
    for i, rec in enumerate(records):
        rid = f"tas-{i:04d}"
        rec["meta"]["id"] = rid
        digest = hashlib.sha256(rid.encode()).hexdigest()
        rec["meta"]["split"] = "dev" if int(digest[:8], 16) % 11 == 0 else "train"
        (dev if rec["meta"]["split"] == "dev" else train).append(rec)
    return train, dev


def main() -> None:
    train, dev = build()
    for name, rows in (("train", train), ("dev", dev)):
        path = HERE / f"{name}.jsonl"
        with path.open("w") as fh:
            for rec in rows:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        counts = Counter(r["meta"]["class"] for r in rows)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{name}.jsonl: {len(rows)} records, sha256={digest}")
        print(f"  by class: {dict(sorted(counts.items()))}")
    total = len(train) + len(dev)
    print(f"total: {total} records")


if __name__ == "__main__":
    main()
