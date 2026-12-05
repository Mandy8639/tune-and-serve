# Attribution — inherited eval contract

The frozen evaluation contract in this directory and in `eval/` is copied
**byte-for-byte** from Manideep Gouraram's earlier projects, per the build
plan (§1: "copy with attribution"):

| File here | Source | Source repo |
|---|---|---|
| `data/corpus.json` | `data/corpus.json` | `Mandy8639/swapproof` |
| `data/eval_set.json` | `data/eval_set.json` | `Mandy8639/swapproof` |
| `data/corpus_hash.txt` | `data/corpus_hash.txt` | `Mandy8639/swapproof` |
| `eval/score.py` | `src/swapproof/score.py` | `Mandy8639/swapproof` |
| `eval/answers/*.json` | `answers/*.json` | `Mandy8639/swapproof` |
| `eval/models.json` | `models.json` | `Mandy8639/swapproof` |
| `results/published_swapproof_scorecard.json` | `results/scorecard.json` | `Mandy8639/swapproof` |

The same contract also lives in `Mandy8639/own-your-intelligence`
(`data/`, `src/oyi/score.py` — an identical copy of the scorer), whose
`finetune/` folder pioneered the template + gold-label SFT dataset method
that `dataset/build_dataset.py` in this repo scales up.

Integrity: `data/corpus.json` sha256
`f5f52836663992df5436a41a62ca04d971d41d080e2fb4e1910de915b9c270a9` equals the
frozen `data/corpus_hash.txt` from the source repo. `data/sha256s.txt`
records the sha256 of the copied corpus, eval set, and scorer at copy time.

Honesty note inherited with the contract: the five answer files in
`eval/answers/` are outputs of **deterministic rule-based simulators**, not
live model runs (see the source repos' READMEs). In this repo they serve
exactly one purpose: proving the inherited scorer reproduces the published
scorecard bit-for-bit before any real model is ever run. No number from
those files is a claim about Qwen3-8B or any real model.
