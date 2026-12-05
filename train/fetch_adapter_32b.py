#!/usr/bin/env python3
"""Fetch the published Phase 6 adapter from the GitHub release.

The adapter weights (257 MB) ship as a release asset, not a git
blob (see train/published/qwen3-32b-qlora-v1/README.md). This
script downloads adapter_model.safetensors from the
`phase6-adapter-v1` release, verifies its sha256 against
train/published/qwen3-32b-qlora-v1/SHA256SUMS, and assembles the
complete adapter directory at train/adapters/qwen3-32b-qlora-v1/
(weights + the committed config/tokenizer files), ready for
vLLM --lora-modules or PEFT loading.

Usage:  python3 train/fetch_adapter_32b.py [--dest DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RELEASE_URL = ("https://github.com/Mandy8639/tune-and-serve/releases/"
               "download/phase6-adapter-v1/adapter_model.safetensors")
PUBLISHED = HERE / "published" / "qwen3-32b-qlora-v1"
DEFAULT_DEST = HERE / "adapters" / "qwen3-32b-qlora-v1"


def expected_sha256() -> str:
    for line in (PUBLISHED / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        if name.strip() == "adapter_model.safetensors":
            return digest
    raise SystemExit("adapter_model.safetensors not in SHA256SUMS")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", default=str(DEFAULT_DEST))
    args = parser.parse_args(argv)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    weights = dest / "adapter_model.safetensors"
    if not weights.exists():
        print(f"downloading {RELEASE_URL}")
        urllib.request.urlretrieve(RELEASE_URL, weights)
    digest = hashlib.sha256(weights.read_bytes()).hexdigest()
    expected = expected_sha256()
    if digest != expected:
        raise SystemExit(f"sha256 mismatch: got {digest}, "
                         f"expected {expected} — refusing to use it")
    for name in ("adapter_config.json", "tokenizer_config.json",
                 "special_tokens_map.json"):
        shutil.copy(PUBLISHED / name, dest / name)
    print(f"adapter ready at {dest} (sha256 verified: {digest[:12]}…)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
