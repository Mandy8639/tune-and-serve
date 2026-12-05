#!/usr/bin/env python3
"""QLoRA fine-tuning entry point — tune-and-serve Phase 2.

=====================================================================
STATUS: SCAFFOLD — NOT YET RUN. No training has been executed from
this repo. Running this script in Phase 0 is impossible by design:
it refuses unless invoked with --execute-on-gpu on a machine with a
CUDA GPU, and even then the training body lands in Phase 2.
=====================================================================

What it WILL do in Phase 2 (per plan §3):
  1. Load train/configs/qwen3_8b_qlora.yaml; verify the dataset file
     hashes against the config before touching the GPU.
  2. Load Qwen/Qwen3-8B in 4-bit (bitsandbytes NF4), attach the LoRA
     adapter (PEFT), and train with TRL SFTTrainer on
     dataset/train.jsonl (meta stripped), evaluating on dev.jsonl.
  3. Save the adapter + an environment manifest (GPU model, driver,
     library versions) next to the run output, for the repo cost log.

Usage (Phase 2, on the rented GPU box):
  python3 train/train_qlora.py --config train/configs/qwen3_8b_qlora.yaml \
      --execute-on-gpu
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyYAML is required to read the training config") from exc
    return yaml.safe_load(path.read_text())


def verify_dataset_hashes(config: dict) -> list[str]:
    """Return a list of hash problems (empty == dataset intact)."""
    problems = []
    for key, file_key, hash_key in (
        ("train", "train_file", "train_sha256"),
        ("dev", "dev_file", "dev_sha256"),
    ):
        rel = config["data"][file_key]
        expected = config["data"][hash_key]
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if actual != expected:
            problems.append(f"{key}: {rel} sha256 {actual} != config {expected}")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "configs" / "qwen3_8b_qlora.yaml"))
    parser.add_argument("--execute-on-gpu", action="store_true",
                        help="Phase 2 only: actually run training (needs CUDA).")
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    problems = verify_dataset_hashes(config)
    if problems:
        for p in problems:
            print("DATASET HASH MISMATCH:", p)
        return 1
    print("config OK; dataset hashes match the Phase 0 freeze.")

    if not args.execute_on_gpu:
        print("DRY RUN: training not executed (no --execute-on-gpu). "
              "Phase 0 scaffold — no training run is claimed.")
        return 0

    # Phase 2 implementation lands here: CUDA check, model load,
    # SFTTrainer run, adapter save, environment manifest.
    raise NotImplementedError(
        "Phase 2 training body not implemented yet — this is a Phase 0 "
        "scaffold. No training run has happened."
    )


if __name__ == "__main__":
    sys.exit(main())
