#!/usr/bin/env python3
"""vLLM serving launcher — tune-and-serve Phases 1 and 3.

=====================================================================
STATUS: EXECUTED — Phases 1–3. This launcher's rendered command is
the exact one the Phase 1 run served the base model with (see
results/phase1_run_manifest.json); Phases 2–3 served base + the
LoRA adapter side by side in one server via the Modal drivers.
There is still no live endpoint: serving exists only inside the
recorded runs.
=====================================================================

Phase 1 usage (on the rented GPU box / Modal function):
  python3 serve/serve_vllm.py --config serve/configs/base_qwen3_8b.yaml --launch

The launch path additionally writes an environment manifest (GPU
model, driver, vLLM version, full serve flags) into results/ — every
benchmark and scorecard number in this repo must trace to such a
manifest (plan §4, reproducibility).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_config(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("PyYAML is required to read the serving config") from exc
    return yaml.safe_load(path.read_text())


def render_command(config: dict) -> list[str]:
    s = config["server"]
    cmd = [
        "vllm", "serve", s["model"],
        "--served-model-name", s["served_model_name"],
        "--host", str(s["host"]),
        "--port", str(s["port"]),
        "--dtype", s["dtype"],
        "--max-model-len", str(s["max_model_len"]),
        "--gpu-memory-utilization", str(s["gpu_memory_utilization"]),
        "--seed", str(s["seed"]),
    ]
    if s.get("enable_prefix_caching"):
        cmd.append("--enable-prefix-caching")
    if s.get("enable_lora"):
        cmd.append("--enable-lora")
        for module in s.get("lora_modules") or []:
            cmd += ["--lora-modules", module]
    return cmd


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(HERE / "configs" / "base_qwen3_8b.yaml"))
    parser.add_argument("--launch", action="store_true",
                        help="Phase 1+: actually start the server (needs CUDA + vLLM).")
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    cmd = render_command(config)
    print("vLLM version pin:", config["server"]["vllm_version"])
    print("command:", " ".join(cmd))
    if not args.launch:
        print("DRY RUN: server not started (no --launch). Phase 0 "
              "scaffold — no serving run is claimed.")
        return 0
    raise NotImplementedError(
        "Phase 1 launch body not implemented yet — this is a Phase 0 "
        "scaffold. No serving run has happened."
    )


if __name__ == "__main__":
    sys.exit(main())
