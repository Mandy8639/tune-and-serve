#!/usr/bin/env python3
"""Phase 3 driver: benchmark matrix for base vs tuned on Modal.

=====================================================================
STATUS: Phase 3 — executed Dec 5, 2026 (see PHASE3_REPORT.md).
=====================================================================

One GPU function (``bench_matrix``) does the whole phase:

  1. Build the two prompt profiles in-container: short = the first
     96 frozen-eval prompts (the Phase 1 prompt shape); long = the
     first 64 eval questions over a whole-corpus context stuffed to
     ~4,400 tokens with the model's real tokenizer counting
     (bench/load_harness.long_context_prompts). Prompt-token stats
     for both profiles are measured with that tokenizer and recorded
     in the manifest. These are serving workloads — completions are
     never scored (the frozen eval already graded quality in
     Phases 1–2).
  2. Start ONE vLLM server (serve/configs/tuned_qwen3_8b.yaml —
     bf16, max_model_len 8192, gpu_memory_utilization 0.90, prefix
     caching OFF, --enable-lora) serving qwen3-8b-base and
     qwen3-8b-tuned (the Phase 2 adapter qwen3-8b-qlora-v1 from the
     volume) side by side, exactly as Phase 2's frozen-eval run did.
     The client is co-located on localhost, as in Phases 1–2.
  3. Run the 20 cells of load_harness.phase3_cells() (2 models x
     2 profiles x concurrency 1/4/8/16/32; 96 requests per short
     cell, 64 per long cell; max_tokens 256, temperature 0, seed
     42), writing each cell's raw log into the volume
     (phase3_out/cells/<cell>.json) and committing after every cell
     so partial progress survives a dead container.
  4. Write phase3_out/result.json (environment manifest, timings,
     per-cell summaries, GPU-seconds) and return a status string.

Execution follows the Phase 2 lesson: this app is DEPLOYED and the
function is spawned (bench/modal_call.py), so no local client
connection's lifetime can kill the run; bench/pull_results.py
collects the artifacts from the volume afterwards. GPU functions
return only a status string; exceptions are captured to
phase3_out/error.json with a traceback.

Run:
  .venv/bin/modal deploy bench/modal_phase3.py
  .venv/bin/python bench/modal_call.py
  .venv/bin/python bench/pull_results.py
Stop everything afterwards:  .venv/bin/modal app stop tune-and-serve-phase3
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

APP_NAME = "tune-and-serve-phase3"
VOLUME_NAME = "tune-and-serve-hf-cache"
HF_CACHE = "/hf-cache"
MODEL_ID = "Qwen/Qwen3-8B"
BASE_NAME = "qwen3-8b-base"
TUNED_NAME = "qwen3-8b-tuned"
ADAPTER_VOLUME_PATH = "phase2_out/full-v1/adapter"
# Modal's published L4 rate, plan §8 (checked Dec 4, 2026): $0.000206/s.
MODAL_L4_USD_PER_SEC = 0.000206

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", "pyyaml~=6.0")
    .add_local_dir(str(ROOT / "data"), "/repo/data")
    .add_local_dir(str(ROOT / "eval"), "/repo/eval",
                   ignore=["__pycache__", "__pycache__/**"])
    .add_local_dir(str(ROOT / "bench"), "/repo/bench",
                   ignore=["__pycache__", "__pycache__/**"])
    .add_local_dir(str(ROOT / "serve"), "/repo/serve",
                   ignore=["__pycache__", "__pycache__/**"])
)

app = modal.App(APP_NAME)


def _out_dir() -> Path:
    return Path(HF_CACHE) / "phase3_out"


def _fail(exc_text: str) -> str:
    try:
        out = _out_dir()
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.json").write_text(json.dumps({"traceback": exc_text}))
        volume.commit()
    except Exception:
        pass
    return "error"


# ---------------------------------------------------------------------
# Serving helpers (in-container; mirrored from train/modal_phase2.py)
# ---------------------------------------------------------------------

def _serve_cmd(adapter_dir: Path) -> list[str]:
    import shutil
    import sys
    sys.path.insert(0, "/repo/serve")
    import serve_vllm
    config = serve_vllm.load_config(
        Path("/repo/serve/configs/tuned_qwen3_8b.yaml"))
    config["server"]["lora_modules"] = [f"{TUNED_NAME}={adapter_dir}"]
    cmd = serve_vllm.render_command(config)
    cmd[0] = shutil.which("vllm") or "vllm"
    return cmd


def _start_server(cmd: list[str]):
    """Start vLLM, health-poll, return (proc, log_path)."""
    import subprocess
    import urllib.request
    env = dict(os.environ, HF_HOME=HF_CACHE, VLLM_LOGGING_LEVEL="INFO")
    log_path = "/tmp/vllm_server.log"
    log_file = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=os.setsid)
    deadline = time.time() + 900
    started = time.time()
    last_print = 0.0
    while True:
        if proc.poll() is not None:
            log_file.flush()
            tail = Path(log_path).read_text(errors="replace")[-4000:]
            raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/health",
                                        timeout=5) as resp:
                if resp.status == 200:
                    return proc, log_path
        except Exception:
            if time.time() > deadline:
                raise RuntimeError("vLLM did not become healthy in 900s")
            if time.time() - last_print > 30:
                print(f"…waiting for vLLM health "
                      f"({time.time() - started:.0f}s)", flush=True)
                last_print = time.time()
            time.sleep(5)


def _stop_server(proc, log_path: str) -> str:
    import signal
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=30)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    return Path(log_path).read_text(errors="replace")[-2000:]


def _gpu_mem_mib() -> int:
    import subprocess
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip()
    return int(out.splitlines()[0])


def _chat_token_count(tokenizer, messages) -> int:
    """Token length of one chat prompt, across transformers versions.

    transformers 4.x returns a list of ids from
    apply_chat_template(tokenize=True); the v5 line resolved by
    vLLM 0.34.0 returns a BatchEncoding (len() == number of keys —
    the first Phase 3 attempt recorded a bogus uniform "2" for
    every prompt before this normaliser existed; see
    PHASE3_REPORT.md). Handle list / BatchEncoding / batched shapes.
    """
    ids = tokenizer.apply_chat_template(messages, tokenize=True)
    if hasattr(ids, "keys"):  # BatchEncoding / dict
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return len(ids)


def _env_manifest() -> dict:
    import subprocess
    def sh(cmd):
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    import torch
    import vllm
    return {
        "gpu": sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                   "--format=csv,noheader"]),
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "model": MODEL_ID,
        "provider": "Modal",
        "gpu_requested": "L4",
    }


# ---------------------------------------------------------------------
# The benchmark matrix run
# ---------------------------------------------------------------------

@app.function(image=gpu_image, gpu="L4",
              volumes={HF_CACHE: volume}, timeout=3600)
def bench_matrix() -> str:
    """Serve base + tuned in one vLLM server; run all 20 cells."""
    import sys
    import traceback

    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        for sub in ("eval", "bench", "serve"):
            sys.path.insert(0, f"/repo/{sub}")
        import load_harness

        adapter_dir = Path(HF_CACHE) / ADAPTER_VOLUME_PATH
        if not (adapter_dir / "adapter_config.json").exists():
            raise RuntimeError(
                f"Phase 2 adapter not found at {adapter_dir} — "
                "Phase 3 benchmarks the tuned model, so it cannot run "
                "without it.")

        # --- prompt profiles, measured with the real tokenizer -----
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text))

        prompts_by_profile = {
            "short": load_harness.eval_prompts(
                load_harness.PHASE3_REQUESTS["short"]),
            "long": load_harness.long_context_prompts(
                load_harness.PHASE3_REQUESTS["long"],
                target_tokens=load_harness.PHASE3_LONG_TARGET_TOKENS,
                count_tokens=count_tokens),
        }
        prompt_stats = {}
        for profile, prompts in prompts_by_profile.items():
            counts = [_chat_token_count(tokenizer, p) for p in prompts]
            prompt_stats[profile] = {
                "n_prompts": len(prompts),
                "prompt_tokens_mean": round(sum(counts) / len(counts), 1),
                "prompt_tokens_min": min(counts),
                "prompt_tokens_max": max(counts),
            }
        print(f"prompt profiles: {prompt_stats}", flush=True)

        # --- one server, both models --------------------------------
        manifest = _env_manifest()
        cmd = _serve_cmd(adapter_dir)
        manifest["serve_command"] = " ".join(cmd)
        manifest["adapter"] = {
            "name": "qwen3-8b-qlora-v1",
            "volume_path": ADAPTER_VOLUME_PATH,
            "served_as": TUNED_NAME,
            "mode": "LoRA module served alongside the base model "
                    "(--enable-lora); weights NOT merged",
        }
        manifest["generation"] = {
            "temperature": 0.0, "seed": 42, "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
            "note": "Identical generation settings for every cell; "
                    "completions are a serving workload, never scored.",
        }
        manifest["prompt_profiles"] = prompt_stats
        timings = {}
        t_server = time.time()
        proc, log_path = _start_server(cmd)
        timings["server_start_s"] = round(time.time() - t_server, 1)
        manifest["gpu_memory_used_mib_after_start"] = _gpu_mem_mib()
        cells = {}
        try:
            # Warmup: two short requests per model, discarded — the
            # matrix never reports a cold first request as a cell.
            for name in (BASE_NAME, TUNED_NAME):
                load_harness.run_load("http://127.0.0.1:8000", name,
                                      prompts_by_profile["short"][:2], 1)
            timings["warmup_s"] = round(time.time() - t_server
                                        - timings["server_start_s"], 1)

            out_cells = _out_dir() / "cells"
            out_cells.mkdir(parents=True, exist_ok=True)
            t_cells = time.time()
            for cell in load_harness.phase3_cells():
                print(f"starting {cell['cell']} "
                      f"({cell['n_requests']} requests, concurrency "
                      f"{cell['concurrency']})", flush=True)
                t_cell = time.time()
                records, summary = load_harness.run_load(
                    "http://127.0.0.1:8000", cell["served_model_name"],
                    prompts_by_profile[cell["profile"]],
                    cell["concurrency"])
                print(f"…{cell['cell']} generation took "
                      f"{time.time() - t_cell:.1f}s", flush=True)
                payload = dict(cell)
                payload.update({
                    "label": "Phase 3 matrix cell — see PHASE3_REPORT.md",
                    "environment_manifest": "results/phase3_run_manifest.json",
                    "summary": summary,
                    "records": records,
                })
                (out_cells / f"{cell['cell']}.json").write_text(
                    json.dumps(payload, indent=1, sort_keys=True) + "\n")
                volume.commit()
                cells[cell["cell"]] = summary
                print(f"{cell['cell']}: "
                      f"ttft_p50={summary['ttft_p50_ms']:.0f}ms "
                      f"ttft_p95={summary['ttft_p95_ms']:.0f}ms "
                      f"tpot={summary['tpot_ms']:.1f}ms "
                      f"out_tok/s={summary['output_tokens_per_sec']:.1f} "
                      f"req/s={summary['requests_per_sec']:.2f} "
                      f"errors={summary['n_errors']}", flush=True)
            timings["cells_s"] = round(time.time() - t_cells, 1)
            manifest["gpu_memory_used_mib_after_cells"] = _gpu_mem_mib()
        finally:
            server_log_tail = _stop_server(proc, log_path)
        manifest["server_log_tail"] = server_log_tail
        timings["total_container_s"] = round(time.time() - t0, 1)
        result = {
            "manifest": manifest,
            "timings": timings,
            "cells": cells,
            "gpu_function_s": round(time.time() - t0, 1),
        }
        out = _out_dir()
        (out / "result.json").write_text(
            json.dumps(result, indent=1, sort_keys=True) + "\n")
        volume.commit()
        return "ok"
    except Exception:
        return _fail(traceback.format_exc())
