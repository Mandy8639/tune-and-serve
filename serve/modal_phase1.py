#!/usr/bin/env python3
"""Phase 1 driver: serve base Qwen3-8B on Modal, run the frozen eval.

=====================================================================
STATUS: Phase 1 — executed Dec 5, 2026 (see PHASE1_REPORT.md).
=====================================================================

What this does, in order:

  1. ``download_weights`` (CPU function): snapshot-download
     Qwen/Qwen3-8B into the Modal Volume ``tune-and-serve-hf-cache``
     so every later phase reuses the ~16 GB download.
  2. ``phase1`` (L4 GPU function): start ``vllm serve`` as a
     subprocess inside the container — the exact command rendered by
     serve/serve_vllm.py from serve/configs/base_qwen3_8b.yaml — wait
     for /health, then run the FULL frozen 240-question eval and the
     smoke benchmark against the live endpoint over HTTP on
     localhost, and kill the server. Co-locating the client keeps
     benchmark timings free of proxy/network distortion; the endpoint
     is the real vLLM OpenAI-compatible API either way, and the report
     states this plainly.
  3. The local entrypoint writes every artifact back into the repo
     (answers, raw completions, bench raw logs, run manifest) and
     computes GPU-seconds + a spend ESTIMATE from Modal's published
     L4 per-second rate (plan §8) — labelled an estimate, never a
     billing figure.

Artifact transport: the GPU function writes its results as JSON into
the volume (phase1_out/result.json) and returns only a status
string. The first attempt returned the payload through Modal's
pickle serialization, which failed to deserialize in the local venv
(the payload referenced the torch module, absent locally) and the
run's output was lost; JSON-in-volume cannot fail that way, and an
in-container exception is captured to phase1_out/error.json.

Run:  .venv/bin/modal run serve/modal_phase1.py
Stop everything afterwards:  .venv/bin/modal app stop tune-and-serve-phase1
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

APP_NAME = "tune-and-serve-phase1"
VOLUME_NAME = "tune-and-serve-hf-cache"
HF_CACHE = "/hf-cache"
MODEL_ID = "Qwen/Qwen3-8B"
SERVED_MODEL_NAME = "qwen3-8b-base"
# Modal's published L4 rate, plan §8 (checked Dec 4, 2026): $0.000206/s.
MODAL_L4_USD_PER_SEC = 0.000206

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub~=0.36.0")
)

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", "pyyaml~=6.0")
    .add_local_dir(str(ROOT / "data"), "/repo/data")
    .add_local_dir(str(ROOT / "eval"), "/repo/eval")
    .add_local_dir(str(ROOT / "bench"), "/repo/bench")
    .add_local_dir(str(ROOT / "serve"), "/repo/serve")
)

app = modal.App(APP_NAME)


@app.function(image=download_image, volumes={HF_CACHE: volume}, timeout=1800)
def download_weights() -> dict:
    """Snapshot-download the model into the shared HF cache volume."""
    os.environ["HF_HOME"] = HF_CACHE
    from huggingface_hub import snapshot_download

    started = time.time()
    path = snapshot_download(repo_id=MODEL_ID)
    volume.commit()
    return {"path": path, "seconds": round(time.time() - started, 1)}


@app.function(image=gpu_image, gpu="L4",
              volumes={HF_CACHE: volume}, timeout=3000)
def phase1() -> str:
    """Serve base Qwen3-8B with vLLM; run the frozen eval + smoke bench.

    Artifacts are written as JSON into the volume (phase1_out/)
    instead of being returned through Modal's pickle serialization:
    the first attempt's result payload failed to deserialize in the
    local venv (it referenced the torch module, which the local
    client does not have), losing the run's output. Only a plain
    status string crosses the wire now; any in-container exception is
    captured to phase1_out/error.json with its traceback.
    """
    import traceback

    try:
        payload = _phase1_body()
        out_dir = Path(HF_CACHE) / "phase1_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "result.json").write_text(json.dumps(payload))
        volume.commit()
        return "ok"
    except Exception:
        try:
            out_dir = Path(HF_CACHE) / "phase1_out"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "error.json").write_text(json.dumps(
                {"traceback": traceback.format_exc()}))
            volume.commit()
        except Exception:
            pass
        return "error: " + traceback.format_exc(limit=3)


def _phase1_body() -> dict:
    import shutil
    import signal
    import subprocess
    import sys
    import urllib.request

    os.environ["HF_HOME"] = HF_CACHE
    for sub in ("eval", "bench", "serve"):
        sys.path.insert(0, f"/repo/{sub}")

    import load_harness
    import run_eval
    import serve_vllm

    t_start = time.time()
    timings = {}

    # --- environment manifest -------------------------------------
    def sh(cmd):
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()

    manifest = {
        "gpu": sh(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                   "--format=csv,noheader"]),
        "nvidia_smi": sh(["nvidia-smi", "-L"]),
    }
    import torch
    import vllm
    manifest.update({
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0),
        "model": MODEL_ID,
        "served_model_name": SERVED_MODEL_NAME,
        "provider": "Modal",
        "gpu_requested": "L4",
    })

    # --- launch vLLM with the repo's rendered command --------------
    config = serve_vllm.load_config(
        Path("/repo/serve/configs/base_qwen3_8b.yaml"))
    cmd = serve_vllm.render_command(config)
    cmd[0] = shutil.which("vllm") or "vllm"
    manifest["serve_command"] = " ".join(cmd)
    manifest["generation"] = {
        "temperature": 0.0, "seed": 42, "max_tokens_eval": 384,
        "chat_template_kwargs": {"enable_thinking": False},
        "note": "Qwen3 thinking disabled so completions are direct answers.",
    }
    env = dict(os.environ, HF_HOME=HF_CACHE, VLLM_LOGGING_LEVEL="INFO")
    log_path = "/tmp/vllm_server.log"
    log_file = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT,
                            env=env, preexec_fn=os.setsid)
    try:
        deadline = time.time() + 900
        while True:
            if proc.poll() is not None:
                log_file.flush()
                tail = Path(log_path).read_text(errors="replace")[-4000:]
                raise RuntimeError(f"vLLM exited early ({proc.returncode}):\n{tail}")
            try:
                with urllib.request.urlopen(
                        "http://127.0.0.1:8000/health", timeout=5) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                if time.time() > deadline:
                    raise RuntimeError("vLLM did not become healthy in 900s")
                time.sleep(5)
        timings["server_start_s"] = round(time.time() - t_start, 1)

        # --- full frozen 240-question eval --------------------------
        questions = json.loads(Path("/repo/data/eval_set.json").read_text())["questions"]
        docs = json.loads(Path("/repo/data/corpus.json").read_text())["docs"]
        t_eval = time.time()
        records, raw = run_eval.run_eval(
            "http://127.0.0.1:8000", SERVED_MODEL_NAME, questions, docs,
            concurrency=8)
        timings["eval_s"] = round(time.time() - t_eval, 1)

        # --- smoke benchmark (base bf16, concurrency 1 and 8) -------
        prompts = load_harness.eval_prompts(16)
        bench_runs = {}
        t_bench = time.time()
        for conc in (1, 8):
            b_records, summary = load_harness.run_load(
                "http://127.0.0.1:8000", SERVED_MODEL_NAME, prompts, conc)
            bench_runs[f"smoke_base_bf16_c{conc}"] = {
                "run": f"smoke_base_bf16_c{conc}",
                "config": "base_bf16",
                "concurrency": conc,
                "label": "smoke — Phase 1 subset, not the Phase 3 matrix",
                "summary": summary,
                "records": b_records,
            }
        timings["bench_s"] = round(time.time() - t_bench, 1)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_file.flush()
        manifest["server_log_tail"] = Path(log_path).read_text(
            errors="replace")[-2000:]

    timings["total_container_s"] = round(time.time() - t_start, 1)
    return {
        "manifest": manifest,
        "timings": timings,
        "answers": {"system": "base_qwen3_8b", "simulated": False,
                    "records": records},
        "raw_completions": {"system": "base_qwen3_8b",
                            "endpoint": "http://127.0.0.1:8000 (inside Modal container)",
                            "model": SERVED_MODEL_NAME, "completions": raw},
        "bench_runs": bench_runs,
    }


@app.local_entrypoint()
def main():
    import subprocess
    import sys
    import tempfile

    wall_start = time.time()
    print("downloading weights into the Modal volume (CPU function)…")
    dl = download_weights.remote()
    print(f"weights ready at {dl['path']} in {dl['seconds']}s")

    print("running Phase 1 GPU function (serve + eval + smoke bench)…")
    status = phase1.remote()
    wall_s = round(time.time() - wall_start, 1)
    if status != "ok":
        # Fetch the captured traceback from the volume for diagnosis.
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, "-m", "modal", "volume", "get",
                 VOLUME_NAME, "phase1_out/error.json",
                 str(Path(tmp) / "error.json")],
                check=False, capture_output=True)
            err_path = Path(tmp) / "error.json"
            detail = (json.loads(err_path.read_text())["traceback"]
                      if err_path.exists() else "(no error.json found)")
        raise SystemExit(f"Phase 1 GPU function failed.\n{status}\n{detail}")

    with tempfile.TemporaryDirectory() as tmp:
        out_file = Path(tmp) / "result.json"
        subprocess.run(
            [sys.executable, "-m", "modal", "volume", "get",
             VOLUME_NAME, "phase1_out/result.json", str(out_file)],
            check=True, capture_output=True)
        result = json.loads(out_file.read_text())

    gpu_s = result["timings"]["total_container_s"]
    estimate = gpu_s * MODAL_L4_USD_PER_SEC
    run_manifest = {
        "phase": 1,
        "date": "2026-12-05",
        "environment": result["manifest"],
        "timings": result["timings"],
        "local_wall_clock_s": wall_s,
        "weights_download_s_cpu_function": dl["seconds"],
        "gpu_seconds_billed_basis": gpu_s,
        "spend_estimate_usd": round(estimate, 2),
        "spend_basis": (
            f"GPU-seconds x Modal's published L4 rate "
            f"${MODAL_L4_USD_PER_SEC}/s (plan §8, checked Dec 4, 2026). "
            "ESTIMATE — not a Modal billing figure. The CPU weights-"
            "download function and image builds are billed separately "
            "by Modal at CPU rates and are not in this number."
        ),
    }

    (ROOT / "eval" / "answers" / "base_qwen3_8b.json").write_text(
        json.dumps(result["answers"], indent=1, sort_keys=True) + "\n")
    raw_dir = ROOT / "eval" / "raw"
    raw_dir.mkdir(exist_ok=True)
    (raw_dir / "base_qwen3_8b_completions.json").write_text(
        json.dumps(result["raw_completions"], indent=1, sort_keys=True) + "\n")
    bench_dir = ROOT / "bench" / "raw"
    bench_dir.mkdir(exist_ok=True)
    for name, run in result["bench_runs"].items():
        (bench_dir / f"{name}.json").write_text(
            json.dumps(run, indent=1, sort_keys=True) + "\n")
    (ROOT / "results" / "phase1_run_manifest.json").write_text(
        json.dumps(run_manifest, indent=1, sort_keys=True) + "\n")

    errors = sum(1 for c in result["raw_completions"]["completions"] if c["error"])
    print(f"eval: {len(result['answers']['records'])} records, {errors} errors")
    for name, run in result["bench_runs"].items():
        s = run["summary"]
        print(f"{name}: ttft_p50={s['ttft_p50_ms']:.0f}ms "
              f"tpot={s['tpot_ms']:.1f}ms out_tok/s={s['output_tokens_per_sec']:.1f}")
    print(f"GPU time {gpu_s}s, spend estimate ${estimate:.2f}, "
          f"local wall clock {wall_s}s")
    print("artifacts written: eval/answers/base_qwen3_8b.json, "
          "eval/raw/base_qwen3_8b_completions.json, bench/raw/smoke_*.json, "
          "results/phase1_run_manifest.json")
