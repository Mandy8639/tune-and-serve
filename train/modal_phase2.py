#!/usr/bin/env python3
"""Phase 2 driver: QLoRA training + adapter serving/eval on Modal.

=====================================================================
STATUS: Phase 2 — executed Dec 5, 2026 (see PHASE2_REPORT.md).
=====================================================================

Three GPU modes, one per invocation; the local entrypoint pulls the
artifacts back into the repo and appends to the spend ledger
(results/phase2_spend_ledger.json):

  train       Run train/train_qlora.py --execute-on-gpu in the
              training image; adapter + logs land in the volume
              under phase2_out/<tag>/.
  dev-eval    Serve base + the <tag> adapter in vLLM (one server,
              both model names), generate answers for the 149 DEV
              examples, and compute dev behaviour metrics
              (eval/dev_metrics.py). Checkpoint selection uses this
              + dev loss — never the frozen eval.
  frozen-eval Serve base + the <tag> adapter and run the FULL
              frozen 240-question eval against the adapter
              (eval/run_eval.py), exactly as Phase 1 ran the base.

GPU choice: L4 (24 GB) for everything in this phase. QLoRA on an
8B model in 4-bit NF4 needs ~6 GB of weights plus small LoRA
optimizer state, and Phase 1 already proved the L4 + vLLM 0.34.0
stack; an A100-40 costs ~2.95x per second to shorten ~15-minute
runs by minutes. Measured GPU-seconds per run are in the ledger.

Artifact transport follows the Phase 1 lesson: GPU functions write
JSON into the volume and return only a status string; exceptions
are captured to phase2_out/<tag>/error.json with a traceback.

Run examples:
  .venv/bin/modal run train/modal_phase2.py --mode train --tag smoke \
      --max-examples 240 --epochs 1
  .venv/bin/modal run train/modal_phase2.py --mode dev-eval --tag smoke
  .venv/bin/modal run train/modal_phase2.py --mode frozen-eval --tag full-v1
Stop everything afterwards:  .venv/bin/modal app stop tune-and-serve-phase2
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

APP_NAME = "tune-and-serve-phase2"
VOLUME_NAME = "tune-and-serve-hf-cache"
HF_CACHE = "/hf-cache"
MODEL_ID = "Qwen/Qwen3-8B"
BASE_NAME = "qwen3-8b-base"
TUNED_NAME = "qwen3-8b-tuned"
# Modal's published L4 rate, plan §8 (checked Dec 4, 2026): $0.000206/s.
MODAL_L4_USD_PER_SEC = 0.000206

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "peft", "trl", "accelerate",
                 "bitsandbytes", "datasets", "pyyaml",
                 "huggingface-hub~=0.36.0")
    .add_local_dir(str(ROOT / "dataset"), "/repo/dataset")
    # ignore run outputs/adapters (~334 MB of weights by Phase 2's
    # second run): uploading them with every image build blew the
    # client proxy's ~366 s budget and they are never inputs.
    .add_local_dir(str(ROOT / "train"), "/repo/train",
                   ignore=["runs", "runs/**", "adapters", "adapters/**",
                           "__pycache__", "__pycache__/**"])
)

eval_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.34.0", "pyyaml~=6.0")
    .add_local_dir(str(ROOT / "data"), "/repo/data")
    .add_local_dir(str(ROOT / "eval"), "/repo/eval",
                   ignore=["__pycache__", "__pycache__/**"])
    .add_local_dir(str(ROOT / "dataset"), "/repo/dataset")
    .add_local_dir(str(ROOT / "serve"), "/repo/serve",
                   ignore=["__pycache__", "__pycache__/**"])
)

app = modal.App(APP_NAME)


def _out_dir(tag: str) -> Path:
    return Path(HF_CACHE) / "phase2_out" / tag


def _fail(tag: str, exc_text: str) -> str:
    import traceback
    try:
        out = _out_dir(tag)
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.json").write_text(json.dumps(
            {"traceback": exc_text or traceback.format_exc()}))
        volume.commit()
    except Exception:
        pass
    return "error"


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------

@app.function(image=train_image, gpu="L4",
              volumes={HF_CACHE: volume}, timeout=3600)
def train(tag: str, max_examples: int = 0, epochs: float = 0.0,
          learning_rate: float = 0.0) -> str:
    """Run one QLoRA training run; adapter + logs -> volume."""
    import subprocess
    import sys
    import traceback

    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        out = _out_dir(tag)
        run_dir = out / "run"
        adapter_dir = out / "adapter"
        run_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "/repo/train/train_qlora.py",
               "--config", "/repo/train/configs/qwen3_8b_qlora.yaml",
               "--execute-on-gpu", "--run-name", tag,
               "--output-dir", str(run_dir),
               "--adapter-dir", str(adapter_dir)]
        if max_examples:
            cmd += ["--max-examples", str(max_examples)]
        if epochs:
            cmd += ["--epochs", str(epochs)]
        if learning_rate:
            cmd += ["--learning-rate", str(learning_rate)]
        log_handle = open(out / "train_stdout.log", "w")
        proc = subprocess.Popen(cmd, stdout=log_handle,
                                stderr=subprocess.STDOUT, text=True,
                                cwd="/repo")
        last_print = time.time()
        while proc.poll() is None:
            if time.time() - last_print > 60:
                print(f"…training {tag} still running "
                      f"({time.time() - t0:.0f}s)", flush=True)
                last_print = time.time()
            time.sleep(10)
        log_handle.flush()
        stdout_tail = (out / "train_stdout.log").read_text()[-28000:]
        if proc.returncode != 0:
            raise RuntimeError(
                f"training exited {proc.returncode}:\n{stdout_tail[-3000:]}")
        manifest_path = run_dir / "train_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["gpu_function_s"] = round(time.time() - t0, 1)
        manifest["provider"] = "Modal"
        manifest["gpu_requested"] = "L4"
        manifest_path.write_text(json.dumps(manifest, indent=1,
                                            sort_keys=True) + "\n")
        # Tarball for a single-file pull-back (modal volume get of a
        # directory is unreliable); the extracted adapter also feeds
        # the GitHub release asset.
        import shutil
        shutil.make_archive(str(out / "adapter"), "gztar",
                            root_dir=str(out), base_dir="adapter")
        volume.commit()
        return "ok"
    except Exception:
        return _fail(tag, traceback.format_exc())


# ---------------------------------------------------------------------
# Serving helpers (in-container)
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
# Dev-split behaviour eval (checkpoint selection)
# ---------------------------------------------------------------------

@app.function(image=eval_image, gpu="L4",
              volumes={HF_CACHE: volume}, timeout=3000)
def dev_eval(tag: str) -> str:
    """Generate DEV answers from the <tag> adapter; compute metrics."""
    import sys
    import traceback
    from concurrent.futures import ThreadPoolExecutor

    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        for sub in ("eval", "serve"):
            sys.path.insert(0, f"/repo/{sub}")
        import dev_metrics
        import run_eval

        adapter_dir = _out_dir(tag) / "adapter"
        if not (adapter_dir / "adapter_config.json").exists():
            raise RuntimeError(f"no adapter found for tag {tag}")
        cmd = _serve_cmd(adapter_dir)
        proc, log_path = _start_server(cmd)
        try:
            records = [json.loads(line) for line in
                       Path("/repo/dataset/dev.jsonl").read_text().splitlines()
                       if line.strip()]

            def one(record):
                messages = record["messages"][:-1]
                try:
                    text, *_ = run_eval.chat_completion(
                        "http://127.0.0.1:8000", TUNED_NAME, messages)
                    return text
                except Exception:
                    return None

            from concurrent.futures import as_completed
            completions = [None] * len(records)
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {pool.submit(one, r): i
                           for i, r in enumerate(records)}
                done = 0
                for fut in as_completed(futures):
                    completions[futures[fut]] = fut.result()
                    done += 1
                    if done % 25 == 0:
                        print(f"…dev generation {done}/{len(records)}",
                              flush=True)
            metrics = dev_metrics.summarize_dev(records, completions)
        finally:
            server_log_tail = _stop_server(proc, log_path)
        payload = {
            "tag": tag,
            "served_model_name": TUNED_NAME,
            "serve_command": " ".join(cmd),
            "environment": _env_manifest(),
            "metrics": metrics,
            "completions": [
                {"id": r["meta"]["id"], "class": r["meta"]["class"],
                 "completion": c}
                for r, c in zip(records, completions)],
            "server_log_tail": server_log_tail,
            "gpu_function_s": round(time.time() - t0, 1),
        }
        out = _out_dir(tag)
        (out / "dev_metrics.json").write_text(
            json.dumps(payload, indent=1, sort_keys=True) + "\n")
        volume.commit()
        return "ok"
    except Exception:
        return _fail(tag, traceback.format_exc())


# ---------------------------------------------------------------------
# Frozen 240-question eval (final, selected adapter only)
# ---------------------------------------------------------------------

@app.function(image=eval_image, gpu="L4",
              volumes={HF_CACHE: volume}, timeout=3000)
def frozen_eval(tag: str) -> str:
    """Run the full frozen eval against the <tag> adapter."""
    import sys
    import traceback

    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        for sub in ("eval", "serve"):
            sys.path.insert(0, f"/repo/{sub}")
        import run_eval

        adapter_dir = _out_dir(tag) / "adapter"
        if not (adapter_dir / "adapter_config.json").exists():
            raise RuntimeError(f"no adapter found for tag {tag}")
        cmd = _serve_cmd(adapter_dir)
        proc, log_path = _start_server(cmd)
        try:
            questions = json.loads(
                Path("/repo/data/eval_set.json").read_text())["questions"]
            docs = json.loads(
                Path("/repo/data/corpus.json").read_text())["docs"]
            records, raw = run_eval.run_eval(
                "http://127.0.0.1:8000", TUNED_NAME, questions, docs,
                concurrency=8)
        finally:
            server_log_tail = _stop_server(proc, log_path)
        payload = {
            "tag": tag,
            "served_model_name": TUNED_NAME,
            "serve_command": " ".join(cmd),
            "environment": _env_manifest(),
            "answers": {"system": "tuned_qwen3_8b", "simulated": False,
                        "records": records},
            "raw_completions": {
                "system": "tuned_qwen3_8b",
                "endpoint": "http://127.0.0.1:8000 (inside Modal container)",
                "model": TUNED_NAME, "completions": raw},
            "server_log_tail": server_log_tail,
            "gpu_function_s": round(time.time() - t0, 1),
        }
        out = _out_dir(tag)
        (out / "frozen_eval.json").write_text(
            json.dumps(payload, indent=1, sort_keys=True) + "\n")
        volume.commit()
        return "ok"
    except Exception:
        return _fail(tag, traceback.format_exc())


# ---------------------------------------------------------------------
# Local entrypoint: dispatch + artifact pull-back + spend ledger
# ---------------------------------------------------------------------

def _volume_get(remote: str, local: Path):
    import subprocess
    import sys
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "modal", "volume", "get",
                    VOLUME_NAME, remote, str(local)],
                   check=True, capture_output=True)


def _pull_error(tag: str):
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "error.json"
        try:
            _volume_get(f"phase2_out/{tag}/error.json", p)
            return json.loads(p.read_text())["traceback"]
        except Exception:
            return "(no error.json found)"


def _ledger_append(entry: dict):
    ledger_path = ROOT / "results" / "phase2_spend_ledger.json"
    ledger = {"note": ("Phase 2 spend ledger. GPU-seconds measured "
                       "in-container per Modal invocation; USD figures "
                       "are ESTIMATES (GPU-seconds x Modal's published "
                       "L4 rate $0.000206/s, plan §8) — not billing "
                       "exports. CPU-side artifact downloads are not "
                       "GPU time and are excluded."),
              "entries": []}
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
    ledger["entries"].append(entry)
    ledger["cumulative_gpu_s"] = round(
        sum(e["gpu_s"] for e in ledger["entries"]), 1)
    ledger["cumulative_estimate_usd"] = round(
        sum(e["estimate_usd"] for e in ledger["entries"]), 4)
    ledger_path.write_text(json.dumps(ledger, indent=1, sort_keys=True) + "\n")
    return ledger


def _call(fn, *args) -> str:
    """Spawn a GPU function and poll for its result in short calls.

    A single blocking .remote() through this VM's outbound proxy
    died twice at ~366 s with ProxyTimeoutError (the local exception
    then stopped the ephemeral app, killing the function mid-run —
    see PHASE2_REPORT.md). Polling with 50 s gets keeps every
    connection short; a transient proxy error just costs one poll
    cycle. The functions themselves never raise (they return "ok" /
    "error" and capture tracebacks to the volume), so a non-timeout
    error from get() means the container died — surfaced via the
    missing-artifact path in main().
    """
    call = fn.spawn(*args)
    deadline = time.time() + 3300
    while True:
        try:
            return call.get(timeout=50)
        except Exception as exc:
            name = type(exc).__name__
            if ("Timeout" in name or "Proxy" in name) \
                    and time.time() < deadline:
                time.sleep(5)
                continue
            raise


@app.local_entrypoint()
def main(mode: str, tag: str, max_examples: int = 0, epochs: float = 0.0,
         learning_rate: float = 0.0):
    wall_start = time.time()
    if mode == "train":
        status = _call(train, tag, max_examples, epochs, learning_rate)
    elif mode == "dev-eval":
        status = _call(dev_eval, tag)
    elif mode == "frozen-eval":
        status = _call(frozen_eval, tag)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
    if status != "ok":
        raise SystemExit(f"Phase 2 {mode} for tag {tag} failed.\n"
                         + _pull_error(tag))

    gpu_s = 0.0
    if mode == "train":
        local_run = ROOT / "train" / "runs" / tag
        for name in ("train_manifest.json", "train_log.json"):
            _volume_get(f"phase2_out/{tag}/run/{name}", local_run / name)
        _volume_get(f"phase2_out/{tag}/train_stdout.log",
                    local_run / "train_stdout.log")
        manifest = json.loads((local_run / "train_manifest.json").read_text())
        gpu_s = manifest["gpu_function_s"]
        print(f"train {tag}: dev loss "
              f"{manifest['final_dev_metrics'].get('eval_loss')}, "
              f"wall {manifest['wall_clock_s']}s, GPU {gpu_s}s")
        # Pull the adapter tarball beside the run (release prep).
        import tarfile
        tar_local = local_run / "adapter.tar.gz"
        _volume_get(f"phase2_out/{tag}/adapter.tar.gz", tar_local)
        extract_root = ROOT / "train" / "adapters"
        extract_root.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local) as tf:
            tf.extractall(extract_root, filter="data")
        local_adapter = extract_root / tag
        (extract_root / "adapter").rename(local_adapter)
        print(f"adapter extracted to {local_adapter}")
    elif mode == "dev-eval":
        local = ROOT / "results" / f"phase2_dev_metrics_{tag}.json"
        _volume_get(f"phase2_out/{tag}/dev_metrics.json", local)
        payload = json.loads(local.read_text())
        gpu_s = payload["gpu_function_s"]
        m = payload["metrics"]
        print(f"dev-eval {tag}: action_accuracy={m['action_accuracy']:.4f} "
              f"exact_match={m['exact_match_rate']:.4f} "
              f"citation_match={m['citation_match_rate']:.4f} GPU {gpu_s}s")
    elif mode == "frozen-eval":
        local = ROOT / "results" / f"phase2_frozen_eval_{tag}.json"
        _volume_get(f"phase2_out/{tag}/frozen_eval.json", local)
        payload = json.loads(local.read_text())
        gpu_s = payload["gpu_function_s"]
        (ROOT / "eval" / "answers" / "tuned_qwen3_8b.json").write_text(
            json.dumps(payload["answers"], indent=1, sort_keys=True) + "\n")
        (ROOT / "eval" / "raw" / "tuned_qwen3_8b_completions.json").write_text(
            json.dumps(payload["raw_completions"], indent=1,
                       sort_keys=True) + "\n")
        errors = sum(1 for c in payload["raw_completions"]["completions"]
                     if c["error"])
        print(f"frozen-eval {tag}: "
              f"{len(payload['answers']['records'])} records, "
              f"{errors} errors, GPU {gpu_s}s; wrote "
              "eval/answers/tuned_qwen3_8b.json + raw completions")

    estimate = round(gpu_s * MODAL_L4_USD_PER_SEC, 4)
    ledger = _ledger_append({
        "mode": mode, "tag": tag, "gpu_s": gpu_s,
        "estimate_usd": estimate,
        "local_wall_clock_s": round(time.time() - wall_start, 1),
    })
    print(f"spend: this run ${estimate:.4f} (estimate); Phase 2 cumulative "
          f"${ledger['cumulative_estimate_usd']:.4f} over "
          f"{ledger['cumulative_gpu_s']} GPU-s")
