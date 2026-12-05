#!/usr/bin/env python3
"""Phase 6 driver: scaled training + 32B eval on Modal.

=====================================================================
STATUS: Phase 6 — see PHASE6_REPORT.md for the runs this produced.
=====================================================================

Two sub-runs (plan: tune-and-serve-scale-up-plan.md, Phase 6):

  6b  Distributed-scaling measurement. The Phase 2 LoRA recipe on
      dataset v2, shortened schedule (1,600 examples, 1 epoch),
      bf16 base, run twice on A100-40GB: 1 GPU (train_a10040) and
      2 GPUs with FSDP full-shard under torchrun (train_a10040x2).
      Throughput comes from each run's manifest (the trainer's own
      train_runtime / samples-per-second). The adapters from these
      runs are scaling-experiment artifacts, NOT shipped adapters.

  6a  Qwen3-32B QLoRA on dataset v2 (train_a10080 / train_h100 —
      the full run uses whichever GPU the two smokes priced cheaper
      per example-pass). Checkpoint selection on DEV v2 only:
      dev_eval6 scores an adapter directory (final adapter or an
      epoch checkpoint) on the 809-example dev split. The frozen
      240-question eval runs exactly once, on the dev-selected
      adapter, with base + tuned served side by side in one vLLM
      server (frozen_eval6 generates BOTH answer sets — there is
      no Phase-1-style base run for the 32B).

Execution follows the Phase 2/3 lesson: everything runs on the
DEPLOYED app via spawn (train/modal_call6.py) and artifacts are
collected from the volume afterwards (train/pull_results6.py), so
no local client connection lifetime can kill a run. GPU functions
write JSON into the volume under phase6_out/<tag>/ and return only
a status string; exceptions land in phase6_out/<tag>/error.json.

Spend: results/phase6_spend_ledger.json, GPU-seconds (container
seconds x GPU count) x Modal's published per-second rate for the
GPU used (rates below; checked against modal.com/pricing
2026-12-02). USD figures are estimates, not billing exports.

Stop everything afterwards:  .venv/bin/modal app stop tune-and-serve-phase6
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

APP_NAME = "tune-and-serve-phase6"
VOLUME_NAME = "tune-and-serve-hf-cache"
HF_CACHE = "/hf-cache"
MODEL_32B = "Qwen/Qwen3-32B"
PIN_32B = "9216db5781bf21249d130ec9da846c4624c16137"
BASE_NAME_32B = "qwen3-32b-base"
TUNED_NAME_32B = "qwen3-32b-tuned"

# Modal published per-second GPU rates (modal.com/pricing, verified
# 2026-12-02; the L4 figure matches the rate Phases 1-4 used).
RATES_USD_PER_SEC = {
    "L4": 0.000206,
    "A100-40GB": 0.000608,
    "A100-80GB": 0.000747,
    "H100": 0.001192,
    "H200": 0.001386,
}

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "peft", "trl", "accelerate",
                 "bitsandbytes", "datasets", "pyyaml",
                 "huggingface-hub~=0.36.0")
    .add_local_dir(str(ROOT / "dataset"), "/repo/dataset")
    # ignore run outputs/adapters (weights are never inputs and
    # re-uploading them blew the client proxy budget in Phase 2).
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
    return Path(HF_CACHE) / "phase6_out" / tag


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
# Training (shared implementation; one Modal function per GPU shape)
# ---------------------------------------------------------------------

def _train_impl(tag: str, config_name: str, gpu_label: str,
                gpu_count: int, max_examples: int, epochs: float,
                grad_accum: int, torchrun_procs: int) -> str:
    """Run train/train_qlora.py once; adapter + logs -> volume."""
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
        cmd_tail = ["/repo/train/train_qlora.py",
                    "--config", f"/repo/train/configs/{config_name}",
                    "--execute-on-gpu", "--run-name", tag,
                    "--output-dir", str(run_dir),
                    "--adapter-dir", str(adapter_dir)]
        if max_examples:
            cmd_tail += ["--max-examples", str(max_examples)]
        if epochs:
            cmd_tail += ["--epochs", str(epochs)]
        if grad_accum:
            cmd_tail += ["--grad-accum", str(grad_accum)]
        if torchrun_procs > 1:
            cmd = ["torchrun", "--standalone",
                   f"--nproc_per_node={torchrun_procs}"] + cmd_tail
        else:
            cmd = [sys.executable] + cmd_tail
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
        manifest["gpu_requested"] = gpu_label
        manifest["gpu_count"] = gpu_count
        manifest_path.write_text(json.dumps(manifest, indent=1,
                                            sort_keys=True) + "\n")
        # Tarball for a single-file pull-back (modal volume get of a
        # directory is unreliable); the extracted adapter also feeds
        # the GitHub release asset. Checkpoint dirs (epoch saves)
        # stay in the volume for dev_eval6 to point at.
        import shutil
        if (adapter_dir / "adapter_config.json").exists():
            shutil.make_archive(str(out / "adapter"), "gztar",
                                root_dir=str(out), base_dir="adapter")
        volume.commit()
        return "ok"
    except Exception:
        return _fail(tag, traceback.format_exc())


@app.function(image=train_image, gpu="A100-40GB", memory=16384,
              volumes={HF_CACHE: volume}, timeout=3600)
def train_a10040(tag: str, config_name: str, max_examples: int = 0,
                 epochs: float = 0.0, grad_accum: int = 0) -> str:
    return _train_impl(tag, config_name, "A100-40GB", 1,
                       max_examples, epochs, grad_accum, 1)


@app.function(image=train_image, gpu="A100-40GB:2", memory=32768,
              volumes={HF_CACHE: volume}, timeout=3600)
def train_a10040x2(tag: str, config_name: str, max_examples: int = 0,
                   epochs: float = 0.0, grad_accum: int = 0) -> str:
    return _train_impl(tag, config_name, "A100-40GB", 2,
                       max_examples, epochs, grad_accum, 2)


@app.function(image=train_image, gpu="A100-80GB", memory=16384,
              volumes={HF_CACHE: volume}, timeout=21600)
def train_a10080(tag: str, config_name: str, max_examples: int = 0,
                 epochs: float = 0.0, grad_accum: int = 0) -> str:
    return _train_impl(tag, config_name, "A100-80GB", 1,
                       max_examples, epochs, grad_accum, 1)


@app.function(image=train_image, gpu="H100", memory=16384,
              volumes={HF_CACHE: volume}, timeout=21600)
def train_h100(tag: str, config_name: str, max_examples: int = 0,
               epochs: float = 0.0, grad_accum: int = 0) -> str:
    return _train_impl(tag, config_name, "H100", 1,
                     max_examples, epochs, grad_accum, 1)


# ---------------------------------------------------------------------
# Serving helpers (in-container) — Phase 2 pattern, 32B config
# ---------------------------------------------------------------------

def _serve_cmd_32b(adapter_dir: Path) -> list[str]:
    import shutil
    import sys
    sys.path.insert(0, "/repo/serve")
    import serve_vllm
    config = serve_vllm.load_config(
        Path("/repo/serve/configs/tuned_qwen3_32b.yaml"))
    config["server"]["lora_modules"] = [f"{TUNED_NAME_32B}={adapter_dir}"]
    cmd = serve_vllm.render_command(config)
    cmd[0] = shutil.which("vllm") or "vllm"
    # Pin the exact snapshot Phase 6 trained against (render_command
    # has no revision field; the vLLM CLI accepts --revision).
    cmd += ["--revision", PIN_32B]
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
    deadline = time.time() + 1200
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
                raise RuntimeError("vLLM did not become healthy in 1200s")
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


def _env_manifest(gpu_label: str) -> dict:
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
        "model": MODEL_32B,
        "model_revision": PIN_32B,
        "provider": "Modal",
        "gpu_requested": gpu_label,
    }


def _adapter_path(adapter_rel: str) -> Path:
    """Resolve an adapter under phase6_out/ (e.g. '<tag>/adapter' or
    '<tag>/run/checkpoint-888')."""
    path = Path(HF_CACHE) / "phase6_out" / adapter_rel
    if not (path / "adapter_config.json").exists():
        raise RuntimeError(f"no adapter found at {adapter_rel}")
    return path


# ---------------------------------------------------------------------
# Dev v2 behaviour eval (checkpoint selection — never the frozen eval)
# ---------------------------------------------------------------------

@app.function(image=eval_image, gpu="A100-80GB", memory=16384,
              volumes={HF_CACHE: volume}, timeout=3600)
def dev_eval6(tag: str, adapter_rel: str, limit: int = 0) -> str:
    """Generate DEV v2 answers from an adapter; compute dev metrics.

    Metrics = eval/dev_metrics.summarize_dev (action / exact /
    citation, per class) plus the tool_call verdict accuracy the
    Phase 2 dev split could not express (its dev set had no
    tool_call class): the fraction of dev tool_call records whose
    parsed verdict word equals the gold verdict word, parsed with
    the eval runner's own parser on both sides.
    """
    import sys
    import traceback
    from concurrent.futures import ThreadPoolExecutor, as_completed

    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        for sub in ("eval", "serve"):
            sys.path.insert(0, f"/repo/{sub}")
        import dev_metrics
        import run_eval

        adapter_dir = _adapter_path(adapter_rel)
        cmd = _serve_cmd_32b(adapter_dir)
        proc, log_path = _start_server(cmd)
        try:
            records = [json.loads(line) for line in
                       Path("/repo/dataset/dev_v2.jsonl")
                       .read_text().splitlines() if line.strip()]
            if limit:
                records = records[:limit]

            def one(record):
                messages = record["messages"][:-1]
                try:
                    text, *_ = run_eval.chat_completion(
                        "http://127.0.0.1:8000", TUNED_NAME_32B, messages)
                    return text
                except Exception:
                    return None

            completions = [None] * len(records)
            with ThreadPoolExecutor(max_workers=8) as pool:
                futures = {pool.submit(one, r): i
                           for i, r in enumerate(records)}
                done = 0
                for fut in as_completed(futures):
                    completions[futures[fut]] = fut.result()
                    done += 1
                    if done % 50 == 0:
                        print(f"…dev generation {done}/{len(records)}",
                              flush=True)
            metrics = dev_metrics.summarize_dev(records, completions)
            tc_pairs = [(r, c) for r, c in zip(records, completions)
                        if r["meta"]["class"] == "tool_call"]
            tc_ok = 0
            for record, completion in tc_pairs:
                if completion is None:
                    continue
                gold_v = run_eval.parse_completion(
                    record["meta"]["id"],
                    record["messages"][-1]["content"])["verdict"]
                got_v = run_eval.parse_completion(
                    record["meta"]["id"], completion)["verdict"]
                if got_v is not None and got_v == gold_v:
                    tc_ok += 1
            metrics["tool_call_verdict_accuracy"] = (
                tc_ok / len(tc_pairs) if tc_pairs else 0.0)
            metrics["n_tool_call"] = len(tc_pairs)
        finally:
            server_log_tail = _stop_server(proc, log_path)
        payload = {
            "tag": tag,
            "adapter_rel": adapter_rel,
            "served_model_name": TUNED_NAME_32B,
            "serve_command": " ".join(cmd),
            "environment": _env_manifest("A100-80GB"),
            "metrics": metrics,
            "completions": [
                {"id": r["meta"]["id"], "class": r["meta"]["class"],
                 "completion": c}
                for r, c in zip(records, completions)],
            "server_log_tail": server_log_tail,
            "gpu_function_s": round(time.time() - t0, 1),
            "gpu_requested": "A100-80GB",
            "gpu_count": 1,
        }
        out = _out_dir(tag)
        out.mkdir(parents=True, exist_ok=True)
        (out / "dev_metrics.json").write_text(
            json.dumps(payload, indent=1, sort_keys=True) + "\n")
        volume.commit()
        return "ok"
    except Exception:
        return _fail(tag, traceback.format_exc())


# ---------------------------------------------------------------------
# Frozen 240-question eval (once, dev-selected adapter only)
# ---------------------------------------------------------------------

@app.function(image=eval_image, gpu="A100-80GB", memory=16384,
              volumes={HF_CACHE: volume}, timeout=3600)
def frozen_eval6(tag: str, adapter_rel: str) -> str:
    """Run the full frozen eval for BOTH the base 32B and the
    <adapter_rel> adapter, served side by side in one vLLM server."""
    import sys
    import traceback

    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        for sub in ("eval", "serve"):
            sys.path.insert(0, f"/repo/{sub}")
        import run_eval

        adapter_dir = _adapter_path(adapter_rel)
        cmd = _serve_cmd_32b(adapter_dir)
        proc, log_path = _start_server(cmd)
        try:
            questions = json.loads(
                Path("/repo/data/eval_set.json").read_text())["questions"]
            docs = json.loads(
                Path("/repo/data/corpus.json").read_text())["docs"]
            tuned_records, tuned_raw = run_eval.run_eval(
                "http://127.0.0.1:8000", TUNED_NAME_32B, questions, docs,
                concurrency=4)
            base_records, base_raw = run_eval.run_eval(
                "http://127.0.0.1:8000", BASE_NAME_32B, questions, docs,
                concurrency=4)
        finally:
            server_log_tail = _stop_server(proc, log_path)
        payload = {
            "tag": tag,
            "adapter_rel": adapter_rel,
            "serve_command": " ".join(cmd),
            "environment": _env_manifest("A100-80GB"),
            "systems": {
                "tuned_qwen3_32b": {
                    "served_model_name": TUNED_NAME_32B,
                    "answers": {"system": "tuned_qwen3_32b",
                                "simulated": False,
                                "records": tuned_records},
                    "raw_completions": {
                        "system": "tuned_qwen3_32b",
                        "endpoint": "http://127.0.0.1:8000 (inside Modal container)",
                        "model": TUNED_NAME_32B,
                        "completions": tuned_raw},
                },
                "base_qwen3_32b": {
                    "served_model_name": BASE_NAME_32B,
                    "answers": {"system": "base_qwen3_32b",
                                "simulated": False,
                                "records": base_records},
                    "raw_completions": {
                        "system": "base_qwen3_32b",
                        "endpoint": "http://127.0.0.1:8000 (inside Modal container)",
                        "model": BASE_NAME_32B,
                        "completions": base_raw},
                },
            },
            "server_log_tail": server_log_tail,
            "gpu_function_s": round(time.time() - t0, 1),
            "gpu_requested": "A100-80GB",
            "gpu_count": 1,
        }
        out = _out_dir(tag)
        out.mkdir(parents=True, exist_ok=True)
        (out / "frozen_eval.json").write_text(
            json.dumps(payload, indent=1, sort_keys=True) + "\n")
        volume.commit()
        return "ok"
    except Exception:
        return _fail(tag, traceback.format_exc())


# ---------------------------------------------------------------------
# Local helpers shared with train/pull_results6.py
# ---------------------------------------------------------------------

def _volume_get(remote: str, local: Path):
    import subprocess
    import sys
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "modal", "volume", "get",
                    VOLUME_NAME, remote, str(local)],
                   check=True, capture_output=True)


def _pull_error(tag: str) -> str:
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "error.json"
        try:
            _volume_get(f"phase6_out/{tag}/error.json", p)
            return json.loads(p.read_text())["traceback"]
        except Exception:
            return "(no error.json found)"


def _ledger_append(entry: dict) -> dict:
    ledger_path = ROOT / "results" / "phase6_spend_ledger.json"
    ledger = {"note": ("Phase 6 spend ledger. GPU-seconds = in-container "
                       "function seconds x GPU count, measured per Modal "
                       "invocation; USD figures are ESTIMATES (GPU-seconds "
                       "x Modal's published per-second rate for the GPU "
                       "used, modal.com/pricing verified 2026-12-02) — "
                       "not billing exports. CPU-side artifact downloads "
                       "are not GPU time and are excluded."),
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


def ledger_entry(mode: str, tag: str, gpu_label: str, gpu_count: int,
                 container_s: float) -> dict:
    """Build + append one ledger entry from a finished invocation."""
    gpu_s = round(container_s * gpu_count, 1)
    estimate = round(gpu_s * RATES_USD_PER_SEC[gpu_label], 4)
    return _ledger_append({
        "mode": mode, "tag": tag, "gpu": gpu_label,
        "gpu_count": gpu_count, "container_s": container_s,
        "gpu_s": gpu_s, "rate_usd_per_sec": RATES_USD_PER_SEC[gpu_label],
        "estimate_usd": estimate, "via": "modal_call6.py + pull_results6.py",
    })
