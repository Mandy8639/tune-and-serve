#!/usr/bin/env python3
"""Phase 7 driver: serving matrix v2 on Modal.

=====================================================================
STATUS: Phase 7 — the FP8 / AWQ / prefix-caching / merged cells
descoped from Phase 3, plus 32B serving cells and a SIMULATED
production-shaped traffic test. See PHASE7_REPORT.md.
=====================================================================

Seven stage functions, each deployed once and spawned separately
(bench/modal_call7.py) so no local client connection's lifetime can
kill a run — the Phase 2/3 lesson. Every stage writes
phase7_out/<stage>/result.json (or error.json) into the volume and
returns only a status string; bench/pull_results7.py collects the
artifacts.

  prepare_merged  (CPU)  Merge the Phase 2 LoRA adapter into the
                         bf16 base -> phase7_out/merged_tuned_bf16.
                         The FP8/AWQ cells quantize THIS checkpoint,
                         and the same stage serves it unquantized
                         first (fp8 stage) as the merge control.
  fp8_stage       (L4)   Serve merged bf16: bench short c1/8/32 +
                         frozen eval (system tuned_qwen3_8b_merged);
                         then serve merged with --quantization fp8:
                         bench + frozen eval (tuned_qwen3_8b_fp8).
  awq_quantize    (L4)   llm-compressor AWQ (W4A16_ASYM) oneshot on
                         the merged checkpoint, calibrated on SFT
                         train prompts (dataset/train.jsonl — the
                         adapter's own training data, never eval
                         data) -> phase7_out/awq_tuned.
  awq_stage       (L4)   Serve the AWQ checkpoint: bench + frozen
                         eval (tuned_qwen3_8b_awq).
  prefix_stage    (L4)   Base 8B, shared-prefix workload: prefix
                         caching OFF then ON, concurrency 8/32.
  cells_32b       (A100-80GB)  Base + tuned Qwen3-32B, short
                         profile, concurrency 1/8/32.
  traffic_stage   (L4)   SIMULATED production-shaped traffic: the
                         LoRA-served tuned 8B (Phase 3 config) under
                         a 30-minute Poisson-arrival soak, 85%
                         short / 15% long prompts. Synthetic load —
                         no real users exist; labelled as such in
                         every artifact.

Frozen-eval runs use eval/run_eval.py's runner + the inherited
unmodified scorer path (answers written to the volume, scored
locally by eval/report_base.py) — identical protocol to Phases
1/2/6, so quantization deltas are measured on the same contract.

Run:
  .venv/bin/modal deploy bench/modal_phase7.py
  .venv/bin/python bench/modal_call7.py <stage-function-name>
  .venv/bin/python bench/pull_results7.py --stage <stage>
Stop everything afterwards:  .venv/bin/modal app stop tune-and-serve-phase7
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

APP_NAME = "tune-and-serve-phase7"
VOLUME_NAME = "tune-and-serve-hf-cache"
HF_CACHE = "/hf-cache"
MODEL_8B = "Qwen/Qwen3-8B"
ADAPTER_8B_VOLUME = "phase2_out/full-v1/adapter"
ADAPTER_32B_VOLUME = "phase6_out/p6a-full/adapter"
MERGED_DIR = "phase7_out/merged_tuned_bf16"
AWQ_DIR = "phase7_out/awq_tuned"
ENDPOINT = "http://127.0.0.1:8000"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

vllm_image = (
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

merge_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "peft", "accelerate",
                 "safetensors")
)

quant_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("llmcompressor", "transformers", "torch",
                 "safetensors", "accelerate")
    .add_local_file(str(ROOT / "dataset" / "train.jsonl"),
                    "/repo/dataset/train.jsonl")
)

app = modal.App(APP_NAME)


# ---------------------------------------------------------------------
# Shared helpers (mirrored from bench/modal_phase3.py / train drivers)
# ---------------------------------------------------------------------

def _stage_dir(stage: str) -> Path:
    return Path(HF_CACHE) / "phase7_out" / stage


def _fail(stage: str, exc_text: str) -> str:
    try:
        out = _stage_dir(stage)
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.json").write_text(json.dumps({"traceback": exc_text}))
        volume.commit()
    except Exception:
        pass
    return "error"


def _finish(stage: str, manifest: dict, timings: dict, cells: dict,
            evals: dict, artifacts: list, t0: float,
            extra: dict | None = None) -> str:
    result = {
        "stage": stage,
        "manifest": manifest,
        "timings": timings,
        "cells": cells,
        "evals": evals,
        "artifacts": artifacts,
        "gpu_function_s": round(time.time() - t0, 1),
    }
    if extra:
        result.update(extra)
    out = _stage_dir(stage)
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(
        json.dumps(result, indent=1, sort_keys=True) + "\n")
    volume.commit()
    return "ok"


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


def _env_manifest(gpu_requested: str) -> dict:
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
        "provider": "Modal",
        "gpu_requested": gpu_requested,
    }


def _chat_token_count(tokenizer, messages) -> int:
    """Token length of one chat prompt, across transformers versions
    (see the Phase 3 note in bench/modal_phase3.py)."""
    ids = tokenizer.apply_chat_template(messages, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], (list, tuple)):
        ids = ids[0]
    return len(ids)


def _plain_cmd(model: str, served_name: str, extra: list | None = None,
               max_model_len: int = 8192, gpu_mem: float = 0.90) -> list:
    """A vllm serve command in the Phase 1-3 shape (serve_vllm's
    rendered flags) plus Phase 7 extras (e.g. --quantization)."""
    import shutil
    cmd = [shutil.which("vllm") or "vllm", "serve", model,
           "--served-model-name", served_name,
           "--host", "0.0.0.0", "--port", "8000",
           "--dtype", "bfloat16",
           "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", str(gpu_mem),
           "--seed", "42"]
    return cmd + list(extra or [])


def _setup_paths():
    import sys
    os.environ["HF_HOME"] = HF_CACHE
    for sub in ("eval", "bench", "serve"):
        sys.path.insert(0, f"/repo/{sub}")


def _run_cells(stage: str, cells: list, prompts_by_profile: dict,
               artifacts: list) -> dict:
    """Run bench cells against the live server; write raw logs."""
    import load_harness
    out_cells = _stage_dir(stage) / "cells"
    out_cells.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for cell in cells:
        print(f"starting {cell['cell']} ({cell['n_requests']} requests, "
              f"concurrency {cell['concurrency']})", flush=True)
        t_cell = time.time()
        records, summary = load_harness.run_load(
            ENDPOINT, cell["served_model_name"],
            prompts_by_profile[cell["profile"]], cell["concurrency"])
        print(f"…{cell['cell']} generation took "
              f"{time.time() - t_cell:.1f}s", flush=True)
        payload = dict(cell)
        payload.update({
            "label": "Phase 7 matrix cell — see PHASE7_REPORT.md",
            "environment_manifest": "results/phase7_run_manifest.json",
            "summary": summary,
            "records": records,
        })
        name = f"{cell['cell']}.json"
        (out_cells / name).write_text(
            json.dumps(payload, indent=1, sort_keys=True) + "\n")
        volume.commit()
        artifacts.append({
            "volume": f"phase7_out/{stage}/cells/{name}",
            "local": f"bench/raw/{name}",
        })
        summaries[cell["cell"]] = summary
        print(f"{cell['cell']}: ttft_p50={summary['ttft_p50_ms']:.0f}ms "
              f"lat_p50={summary['latency_p50_ms']:.0f}ms "
              f"tpot={summary['tpot_ms']:.1f}ms "
              f"out_tok/s={summary['output_tokens_per_sec']:.1f} "
              f"errors={summary['n_errors']}", flush=True)
    return summaries


def _run_frozen_eval(stage: str, served_name: str, system_name: str,
                     artifacts: list) -> dict:
    """Grade the frozen 240 against the live server (Phase 1/2/6
    protocol: eval/run_eval.py's runner, answers to the volume,
    scored locally by eval/report_base.py with the unmodified
    inherited scorer)."""
    import run_eval
    questions = json.loads(
        Path("/repo/data/eval_set.json").read_text())["questions"]
    docs = json.loads(Path("/repo/data/corpus.json").read_text())["docs"]
    records, raw = run_eval.run_eval(ENDPOINT, served_name, questions,
                                     docs, concurrency=8)
    out_dir = _stage_dir(stage) / "answers"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{system_name}.json").write_text(json.dumps(
        {"system": system_name, "simulated": False, "records": records},
        indent=1, sort_keys=True) + "\n")
    (out_dir / f"{system_name}_completions.json").write_text(json.dumps(
        {"system": system_name,
         "endpoint": "in-container vLLM server (Modal), Phase 7",
         "model": served_name, "completions": raw},
        indent=1, sort_keys=True) + "\n")
    volume.commit()
    artifacts.append({
        "volume": f"phase7_out/{stage}/answers/{system_name}.json",
        "local": f"eval/answers/{system_name}.json"})
    artifacts.append({
        "volume": f"phase7_out/{stage}/answers/{system_name}_completions.json",
        "local": f"eval/raw/{system_name}_completions.json"})
    errors = sum(1 for w in raw if w["error"])
    print(f"frozen eval {system_name}: {len(records)} records, "
          f"{errors} request errors", flush=True)
    return {"system": system_name, "n_records": len(records),
            "n_errors": errors}


def _short_prompts() -> dict:
    import load_harness
    return {"short": load_harness.eval_prompts(
        load_harness.PHASE7_REQUESTS["short"])}


def _stage_cells(stage: str) -> list:
    import load_harness
    return [c for c in load_harness.phase7_cells() if c["stage"] == stage]


# ---------------------------------------------------------------------
# Stage: prepare_merged (CPU — no GPU-seconds)
# ---------------------------------------------------------------------

@app.function(image=merge_image, memory=32768, timeout=1800,
              volumes={HF_CACHE: volume})
def prepare_merged() -> str:
    """Merge qwen3-8b-qlora-v1 into the bf16 base on CPU."""
    import traceback
    stage = "prepare_merged"
    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        adapter_dir = Path(HF_CACHE) / ADAPTER_8B_VOLUME
        if not (adapter_dir / "adapter_config.json").exists():
            raise RuntimeError(f"Phase 2 adapter not found at {adapter_dir}")
        out_dir = Path(HF_CACHE) / MERGED_DIR
        if (out_dir / "config.json").exists():
            files = sorted(p.name for p in out_dir.iterdir())
            return _finish(stage, {"model": MODEL_8B,
                                   "adapter": ADAPTER_8B_VOLUME,
                                   "note": "merged checkpoint already "
                                           "present; merge skipped"},
                           {"container_s": round(time.time() - t0, 1)},
                           {}, {}, [], t0)
        print("loading bf16 base on CPU…", flush=True)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL_8B, dtype=torch.bfloat16)
        print("applying adapter and merging…", flush=True)
        merged = PeftModel.from_pretrained(base, str(adapter_dir))
        merged = merged.merge_and_unload()
        out_dir.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(out_dir), safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(out_dir))
        volume.commit()
        files = sorted(p.name for p in out_dir.iterdir())
        manifest = {
            "model": MODEL_8B,
            "adapter": ADAPTER_8B_VOLUME,
            "merged_dir": MERGED_DIR,
            "method": ("PEFT merge_and_unload: adapter (trained "
                       "QLoRA-style against a 4-bit base) merged into "
                       "the bf16 base weights — the standard merge "
                       "path; the fp8 stage's merged-bf16 cells + "
                       "eval quantify the merge against the Phase "
                       "2/3 LoRA-served numbers"),
            "files": files,
        }
        return _finish(stage, manifest,
                       {"container_s": round(time.time() - t0, 1)},
                       {}, {}, [], t0)
    except Exception:
        return _fail(stage, traceback.format_exc())


# ---------------------------------------------------------------------
# Stage: fp8 (merged-bf16 control + FP8), L4
# ---------------------------------------------------------------------

@app.function(image=vllm_image, gpu="L4", timeout=3600,
              volumes={HF_CACHE: volume})
def fp8_stage() -> str:
    import traceback
    stage = "fp8"
    t0 = time.time()
    try:
        _setup_paths()
        merged_dir = Path(HF_CACHE) / MERGED_DIR
        if not (merged_dir / "config.json").exists():
            raise RuntimeError("merged checkpoint missing — run "
                               "prepare_merged first")
        prompts = _short_prompts()
        cells_wanted = _stage_cells("fp8")
        manifest = _env_manifest("L4")
        manifest["merged_checkpoint"] = MERGED_DIR
        timings, cells, evals, artifacts = {}, {}, {}, []
        for served, quant, keys in (
            ("qwen3-8b-tuned-merged", None,
             ("merged_bf16", "tuned_qwen3_8b_merged")),
            ("qwen3-8b-tuned-fp8", "fp8",
             ("fp8", "tuned_qwen3_8b_fp8")),
        ):
            model_key, system_name = keys
            extra = ["--quantization", quant] if quant else []
            cmd = _plain_cmd(str(merged_dir), served, extra)
            manifest[f"serve_command_{model_key}"] = " ".join(cmd)
            t_server = time.time()
            proc, log_path = _start_server(cmd)
            timings[f"server_start_{model_key}_s"] = round(
                time.time() - t_server, 1)
            try:
                import load_harness
                load_harness.run_load(ENDPOINT, served,
                                      prompts["short"][:2], 1)  # warmup
                subset = [c for c in cells_wanted
                          if c["model_key"] == model_key]
                cells.update(_run_cells(stage, subset, prompts, artifacts))
                evals[system_name] = _run_frozen_eval(
                    stage, served, system_name, artifacts)
            finally:
                _stop_server(proc, log_path)
        return _finish(stage, manifest, timings, cells, evals,
                       artifacts, t0)
    except Exception:
        return _fail(stage, traceback.format_exc())


# ---------------------------------------------------------------------
# Stages: awq_quantize + awq serve, L4
# ---------------------------------------------------------------------

@app.function(image=quant_image, gpu="L4", timeout=3600,
              volumes={HF_CACHE: volume})
def awq_quantize() -> str:
    """AWQ-quantize the merged tuned checkpoint with llm-compressor.

    Calibration: the first 512 SFT train prompts from
    dataset/train.jsonl (the adapter's own v1 training data),
    chat-rendered. The frozen eval data is never used for
    calibration — that would contaminate the quality check the
    awq stage grades.
    """
    import traceback
    stage = "awq_quantize"
    t0 = time.time()
    try:
        os.environ["HF_HOME"] = HF_CACHE
        merged_dir = Path(HF_CACHE) / MERGED_DIR
        if not (merged_dir / "config.json").exists():
            raise RuntimeError("merged checkpoint missing — run "
                               "prepare_merged first")
        out_dir = Path(HF_CACHE) / AWQ_DIR
        import llmcompressor
        import torch
        import transformers
        from transformers import AutoTokenizer
        versions = {"llmcompressor": llmcompressor.__version__,
                    "torch": torch.__version__,
                    "transformers": transformers.__version__}
        print(f"versions: {versions}", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(str(merged_dir))
        texts = []
        with open("/repo/dataset/train.jsonl") as fh:
            for line in fh:
                record = json.loads(line)
                texts.append(tokenizer.apply_chat_template(
                    record["messages"], tokenize=False))
                if len(texts) >= 512:
                    break
        print(f"calibration: {len(texts)} SFT train prompts", flush=True)

        from datasets import Dataset
        from llmcompressor import oneshot
        from llmcompressor.modifiers.awq import AWQModifier
        recipe = AWQModifier(targets="Linear", scheme="W4A16_ASYM",
                             ignore=["lm_head"])
        dataset = Dataset.from_dict({"text": texts})
        print("awq_quantize: oneshot start", flush=True)
        oneshot(model=str(merged_dir), dataset=dataset, recipe=recipe,
                output_dir=str(out_dir), num_calibration_samples=512,
                max_seq_length=1024)
        print("awq_quantize: oneshot done", flush=True)
        # Ensure tokenizer files travel with the checkpoint.
        for name in ("tokenizer.json", "tokenizer_config.json",
                     "vocab.json", "merges.txt",
                     "special_tokens_map.json", "chat_template.jinja"):
            src, dst = merged_dir / name, out_dir / name
            if src.exists() and not dst.exists():
                dst.write_bytes(src.read_bytes())
        volume.commit()
        files = sorted(p.name for p in out_dir.iterdir())
        manifest = {
            "input_checkpoint": MERGED_DIR,
            "output_dir": AWQ_DIR,
            "method": ("llm-compressor oneshot, AWQModifier "
                       "(targets=Linear, scheme=W4A16_ASYM, "
                       "ignore=[lm_head]), 512 calibration samples, "
                       "max_seq_length 1024"),
            "calibration_data": ("dataset/train.jsonl first 512 "
                                 "records, chat-rendered — SFT train "
                                 "data, NOT eval data"),
            "versions": versions,
            "files": files,
        }
        return _finish(stage, manifest,
                       {"container_s": round(time.time() - t0, 1)},
                       {}, {}, [], t0)
    except Exception:
        return _fail(stage, traceback.format_exc())


@app.function(image=vllm_image, gpu="L4", timeout=2700,
              volumes={HF_CACHE: volume})
def awq_stage() -> str:
    import traceback
    stage = "awq"
    t0 = time.time()
    try:
        _setup_paths()
        awq_dir = Path(HF_CACHE) / AWQ_DIR
        if not (awq_dir / "config.json").exists():
            raise RuntimeError("AWQ checkpoint missing — run "
                               "awq_quantize first")
        prompts = _short_prompts()
        manifest = _env_manifest("L4")
        manifest["awq_checkpoint"] = AWQ_DIR
        cmd = _plain_cmd(str(awq_dir), "qwen3-8b-tuned-awq")
        manifest["serve_command_awq"] = " ".join(cmd)
        timings, artifacts = {}, []
        t_server = time.time()
        proc, log_path = _start_server(cmd)
        timings["server_start_awq_s"] = round(time.time() - t_server, 1)
        try:
            import load_harness
            load_harness.run_load(ENDPOINT, "qwen3-8b-tuned-awq",
                                  prompts["short"][:2], 1)  # warmup
            cells = _run_cells(stage, _stage_cells("awq"), prompts,
                               artifacts)
            evals = {"tuned_qwen3_8b_awq": _run_frozen_eval(
                stage, "qwen3-8b-tuned-awq", "tuned_qwen3_8b_awq",
                artifacts)}
        finally:
            _stop_server(proc, log_path)
        return _finish(stage, manifest, timings, cells, evals,
                       artifacts, t0)
    except Exception:
        return _fail(stage, traceback.format_exc())


# ---------------------------------------------------------------------
# Stage: prefix caching off vs on, L4
# ---------------------------------------------------------------------

@app.function(image=vllm_image, gpu="L4", timeout=3600,
              volumes={HF_CACHE: volume})
def prefix_stage() -> str:
    import subprocess
    import traceback
    stage = "prefix"
    t0 = time.time()
    try:
        _setup_paths()
        import load_harness
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_8B)

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text))

        prompts = {"shared_prefix": load_harness.shared_prefix_prompts(
            load_harness.PHASE7_REQUESTS["shared_prefix"],
            count_tokens=count_tokens)}
        counts = [_chat_token_count(tokenizer, p)
                  for p in prompts["shared_prefix"]]
        rendered = [tokenizer.apply_chat_template(p, tokenize=False)
                    for p in prompts["shared_prefix"][:2]]
        common = os.path.commonprefix(rendered)
        manifest = _env_manifest("L4")
        manifest["prompt_profile"] = {
            "n_prompts": len(counts),
            "prompt_tokens_mean": round(sum(counts) / len(counts), 1),
            "prompt_tokens_min": min(counts),
            "prompt_tokens_max": max(counts),
            "shared_prefix_tokens_first_two": len(tokenizer.encode(common)),
            "note": ("Prompts differ only in the trailing question; "
                     "the shared token prefix is the system prompt + "
                     "the full ~4.4K-token context + Role line."),
        }
        # NOTE (deviation, see PHASE7_REPORT): `vllm serve --help`
        # in 0.34 prints only frontend args, so flag discovery via
        # help text failed in the first attempt — both arms ran with
        # the V1 default (caching ON) and produced identical numbers.
        # The flags come from a single add_argument with
        # BooleanOptionalAction in vllm/engine/arg_utils.py (verified
        # by grepping the installed package): --enable-prefix-caching
        # / --no-enable-prefix-caching. The effective setting is
        # verified from the engine config in the server log and the
        # stage FAILS LOUDLY if it does not match the intended arm.
        timings, cells, artifacts = {}, {}, []
        for mode, flag, expected in (
            ("off", "--no-enable-prefix-caching", "False"),
            ("on", "--enable-prefix-caching", "True"),
        ):
            cmd = _plain_cmd(MODEL_8B, "qwen3-8b-base", [flag])
            manifest[f"serve_command_prefix_{mode}"] = " ".join(cmd)
            t_server = time.time()
            proc, log_path = _start_server(cmd)
            timings[f"server_start_prefix_{mode}_s"] = round(
                time.time() - t_server, 1)
            try:
                log_text = Path(log_path).read_text(errors="replace")
                found = re.findall(r"enable_prefix_caching=(\w+)",
                                   log_text)
                manifest[f"prefix_effective_setting_{mode}"] = found
                if not found or found[0] != expected:
                    raise RuntimeError(
                        f"prefix {mode}: engine log reports "
                        f"enable_prefix_caching={found}, expected "
                        f"{expected} — refusing to publish a false "
                        "comparison")
                load_harness.run_load(ENDPOINT, "qwen3-8b-base",
                                      prompts["shared_prefix"][:2], 1)
                subset = [c for c in _stage_cells("prefix")
                          if c["model_key"] == f"prefix_{mode}"]
                cells.update(_run_cells(stage, subset, prompts, artifacts))
            finally:
                _stop_server(proc, log_path)
        return _finish(stage, manifest, timings, cells, {}, artifacts, t0)
    except Exception:
        return _fail(stage, traceback.format_exc())


# ---------------------------------------------------------------------
# Stage: 32B serving cells, A100-80GB
# ---------------------------------------------------------------------

@app.function(image=vllm_image, gpu="A100-80GB", timeout=3600,
              volumes={HF_CACHE: volume})
def cells_32b() -> str:
    import traceback
    stage = "serve32"
    t0 = time.time()
    try:
        _setup_paths()
        snapshots = sorted(
            (Path(HF_CACHE) / "hub" / "models--Qwen--Qwen3-32B"
             / "snapshots").glob("*"))
        snapshot = next((s for s in snapshots
                         if (s / "config.json").exists()), None)
        if snapshot is None:
            raise RuntimeError("Qwen3-32B snapshot not found in the "
                               "volume HF cache")
        adapter_dir = Path(HF_CACHE) / ADAPTER_32B_VOLUME
        if not (adapter_dir / "adapter_config.json").exists():
            raise RuntimeError(f"Phase 6 adapter not found at {adapter_dir}")
        prompts = _short_prompts()
        manifest = _env_manifest("A100-80GB")
        manifest["model_snapshot"] = str(snapshot)
        manifest["adapter"] = {
            "name": "qwen3-32b-qlora-v1",
            "volume_path": ADAPTER_32B_VOLUME,
            "served_as": "qwen3-32b-tuned",
            "mode": "LoRA module alongside the base model; NOT merged",
        }
        cmd = _plain_cmd(str(snapshot), "qwen3-32b-base",
                         ["--enable-lora", "--lora-modules",
                          f"qwen3-32b-tuned={adapter_dir}"],
                         max_model_len=6144, gpu_mem=0.92)
        manifest["serve_command_32b"] = " ".join(cmd)
        timings, artifacts = {}, []
        t_server = time.time()
        proc, log_path = _start_server(cmd)
        timings["server_start_32b_s"] = round(time.time() - t_server, 1)
        manifest["gpu_memory_used_mib_after_start"] = _gpu_mem_mib()
        try:
            import load_harness
            for name in ("qwen3-32b-base", "qwen3-32b-tuned"):
                load_harness.run_load(ENDPOINT, name,
                                      prompts["short"][:2], 1)
            cells = _run_cells(stage, _stage_cells("serve32"), prompts,
                               artifacts)
        finally:
            _stop_server(proc, log_path)
        return _finish(stage, manifest, timings, cells, {}, artifacts, t0)
    except Exception:
        return _fail(stage, traceback.format_exc())


# ---------------------------------------------------------------------
# Stage: SIMULATED traffic soak, L4
# ---------------------------------------------------------------------

TRAFFIC_RATE_PER_S = 1.0
TRAFFIC_HORIZON_S = 1800.0
TRAFFIC_LONG_FRACTION = 0.15


@app.function(image=vllm_image, gpu="L4", timeout=3600,
              volumes={HF_CACHE: volume})
def traffic_stage() -> str:
    """SIMULATED production-shaped traffic — synthetic Poisson load
    against the LoRA-served tuned 8B. No real users exist."""
    import random
    import traceback
    stage = "traffic"
    t0 = time.time()
    try:
        _setup_paths()
        import load_harness
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(MODEL_8B)

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text))

        short = load_harness.eval_prompts(
            load_harness.PHASE3_REQUESTS["short"])
        long = load_harness.long_context_prompts(
            load_harness.PHASE3_REQUESTS["long"], count_tokens=count_tokens)
        arrivals = load_harness.poisson_arrivals(
            10000, TRAFFIC_RATE_PER_S, seed=42,
            horizon_s=TRAFFIC_HORIZON_S)
        rng = random.Random(123)
        jobs, counters = [], {"short": 0, "long": 0}
        for at in arrivals:
            profile = ("long" if rng.random() < TRAFFIC_LONG_FRACTION
                       else "short")
            pool = long if profile == "long" else short
            messages = pool[counters[profile] % len(pool)]
            counters[profile] += 1
            jobs.append({"arrival_s": at, "model": "qwen3-8b-tuned",
                         "messages": messages, "profile": profile})
        print(f"traffic plan: {len(jobs)} jobs over "
              f"{TRAFFIC_HORIZON_S:.0f}s ({counters})", flush=True)

        adapter_dir = Path(HF_CACHE) / ADAPTER_8B_VOLUME
        import sys
        sys.path.insert(0, "/repo/serve")
        import serve_vllm
        config = serve_vllm.load_config(
            Path("/repo/serve/configs/tuned_qwen3_8b.yaml"))
        config["server"]["lora_modules"] = [
            f"qwen3-8b-tuned={adapter_dir}"]
        cmd = serve_vllm.render_command(config)
        import shutil
        cmd[0] = shutil.which("vllm") or "vllm"
        manifest = _env_manifest("L4")
        manifest["serve_command"] = " ".join(cmd)
        manifest["traffic"] = {
            "label": ("SIMULATED production-shaped traffic — "
                      "synthetic Poisson arrivals against a local "
                      "vLLM server; no real users, no production "
                      "system"),
            "rate_per_s": TRAFFIC_RATE_PER_S,
            "horizon_s": TRAFFIC_HORIZON_S,
            "long_fraction": TRAFFIC_LONG_FRACTION,
            "n_jobs": len(jobs),
            "mix_counts": counters,
            "seed_arrivals": 42, "seed_mix": 123,
            "max_tokens": 256,
            "slo_budgets": load_harness.TRAFFIC_SLO,
        }
        timings = {}
        t_server = time.time()
        proc, log_path = _start_server(cmd)
        timings["server_start_s"] = round(time.time() - t_server, 1)
        try:
            load_harness.run_load(ENDPOINT, "qwen3-8b-tuned",
                                  short[:2], 1)  # warmup, not in records
            t_soak = time.time()
            records, wall_ms = load_harness.run_open_load(
                ENDPOINT, jobs, max_in_flight=192, max_tokens=256)
            timings["soak_wall_s"] = round(time.time() - t_soak, 1)
        finally:
            _stop_server(proc, log_path)
        summary = load_harness.summarize_traffic(records, wall_ms)
        payload = {
            "cell": "phase7_traffic_tuned8b",
            "label": ("Phase 7 SIMULATED traffic test — see "
                      "PHASE7_REPORT.md. Synthetic load only; no "
                      "real users exist."),
            "environment_manifest": "results/phase7_run_manifest.json",
            "config": manifest["traffic"],
            "summary": summary,
            "records": records,
        }
        out_dir = _stage_dir(stage)
        out_dir.mkdir(parents=True, exist_ok=True)
        name = "phase7_traffic_tuned8b.json"
        (out_dir / name).write_text(
            json.dumps(payload, indent=1, sort_keys=True) + "\n")
        volume.commit()
        artifacts = [{"volume": f"phase7_out/{stage}/{name}",
                      "local": f"bench/raw/{name}"}]
        extra = {"traffic_summary": summary}
        print(f"traffic done: n={summary['overall']['n_requests']} "
              f"errors={summary['overall']['n_errors']} "
              f"lat_p50={summary['overall']['latency_p50_ms']:.0f}ms "
              f"lat_p95={summary['overall']['latency_p95_ms']:.0f}ms",
              flush=True)
        return _finish(stage, manifest, timings, {}, {}, artifacts, t0,
                       extra=extra)
    except Exception:
        return _fail(stage, traceback.format_exc())
