"""SageMaker entry point for twin2k-slm.

Runs inside the training container. Wires SageMaker's mount points into the
repo layout the pipeline expects, then runs src.run + src.grade for one
condition:

  /opt/ml/input/data/processed  ->  data/processed          (input channel)
  /opt/ml/checkpoints/runs      ->  runs/                   (spot-safe resume)
  /opt/ml/model                 <-  runs/{run_id}, results/  (uploaded to S3)

Configured via environment variables set by sagemaker_submit.py:
  CONDITION (required), BACKEND, LIMIT_PERSONAS, LIMIT_ITEMS, HF_TOKEN
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    condition = os.environ["CONDITION"]
    backend = os.environ.get("BACKEND", "vllm")

    # The DLC base image ships flash-attn compiled against ITS torch (2.4);
    # installing vllm upgrades torch (2.13), leaving that .so ABI-broken —
    # vLLM imports it if present and dies on `undefined symbol`. Remove the
    # stale binaries; vLLM falls back to its own freshly-installed backend.
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", "flash-attn", "transformer-engine"],
        check=False,
    )

    channel = Path("/opt/ml/input/data/processed")
    processed = ROOT / "data" / "processed"
    if channel.exists() and not processed.exists():
        processed.parent.mkdir(parents=True, exist_ok=True)
        processed.symlink_to(channel)

    # On spot, keep runs/ inside the checkpoint dir: SageMaker syncs it to S3
    # continuously, so an interrupted job resumes from raw.jsonl on restart.
    ckpt = Path("/opt/ml/checkpoints")
    runs = ROOT / "runs"
    if ckpt.exists() and not runs.exists():
        (ckpt / "runs").mkdir(parents=True, exist_ok=True)
        runs.symlink_to(ckpt / "runs")
    runs.mkdir(exist_ok=True)

    # price the cost ledger for this instance (config.yaml ships with null)
    if os.environ.get("GPU_HOURLY_USD"):
        cfg_path = ROOT / "config.yaml"
        cfg = cfg_path.read_text().replace(
            "gpu_hourly_usd: null", f"gpu_hourly_usd: {os.environ['GPU_HOURLY_USD']}"
        )
        cfg_path.write_text(cfg)

    # --models runs a ladder sequentially in one job; --model is the 1-element case
    models = [m.strip() for m in os.environ.get(
        "MODELS", os.environ.get("MODEL", "")).split(",") if m.strip()] or [None]
    model_dir = Path("/opt/ml/model")

    def save(run_id=None):
        """Checkpoint outputs to the S3-bound model dir. Called after every
        stage so a crash mid-ladder never loses a finished model's work."""
        if not model_dir.exists():
            return
        if run_id:
            shutil.copytree(runs / run_id, model_dir / "runs" / run_id, dirs_exist_ok=True)
        for extra in ("reflections", "routing", "results"):
            src = ROOT / extra
            if src.exists():
                shutil.copytree(src, model_dir / extra, dirs_exist_ok=True)

    failures = []
    for model in models:
        cmd = [sys.executable, "-m", "src.run", "--condition", condition, "--backend", backend,
               "--personas", os.environ.get("PERSONAS", "pilot")]
        if model:
            cmd += ["--model", model]
        for flag, var in (("--limit-personas", "LIMIT_PERSONAS"), ("--limit-items", "LIMIT_ITEMS")):
            if os.environ.get(var):
                cmd += [flag, os.environ[var]]
        before = {p.name for p in runs.iterdir() if p.is_dir()}
        try:
            sh(cmd)
        except subprocess.CalledProcessError:
            # one model failing (e.g. OOM) must not kill the rest of the ladder
            failures.append(model or "default")
            save()
            continue
        new_dirs = sorted((p for p in runs.iterdir() if p.is_dir()),
                          key=lambda p: p.stat().st_mtime)
        run_id = next((p.name for p in reversed(new_dirs) if p.name not in before),
                      new_dirs[-1].name)

        # Checkpoint the raw run BEFORE grading: inference is the expensive
        # part, and a grading crash must never cost us the raw.jsonl.
        save(run_id)
        try:
            sh([sys.executable, "-m", "src.grade", "--run-id", run_id])
        except subprocess.CalledProcessError:
            failures.append(f"{model or 'default'} (grade)")
        save(run_id)

    if failures:
        print(f"LADDER INCOMPLETE — failed: {failures}", flush=True)
        sys.exit(1)  # mark the job Failed so nobody mistakes a partial ladder for done


if __name__ == "__main__":
    main()
