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

    cmd = [sys.executable, "-m", "src.run", "--condition", condition, "--backend", backend]
    if os.environ.get("MODEL"):
        cmd += ["--model", os.environ["MODEL"]]
    for flag, var in (("--limit-personas", "LIMIT_PERSONAS"), ("--limit-items", "LIMIT_ITEMS")):
        if os.environ.get(var):
            cmd += [flag, os.environ[var]]
    sh(cmd)

    run_dirs = sorted((p for p in runs.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    run_id = run_dirs[-1].name

    # Copy the raw run to the model dir BEFORE grading: inference is the
    # expensive part, and a grading crash must never cost us the raw.jsonl.
    model_dir = Path("/opt/ml/model")
    if model_dir.exists():
        shutil.copytree(runs / run_id, model_dir / "runs" / run_id, dirs_exist_ok=True)
        # reflections/routing caches were (re)generated here for this model —
        # ship them home so later runs and local inspection reuse them
        for cache in ("reflections", "routing"):
            src = ROOT / cache
            if src.exists():
                shutil.copytree(src, model_dir / cache, dirs_exist_ok=True)

    sh([sys.executable, "-m", "src.grade", "--run-id", run_id])

    if model_dir.exists():
        shutil.copytree(runs / run_id, model_dir / "runs" / run_id, dirs_exist_ok=True)
        results = ROOT / "results"
        if results.exists():
            shutil.copytree(results, model_dir / "results", dirs_exist_ok=True)


if __name__ == "__main__":
    main()
