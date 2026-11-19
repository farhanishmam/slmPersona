#!/usr/bin/env python3
"""Run the persona-enrichment A100 campaign on a Colab VM started by the Colab CLI.

The steps and commands are the same as in
notebooks/colab/twin2k_persona_enrichment_a100.ipynb (cells 2-12). This script
runs them as one background process, so the campaign needs no open browser tab
and no open `colab exec` call. It prints every step to stdout and writes the
current state to <root>/logs/status.json.

    python3 colab_campaign.py --root /content/drive/MyDrive/twin2k-slm-colab-a100 \
        --stages setup smoke --models Qwen/Qwen3-0.6B

Differences from the notebook:
  - The code comes from a git bundle of pipeline/matrix-fix-reruns (uploaded by
    the CLI), not from a GitHub clone, so no token is needed. The commit is the same.
  - The subprocesses do not inherit Colab's PYTHONPATH / PYTHONHOME / MPLBACKEND,
    so nothing from Colab's own Python can enter the locked 3.12 environment.
"""

import argparse
import datetime
import json
import os
import pathlib
import subprocess
import sys
import time
import traceback

REPO_URL = "https://github.com/farhanishmam/slmPersona.git"
BRANCH = "pipeline/matrix-fix-reruns"
CODE_COMMIT = "f424ceee5f6f5bd6fc1e6a25775a169cdd46a2db"  # the Python 3.12 lock fix
CAMPAIGN = "colab-a100-v1"
EXPECTED_GPU = "A100"
METHOD = "rich_self_report_grounding_summary"  # persona enrichment (Park et al. 2024)
BASELINE = "persona_summary_zero_shot"

BUNDLE = pathlib.Path("/content/slmPersona.bundle")
REPO = pathlib.Path("/content/slmPersona")
VENV = pathlib.Path("/content/venv")
PY = str(VENV / "bin" / "python")
LOCK = REPO / "container" / "requirements.lock"

LEAKY_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "MPLBACKEND")
ENV = {k: v for k, v in os.environ.items() if k not in LEAKY_ENV}
ENV.update({"EXPECTED_GPU": EXPECTED_GPU, "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
# Commands that use the venv's Python run as in an activated venv: flashinfer's
# JIT warmup calls the `ninja` executable, which the lock installs in venv/bin.
VENV_ENV = {**ENV, "VIRTUAL_ENV": str(VENV), "PATH": f"{VENV / 'bin'}:{ENV.get('PATH', '')}"}

ROOT: pathlib.Path = None  # set in main()
STATUS: dict = {}


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def status(**kw):
    STATUS.update(kw, updated_utc=now())
    path = ROOT / "logs" / "status.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATUS, indent=2) + "\n")
    tmp.replace(path)


def sh(cmd, check=True, cwd=REPO):
    cmd = [str(c) for c in cmd]
    print(f"[{now()}] + {' '.join(cmd)}", flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, env=VENV_ENV if cmd[0] == PY else ENV,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"command failed with exit code {rc}: {' '.join(cmd)}" +
                           (" (stopped early; start the stage again to resume)" if rc == 75 else ""))
    return rc


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def run_id(model, condition, tag=None):
    return f"{model.split('/')[-1].lower()}_{condition}_{tag or CAMPAIGN}"


def link_run(rid):
    """runs/<rid> in the clone is a symlink to the campaign root (git ignores it)."""
    target = ROOT / "runs" / rid
    target.mkdir(parents=True, exist_ok=True)
    link = REPO / "runs" / rid
    if link.is_symlink() and (not link.exists() or link.resolve() != target.resolve()):
        link.unlink()  # an earlier stage ran with another --root
    if not link.exists():
        link.symlink_to(target, target_is_directory=True)


def complete(rid):
    path = ROOT / "runs" / rid / "progress.json"
    return path.exists() and json.loads(path.read_text()).get("complete") is True


def generate(model, condition, rid, extra=(), reflections=None, allow_env_change=False):
    link_run(rid)
    if complete(rid):
        print(f"{rid}: complete, skipping generation", flush=True)
        return
    status(run_id=rid, step="generate")
    cmd = [PY, "-m", "src.run", "--condition", condition, "--backend", "vllm", "--model", model,
           "--personas", "all", "--run-id", rid, *extra]
    if condition == METHOD:
        cmd += ["--reflection-cache-dir", reflections or (ROOT / "reflections"), "--fresh-routing"]
    if allow_env_change:
        cmd += ["--allow-env-change"]
    sh(cmd)


def score(rid, allow_missing=False):
    status(run_id=rid, step="score")
    sh([PY, "-m", "src.score_v6", "--run-id", rid, "--results-dir", ROOT / "results",
        *(["--allow-missing"] if allow_missing else [])])


# -- stages ------------------------------------------------------------------

def stage_setup(args):
    # notebook cell 2: one A100
    gpus = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True
    ).strip().splitlines()
    print("GPU:", gpus, flush=True)
    print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout, flush=True)
    if len(gpus) != 1 or EXPECTED_GPU.lower() not in gpus[0].lower():
        raise RuntimeError(f"Expected one {EXPECTED_GPU}; got {gpus}")
    status(gpu=gpus)

    # notebook cell 3: the pinned code (from the uploaded bundle instead of GitHub)
    if not (REPO / ".git").exists():
        subprocess.run(["git", "clone", "--quiet", "--branch", BRANCH, str(BUNDLE), str(REPO)], check=True)
        git("remote", "set-url", "origin", REPO_URL)
    git("fetch", "--quiet", str(BUNDLE), BRANCH)  # a newer bundle may carry the pinned commit
    git("checkout", "--quiet", CODE_COMMIT)
    assert git("rev-parse", "HEAD") == CODE_COMMIT, "clone is not at the pinned commit"
    assert git("status", "--porcelain") == "", "the clone has changes; runs refuse a dirty checkout"
    print("code:", CODE_COMMIT, flush=True)

    # notebook cell 4: isolated Python 3.12 environment from the team lock
    status(step="venv")
    if not pathlib.Path(PY).exists():
        sh([sys.executable, "-m", "pip", "install", "--quiet", "uv==0.11.19"], cwd="/content")
        sh([sys.executable, "-m", "uv", "venv", VENV, "--python", "3.12.13"], cwd="/content")
        sh([sys.executable, "-m", "uv", "pip", "sync", "--require-hashes", "--python", PY, LOCK],
           cwd="/content")
    sh([PY, "-c", "import pathlib, sagemaker_entry; "
        "sagemaker_entry.verify_lock(pathlib.Path('container/requirements.lock'))"])
    # does the locked torch build run on this VM's driver?
    sh([PY, "-c", "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
        "'available', torch.cuda.is_available()); print(torch.cuda.get_device_name(0)); "
        "x = torch.ones(1024, 1024, device='cuda', dtype=torch.float16); print('matmul ok', float((x @ x)[0, 0]))"])

    # notebook cell 6: data on the campaign root
    status(step="data")
    data_link = REPO / "data"
    if data_link.is_symlink() and (not data_link.exists()
                                   or data_link.resolve() != (ROOT / "data").resolve()):
        data_link.unlink()  # an earlier stage ran with another --root
    if not data_link.exists():
        data_link.symlink_to(ROOT / "data", target_is_directory=True)
    sh([PY, "scripts/fetch_data.py"])
    needed = ["personas.parquet", "items.parquet", "truth.parquet", "pilot_pids.json", "v6_requests.parquet"]
    if not all((ROOT / "data" / "processed" / n).exists() for n in needed):
        sh([PY, "-m", "src.data"])
    print("processed:", sorted(p.name for p in (ROOT / "data" / "processed").iterdir()), flush=True)
    sh([PY, "-c", "import hashlib, pathlib\n"
        "for p in sorted(pathlib.Path('data/processed').iterdir()):\n"
        "    print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)"])


def stage_smoke(args):
    # notebook cell 8
    model = args.models[0]
    for condition in [METHOD, BASELINE]:
        rid = run_id(model, condition, f"smoke-{CAMPAIGN}")
        generate(model, condition, rid, extra=["--limit-personas", "2", "--limit-items", "6"],
                 reflections=ROOT / "reflections_smoke", allow_env_change=args.allow_env_change)
        score(rid, allow_missing=True)


def stage_full(args):
    # notebook cell 10
    for model in args.models:
        for condition in [METHOD, BASELINE]:
            rid = run_id(model, condition)
            generate(model, condition, rid, allow_env_change=args.allow_env_change)
            if complete(rid):
                score(rid)
            stage_summary(args)


def stage_tables(args):
    # notebook cell 11
    ready = [m for m in args.models if complete(run_id(m, METHOD)) and complete(run_id(m, BASELINE))]
    if not ready:
        print("No model has both runs complete yet.", flush=True)
        return
    out = ROOT / "results" / f"final_analysis_{CAMPAIGN}"
    cmd = [PY, "scripts/v6_tables.py", "--results-dir", ROOT / "results", "--out", out,
           "--contrast", "grounded:zero_shot"]
    for m in ready:
        cmd += ["--run", f"grounded={run_id(m, METHOD)}", "--run", f"zero_shot={run_id(m, BASELINE)}"]
    sh(cmd)
    print((out / "main_results_grounded_minus_zero_shot.md").read_text(), flush=True)
    print((out / "environment_check.csv").read_text(), flush=True)


def stage_summary(args):
    # notebook cell 12
    rows = []
    for model in args.models:
        for condition in [METHOD, BASELINE]:
            run = ROOT / "runs" / run_id(model, condition)
            prov = run / "provenance.jsonl"
            if not prov.exists():
                continue
            lines = prov.read_text().splitlines()
            first = json.loads(lines[0])
            cost = json.loads((run / "cost.json").read_text())["total"] if (run / "cost.json").exists() else {}
            rows.append({"run_id": run.name, "complete": complete(run.name), "sessions": len(lines),
                         "commit": first["git"]["commit"][:12], "gpu": [g["name"] for g in first["gpu"]],
                         "gpu_hours": cost.get("gpu_hours")})
            print(rows[-1], flush=True)
    status(runs=rows)


STAGES = {"setup": stage_setup, "smoke": stage_smoke, "full": stage_full,
          "tables": stage_tables, "summary": stage_summary}


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="campaign folder (Drive when mounted)")
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), required=True)
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3-0.6B"])
    ap.add_argument("--allow-env-change", action="store_true")
    args = ap.parse_args()
    ROOT = pathlib.Path(args.root)
    for sub in ("data", "runs", "results", "reflections", "reflections_smoke", "logs"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    STATUS.update(json.loads((ROOT / "logs" / "status.json").read_text())
                  if (ROOT / "logs" / "status.json").exists() else {})
    status(state="running", stages=args.stages, models=args.models, pid=os.getpid(), started_utc=now(),
           error=None, stage=None, step=None, run_id=None)
    t0 = time.time()
    try:
        for name in args.stages:
            status(stage=name, step=None, run_id=None)
            print(f"\n===== stage {name} ({now()}) =====", flush=True)
            STAGES[name](args)
    except BaseException as e:  # noqa: BLE001 - record every failure, then exit non-zero
        traceback.print_exc()
        status(state="failed", error=f"{type(e).__name__}: {e}", hours=round((time.time() - t0) / 3600, 3))
        sys.exit(1)
    status(state="done", stage=None, step=None, run_id=None, hours=round((time.time() - t0) / 3600, 3))
    print(f"\n===== all stages done ({now()}) =====", flush=True)


if __name__ == "__main__":
    main()
