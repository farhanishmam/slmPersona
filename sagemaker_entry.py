"""SageMaker entry point for twin2k-slm.

Runs inside the training container. The image's Python (3.11) only starts this
script: main() first builds a Python 3.12.13 venv from container/requirements.lock
with uv and runs this script again in that venv (the lock needs 3.12, see
container/requirements.in). Then it wires SageMaker's mount points into the
repo layout the pipeline expects, and runs src.run + src.grade for one
condition:

  /opt/ml/input/data/processed  ->  data/processed          (input channel)
  /opt/ml/checkpoints/runs      ->  runs/                   (spot-safe resume)
  /opt/ml/model                 <-  runs/{run_id}, results/  (uploaded to S3)

Configured via environment variables set by sagemaker_submit.py:
  CONDITION (required), BACKEND, LIMIT_PERSONAS, LIMIT_ITEMS, HF_TOKEN,
  REQUIREMENTS_LOCKED (0 installs container/requirements.in, otherwise the lock)
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# The venv uses the same versions as the Colab campaign (notebooks/colab/cli/prebuild.sh).
VENV = Path("/opt/twin2k-venv")
PYTHON = "3.12.13"  # Jay's baseline notebooks
UV = "uv==0.11.19"
# The toolkit's PYTHONPATH lists the image's 3.11 stdlib and site-packages.
LEAKY_ENV = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "MPLBACKEND")


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def requirements_locked() -> bool:
    """The exact lock, unless the job sets REQUIREMENTS_LOCKED=0 (smoke tests only)."""
    return os.environ.get("REQUIREMENTS_LOCKED", "1") != "0"


def venv_commands(locked: bool) -> list[list[str]]:
    """Build the venv with the image's Python: the same commands as the Colab prebuild.sh."""
    uv, py = [sys.executable, "-m", "uv"], str(VENV / "bin" / "python")
    if locked:
        install = ["pip", "sync", "--require-hashes", "--python", py, "container/requirements.lock"]
    else:
        install = ["pip", "install", "--python", py, "-r", "container/requirements.in"]
    return [[sys.executable, "-m", "pip", "install", "--quiet", UV],
            uv + ["venv", str(VENV), "--python", PYTHON],
            uv + install]


def venv_environment(environ) -> dict:
    """The job's environment without the image's Python paths. venv/bin comes first on
    PATH, because flashinfer's JIT warmup calls `ninja`, which the lock installs there."""
    env = {k: v for k, v in environ.items() if k not in LEAKY_ENV}
    env.update(VIRTUAL_ENV=str(VENV), PATH=f"{VENV / 'bin'}{os.pathsep}{environ.get('PATH', '')}")
    return env


def enter_venv() -> None:
    """Return in the venv. Otherwise build it and run this script again in it.

    The venv holds only the lock. It does not see the image's packages, such as
    the flash-attn that the image built for its own torch 2.4.
    """
    if Path(sys.prefix).resolve() == VENV.resolve():
        return
    if os.environ.get("VIRTUAL_ENV") == str(VENV):  # the second run did not start in the venv
        raise SystemExit(f"expected to run in {VENV}, but sys.prefix is {sys.prefix}")
    for cmd in venv_commands(requirements_locked()):
        sh(cmd)
    py = str(VENV / "bin" / "python")
    sys.stdout.flush()
    os.execve(py, [py, str(Path(__file__).resolve()), *sys.argv[1:]], venv_environment(os.environ))


def verify_lock(lock: Path) -> None:
    """Fail before GPU work unless every pin in the lock is installed exactly."""
    import importlib.metadata
    import re

    wrong = []
    for line in lock.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;\\]+)", line)
        if not m:
            continue
        name, want = m.groups()
        try:
            have = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            have = None
        if have != want:
            wrong.append(f"{name}: want {want}, have {have}")
    if wrong:
        print("LOCK CHECK FAILED — the container does not match container/requirements.lock:", flush=True)
        print("\n".join("  " + w for w in wrong[:40]), flush=True)
        sys.exit(1)
    print(f"lock check passed: {lock.name}", flush=True)


def main():
    enter_venv()
    os.environ.setdefault("SDPA_NO_CUDNN", "1")  # see src/backends._sdpa_priority
    condition = os.environ["CONDITION"]
    backend = os.environ.get("BACKEND", "vllm")

    if requirements_locked():
        verify_lock(ROOT / "container" / "requirements.lock")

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
        if run_id and (runs / run_id).exists():
            shutil.copytree(runs / run_id, model_dir / "runs" / run_id, dirs_exist_ok=True)
        for extra in ("reflections", "routing", "results", "psii_vectors"):
            src = ROOT / extra
            if src.exists():
                shutil.copytree(src, model_dir / extra, dirs_exist_ok=True)

    failures = []
    for model in models:
        if os.environ.get("RUN_DEADLINE_EPOCH") and time.time() >= float(os.environ["RUN_DEADLINE_EPOCH"]) - 600:
            print("BUDGET STOP: insufficient time for another model; completed artifacts are saved", flush=True)
            save()
            break
        if condition.startswith("psii"):
            # PSII: demographic vectors must exist before inference; built
            # in-container (idempotent per attribute) and shipped home by save()
            build = [sys.executable, "scripts/build_psii_vectors.py"]
            if model:
                build += ["--model", model]
            else:
                import yaml
                build += ["--model", yaml.safe_load(open(ROOT / "config.yaml"))["model"]["hf_id"]]
            if os.environ.get("REQUIRE_CACHED_PSII_VECTORS") == "1":
                from src import psii
                import hashlib, json
                short = model.split("/")[-1].lower()
                manifest = json.loads((ROOT / os.environ["PSII_VECTOR_MANIFEST"]).read_text())
                for name, expected in manifest[short].items():
                    path = ROOT / "psii_vectors" / short / name
                    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                        raise RuntimeError(f"Original PSII vector missing or changed: {path.name}")
                print(f"{short}: original PSII vectors verified; skipping regeneration", flush=True)
            else:
                try:
                    sh(build)
                except subprocess.CalledProcessError:
                    failures.append(f"{model or 'default'} (psii vectors)")
                    continue
        cmd = [sys.executable, "-m", "src.run", "--condition", condition, "--backend", backend,
               "--personas", os.environ.get("PERSONAS", "pilot")]
        if model:
            cmd += ["--model", model]
        for flag, var in (("--limit-personas", "LIMIT_PERSONAS"), ("--limit-items", "LIMIT_ITEMS")):
            if os.environ.get(var):
                cmd += [flag, os.environ[var]]
        if os.environ.get("ITEM_IDS_FILE"):
            cmd += ["--item-ids-file", os.environ["ITEM_IDS_FILE"]]
        if os.environ.get("FRESH_ROUTING") == "1":
            cmd += ["--fresh-routing"]
        if os.environ.get("REQUIRE_CACHED_REFLECTIONS") == "1":
            cmd += ["--require-cached-reflections"]
        if os.environ.get("REFLECTION_CACHE_DIR"):
            cmd += ["--reflection-cache-dir", os.environ["REFLECTION_CACHE_DIR"]]
        explicit_run_id = None
        if os.environ.get("RUN_TAG"):
            short = model.split("/")[-1].lower() if model else "default"
            explicit_run_id = f"{short}_{condition}_{os.environ['RUN_TAG']}"
            cmd += ["--run-id", explicit_run_id]
        before = {p.name for p in runs.iterdir() if p.is_dir()}
        try:
            sh(cmd)
        except subprocess.CalledProcessError as exc:
            # one model failing (e.g. OOM) must not kill the rest of the ladder
            save(explicit_run_id)
            if exc.returncode == 75:
                print("BUDGET STOP: partial responses safely checkpointed; ending GPU work", flush=True)
                break
            failures.append(model or "default")
            if os.environ.get("STOP_ON_FAILURE") == "1":
                break
            continue
        new_dirs = sorted((p for p in runs.iterdir() if p.is_dir()),
                          key=lambda p: p.stat().st_mtime)
        run_id = explicit_run_id or next((p.name for p in reversed(new_dirs) if p.name not in before),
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
