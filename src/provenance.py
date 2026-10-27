"""Run provenance: which code, packages, GPU and data produced a run.

Every src.run session appends one record to runs/{run_id}/provenance.jsonl
and writes the full package list to runs/{run_id}/environment.txt:

    git      commit, branch, dirty flag (from the checkout, or from the
             GIT_* variables that sagemaker_submit.py sets, since the job's
             source upload has no .git)
    gpu      name, driver and memory of every visible GPU (nvidia-smi)
    python   version and platform
    packages versions of the packages that change model outputs
    data     SHA-256 of the processed inputs the run reads

The fingerprint (commit, GPU names, key package versions, python minor) must
stay the same across the sessions of one run: a spot restart on another GPU
type or after a code change refuses to resume. scripts/v6_tables.py also
refuses to compare runs whose fingerprints differ, because Jay runs every
condition of a contrast "with the same engine and configuration".
"""

from __future__ import annotations

import datetime
import hashlib
import importlib.metadata
import json
import os
import pathlib
import platform
import subprocess
import sys

KEY_PACKAGES = ("torch", "transformers", "vllm", "tokenizers", "numpy", "pandas", "pyarrow",
                "huggingface_hub", "safetensors", "accelerate")
# Packages whose version is part of the comparability fingerprint.
FINGERPRINT_PACKAGES = ("torch", "transformers", "vllm")
DATA_FILES = ("personas.parquet", "items.parquet", "truth.parquet", "v6_requests.parquet")


class EnvironmentMismatch(RuntimeError):
    """Two sessions or two runs that must share an environment do not."""


def _git(root: pathlib.Path, *args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(root: pathlib.Path) -> dict:
    """Commit, branch and dirty flag. Ignored files (data, runs) do not count."""
    commit = _git(root, "rev-parse", "HEAD")
    if commit:
        status = _git(root, "status", "--porcelain")
        return {"commit": commit, "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
                "dirty": bool(status), "dirty_paths": (status or "").splitlines()[:20], "source": "git"}
    if os.environ.get("GIT_COMMIT"):
        return {"commit": os.environ["GIT_COMMIT"], "branch": os.environ.get("GIT_BRANCH"),
                "dirty": os.environ.get("GIT_DIRTY") == "1", "dirty_paths": [], "source": "env"}
    return {"commit": None, "branch": None, "dirty": None, "dirty_paths": [], "source": "unknown"}


def gpu_info() -> list[dict]:
    """Visible GPUs from nvidia-smi; [] on a machine without NVIDIA GPUs."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if out.returncode != 0:
        return []
    gpus = []
    for line in out.stdout.strip().splitlines():
        name, driver, mem = [x.strip() for x in line.rsplit(",", 2)]
        gpus.append({"name": name, "driver": driver, "memory_mib": int(float(mem))})
    return gpus


def packages() -> dict[str, str | None]:
    out = {}
    for name in KEY_PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = None
    return out


def freeze() -> str:
    """Every installed distribution as name==version, sorted (like pip freeze)."""
    seen = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            seen[name.lower()] = f"{name}=={dist.version}"
    return "\n".join(seen[k] for k in sorted(seen)) + "\n"


def data_hashes(processed: pathlib.Path) -> dict[str, str]:
    out = {}
    for name in DATA_FILES:
        path = processed / name
        if path.exists():
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(8 << 20), b""):
                    h.update(chunk)
            out[name] = h.hexdigest()
    return out


def collect(root: pathlib.Path, processed: pathlib.Path) -> dict:
    env_text = freeze()
    return {
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git": git_state(root),
        "gpu": gpu_info(),
        "python": {"version": platform.python_version(), "implementation": platform.python_implementation(),
                   "platform": platform.platform(), "executable": sys.executable},
        "packages": packages(),
        "environment_sha256": hashlib.sha256(env_text.encode()).hexdigest(),
        "data_sha256": data_hashes(processed),
        "data_dir": str(processed.resolve()),
        "_freeze": env_text,
    }


def fingerprint(record: dict) -> dict:
    """The part of a provenance record that must match for comparable results."""
    return {
        "git_commit": (record.get("git") or {}).get("commit"),
        "gpu": sorted(g["name"] for g in record.get("gpu") or []),
        "packages": {k: (record.get("packages") or {}).get(k) for k in FINGERPRINT_PACKAGES},
        "python": ".".join(str((record.get("python") or {}).get("version", "")).split(".")[:2]),
    }


def differences(a: dict, b: dict) -> dict:
    """{field: (a, b)} for fingerprint fields that differ."""
    fa, fb = fingerprint(a), fingerprint(b)
    diff = {}
    for key in fa:
        if key == "packages":
            for pkg in fa[key]:
                if fa[key][pkg] != fb[key][pkg]:
                    diff[f"packages.{pkg}"] = (fa[key][pkg], fb[key][pkg])
        elif fa[key] != fb[key]:
            diff[key] = (fa[key], fb[key])
    return diff


def record_session(run_dir: pathlib.Path, record: dict, allow_change: bool = False) -> dict:
    """Append this session to provenance.jsonl and write environment.txt.

    Refuses (EnvironmentMismatch) when an earlier session of the same run had a
    different fingerprint, unless allow_change. Returns the first session's
    record, which is the run's provenance of record."""
    path = run_dir / "provenance.jsonl"
    earlier = []
    if path.exists():
        earlier = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if earlier:
        diff = differences(earlier[0], record)
        if diff and not allow_change:
            raise EnvironmentMismatch(
                f"{run_dir.name} was started in a different environment: {diff}. A run must not mix "
                "code versions, GPU types or engine versions. Start a new run_id, or pass "
                "--allow-env-change to record the change and continue."
            )
        record = {**record, "changed_from_first_session": diff or None}
    freeze_text = record.pop("_freeze", "")
    session = len(earlier) + 1
    (run_dir / ("environment.txt" if session == 1 else f"environment.session{session}.txt")).write_text(freeze_text)
    with open(path, "a") as f:
        f.write(json.dumps({**record, "session": session}) + "\n")
    return earlier[0] if earlier else record


def load_first(run_dir: pathlib.Path) -> dict | None:
    path = pathlib.Path(run_dir) / "provenance.jsonl"
    if not path.exists():
        return None
    for line in path.read_text().splitlines():
        if line.strip():
            return json.loads(line)
    return None


def check_gpu(expected: str | None, gpus: list[dict]) -> None:
    """Fail closed unless every visible GPU name contains `expected`."""
    if not expected or expected.lower() == "any":
        return
    names = [g["name"] for g in gpus]
    if not names or not all(expected.lower() in n.lower() for n in names):
        raise SystemExit(
            f"GPU check failed: expected {expected!r}, found {names or 'no NVIDIA GPU'}. All runs of a "
            "comparison must use one GPU type (config.yaml hardware.expected_gpu). Pass "
            "--expected-gpu any only for a run that is never compared."
        )


def check_cache(path: pathlib.Path, record: dict, contents_exist: bool, allow_change: bool = False) -> None:
    """Tie a reflection or routing cache to the environment that made it.

    The first real run writes `<path>.provenance.json` next to the cache. A
    later run must match its fingerprint. A cache that already has contents but
    no record (the 2026-08/09 caches tracked in git) was made in an unknown
    environment and is refused, so a recompute cannot reuse it by accident."""
    marker = path.parent / f"{path.name}.provenance.json"
    if marker.exists():
        diff = differences(json.loads(marker.read_text()), record)
        if diff and not allow_change:
            raise EnvironmentMismatch(
                f"cache {path} was made in a different environment: {diff}. Use a fresh cache "
                "(--reflection-cache-dir / --fresh-routing) or pass --allow-env-change."
            )
        return
    if contents_exist and not allow_change:
        raise EnvironmentMismatch(
            f"cache {path} has contents but no provenance record (made before provenance existed). "
            "Use a fresh cache (--reflection-cache-dir DIR / --fresh-routing), or pass "
            "--allow-env-change to reuse it on purpose."
        )
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({k: v for k, v in record.items() if k != "_freeze"}, indent=2) + "\n")
