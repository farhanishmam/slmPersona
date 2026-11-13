"""Run provenance, the GPU check, the comparison check and the container lock."""

import importlib.metadata
import importlib.util
import json
import os
import pathlib
import shutil
import sys

import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import provenance


def _record(gpu="NVIDIA L40S", torch="2.13.0", commit="abc"):
    return {"git": {"commit": commit, "dirty": False}, "gpu": [{"name": gpu}],
            "python": {"version": "3.11.9"}, "packages": {"torch": torch, "transformers": "5.16.1", "vllm": "0.27.1"},
            "_freeze": "torch==2.13.0\n"}


def test_fingerprint_differences():
    assert provenance.differences(_record(), _record()) == {}
    diff = provenance.differences(_record(), _record(gpu="NVIDIA A10G", torch="2.9.0"))
    assert diff == {"gpu": (["NVIDIA L40S"], ["NVIDIA A10G"]), "packages.torch": ("2.13.0", "2.9.0")}


def test_resume_in_another_environment_is_refused(tmp_path):
    provenance.record_session(tmp_path, _record())
    provenance.record_session(tmp_path, _record())  # same environment: fine
    with pytest.raises(provenance.EnvironmentMismatch, match="gpu"):
        provenance.record_session(tmp_path, _record(gpu="NVIDIA L4"))
    first = provenance.record_session(tmp_path, _record(gpu="NVIDIA L4"), allow_change=True)
    assert first["gpu"] == [{"name": "NVIDIA L40S"}]  # the run's record stays the first session
    lines = [json.loads(l) for l in (tmp_path / "provenance.jsonl").read_text().splitlines()]
    assert [l["session"] for l in lines] == [1, 2, 3]
    assert lines[-1]["changed_from_first_session"] == {"gpu": [["NVIDIA L40S"], ["NVIDIA L4"]]}  # JSON lists
    assert (tmp_path / "environment.txt").exists()


def test_gpu_check_fails_closed():
    provenance.check_gpu("L40S", [{"name": "NVIDIA L40S"}])
    provenance.check_gpu("any", [])
    provenance.check_gpu(None, [])
    for gpus in ([], [{"name": "NVIDIA A10G"}], [{"name": "NVIDIA L40S"}, {"name": "NVIDIA L4"}]):
        with pytest.raises(SystemExit, match="GPU check failed"):
            provenance.check_gpu("L40S", gpus)


def test_collect_records_code_packages_and_data(tmp_path):
    (tmp_path / "items.parquet").write_bytes(b"x")
    rec = provenance.collect(ROOT, tmp_path)
    assert rec["git"]["source"] == "git" and len(rec["git"]["commit"]) == 40
    assert rec["packages"]["pandas"] == importlib.metadata.version("pandas")
    assert rec["data_sha256"] == {"items.parquet": "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"}
    assert "pandas==" in rec["_freeze"].lower()


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace("/", "_"), ROOT / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_comparison_check():
    tables = _load_script("scripts/v6_tables.py")
    fp = provenance.fingerprint(_record())
    env = {"backend": "vllm", "dtype": "float16", "model_revision": None, "fingerprint": fp}
    a = {"run_id": "a", "environment": env}
    assert tables.environment_check(a, {"run_id": "b", "environment": dict(env)}) == ("same", "")
    other = {**env, "backend": "transformers",
             "fingerprint": provenance.fingerprint(_record(gpu="NVIDIA A10G"))}
    status, details = tables.environment_check(a, {"run_id": "c", "environment": other})
    assert status == "differs" and "backend" in details and "gpu" in details
    assert tables.environment_check(a, {"run_id": "d", "environment": None})[0] == "unknown"


def test_submit_maps_instances_to_gpus():
    submit = _load_script("sagemaker_submit.py")
    assert submit.instance_gpu("ml.g6e.xlarge") == "L40S"
    assert submit.instance_gpu("ml.g6.xlarge") == "L4"
    assert submit.instance_gpu("ml.g5.2xlarge") == "A10G"
    assert submit.instance_gpu("ml.x9.large") is None


def test_lock_check(tmp_path, capsys):
    entry = _load_script("sagemaker_entry.py")
    have = importlib.metadata.version("pandas")
    good = tmp_path / "good.lock"
    good.write_text(f"pandas=={have} \\\n    --hash=sha256:00\n    # via -r requirements.in\n")
    entry.verify_lock(good)
    bad = tmp_path / "bad.lock"
    bad.write_text("pandas==0.0.1 \\\n    --hash=sha256:00\nnot-a-real-package-xyz==1.0\n")
    with pytest.raises(SystemExit):
        entry.verify_lock(bad)
    assert "not-a-real-package-xyz: want 1.0, have None" in capsys.readouterr().out


def test_container_runs_the_lock_in_a_python_312_venv(monkeypatch):
    entry = _load_script("sagemaker_entry.py")
    prebuild = (ROOT / "notebooks" / "colab" / "cli" / "prebuild.sh").read_text()
    assert entry.UV in prebuild and f"--python {entry.PYTHON}" in prebuild  # same as the Colab campaign
    sync = " ".join(entry.venv_commands(locked=True)[-1])
    assert "pip sync --require-hashes" in sync and sync.endswith("container/requirements.lock")
    assert " ".join(entry.venv_commands(locked=False)[-1]).endswith("-r container/requirements.in")
    monkeypatch.delenv("REQUIREMENTS_LOCKED", raising=False)
    assert entry.requirements_locked()  # a job that does not say otherwise gets the lock
    monkeypatch.setenv("REQUIREMENTS_LOCKED", "0")
    assert not entry.requirements_locked()
    # the toolkit's PYTHONPATH names the image's 3.11 stdlib; it must not reach Python 3.12
    env = entry.venv_environment({"PYTHONPATH": "/opt/conda/lib/python3.11", "PATH": "/opt/conda/bin", "HF_TOKEN": "t"})
    assert "PYTHONPATH" not in env and env["HF_TOKEN"] == "t"
    assert env["PATH"].split(os.pathsep) == [str(entry.VENV / "bin"), "/opt/conda/bin"]


def test_staged_source_has_no_requirements_txt():
    submit = _load_script("sagemaker_submit.py")
    staging = pathlib.Path(submit.stage_source_dir(str(ROOT), condition="persona_summary_zero_shot"))
    try:
        # the toolkit would install a requirements.txt with the image's Python 3.11
        assert not (staging / "requirements.txt").exists()
        assert (staging / "container" / "requirements.lock").exists() and (staging / "sagemaker_entry.py").exists()
    finally:
        shutil.rmtree(staging)


def test_lock_file_pins_the_team_environment():
    lock = (ROOT / "container" / "requirements.lock").read_text()
    for pin in ("vllm==0.27.1", "pandas==2.3.3", "pyarrow==24.0.0", "transformers==5.16.1"):
        assert pin in lock
    assert "--hash=sha256:" in lock
    # vLLM 0.27.1 cannot start on 3.11 (flashinfer 0.6.16.post3 uses array.array[int])
    assert "--python-version 3.12" in lock


def test_caches_are_tied_to_their_environment(tmp_path):
    cache = tmp_path / "reflections" / "qwen3-4b__persona_summary"
    # a fresh cache: the first run records its environment
    provenance.check_cache(cache, _record(), contents_exist=False)
    assert (tmp_path / "reflections" / "qwen3-4b__persona_summary.provenance.json").exists()
    provenance.check_cache(cache, _record(), contents_exist=True)  # same environment: reuse
    with pytest.raises(provenance.EnvironmentMismatch, match="different environment"):
        provenance.check_cache(cache, _record(gpu="NVIDIA A10G"), contents_exist=True)
    # an old cache with files but no record (the caches tracked in git) is refused
    old = tmp_path / "routing" / "qwen3-4b.json"
    with pytest.raises(provenance.EnvironmentMismatch, match="no provenance record"):
        provenance.check_cache(old, _record(), contents_exist=True)
    provenance.check_cache(old, _record(), contents_exist=True, allow_change=True)
