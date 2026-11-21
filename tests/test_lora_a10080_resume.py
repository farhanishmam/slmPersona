"""GPU transition audits preserve legacy artifacts and accept only registered work."""
import copy
import fcntl
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import lora_a10080_resume as migration
import lora_a10080_verify as verify
from src import lora_development, lora_final, lora_train


def environment(size):
    return {"python": "3.11.15", "packages": {"torch": "2.8.0+cu128"}, "source_sha256": {"frozen": "a" * 64},
            "gpu": [{"name": f"NVIDIA A100-SXM4-{size}GB", "memory_mib": size * 1024, "driver": "580.82.07"}]}


@pytest.mark.parametrize("change", ["driver", "gpu", "memory", "python", "packages", "source", "extra"])
def test_transition_rejects_any_unapproved_environment_change(change):
    old, current = environment(40), environment(80)
    if change == "driver": current["gpu"][0]["driver"] = "new"
    elif change == "gpu": current["gpu"][0]["name"] = "NVIDIA L4"
    elif change == "memory": current["gpu"][0]["memory_mib"] = 40960
    elif change == "python": current["python"] = "3.11.16"
    elif change == "packages": current["packages"]["torch"] = "2.9"
    elif change == "source": current["source_sha256"]["frozen"] = "b" * 64
    else: current["extra"] = True
    with pytest.raises(ValueError): migration.require_transition(old, current)


def test_exact_gpu_transition_is_permitted():
    migration.require_transition(environment(40), environment(80))


@pytest.mark.parametrize("alter", [None, "seed", "source"])
def test_original_protocol_freeze_is_preserved_and_other_changes_rejected(tmp_path, alter):
    campaign = tmp_path / "campaign"
    original = {"environment": environment(40), "seed": 42, "source_id": "frozen"}
    path = campaign / "final_protocol.json"
    migration.write(path, original)
    before = path.read_bytes()
    other_calls = []
    final = SimpleNamespace(freeze_json=lambda p, v: other_calls.append((p, v)))
    original_freeze = final.freeze_json
    def prepare(*args):
        candidate = copy.deepcopy(original)
        candidate["environment"] = environment(80)
        if alter == "seed": candidate["seed"] = 1
        if alter == "source": candidate["source_id"] = "changed"
        final.freeze_json(campaign / "cohort.json", {"fixed": True})
        final.freeze_json(path, candidate)
        return {"environment": environment(80)}
    final.prepare_campaign = prepare
    if alter:
        with pytest.raises(ValueError): migration.prepare_unchanged(final, campaign, original, environment(80))
    else:
        assert migration.prepare_unchanged(final, campaign, original, environment(80))["environment"] == environment(80)
    assert final.freeze_json is original_freeze
    assert path.read_bytes() == before
    assert other_calls == [(campaign / "cohort.json", {"fixed": True})]


@pytest.fixture
def audit_case(tmp_path, monkeypatch):
    campaign = tmp_path / migration.STUDY
    old, current = environment(40), environment(80)
    models = [{"model": name, "revision": "a" * 40, "epochs": recipe[0], "learning_rate": recipe[1], "smoke_campaign": "smoke"}
              for name, recipe in lora_final.RECIPES.items()]
    pids = [str(i).zfill(3) for i in range(200)]
    prepared = {"models": models, "pids": pids, "bundle": campaign / "bundle", "wave_dir": tmp_path / "waves", "mapping": tmp_path / "map"}
    protocol = {"environment": old, "analysis": {}, "deviations": []}
    for name in ("notebook_config.json", "cohort.json", "personal_pids.json", "bundle/manifest.json", "source.zip"):
        migration.write(campaign / name, {"frozen": name})
    migration.write(campaign / "final_protocol.json", protocol)
    original_reports = {model["model"]: {"report": {"n": 200}} for model in models[:-1]}
    migration.write(campaign / "evaluation_progress.json", original_reports)
    migration.write(campaign / "runner_status.json", {"status": "budget_limit", "completed_targets": 755})
    for name in ("runner_launch.json", "final_summary.json", "final_progress.json"):
        migration.write(campaign / name, {"saved": name})
    def target(model, pid): return campaign / model["model"].split("/")[-1] / "adapters/personal" / pid
    def complete(model, pid, env):
        t = target(model, pid)
        migration.write(t / "training_config.json", {"environment": env})
        migration.write(t / "training_result.json", {"pid": pid})
        return t
    for model in models:
        for pid in pids[:155] if model["model"] == migration.MODEL else pids:
            complete(model, pid, old)
    def validate(final, c, p, job, expected):
        t = target(job, job["pid"])
        if migration.read(t / "training_config.json")["environment"] != expected:
            raise ValueError("Wrong artifact environment")
        return str(t.relative_to(campaign)), {"config_sha256": migration.sha(t / "training_config.json"),
               "result_sha256": migration.sha(t / "training_result.json"), "adapter_sha256": {"weights": "f" * 64}}, {"model": job["model"], "pid": job["pid"]}
    monkeypatch.setattr(migration, "validate_fit", validate)
    monkeypatch.setattr(verify, "verify_completed_evaluation", lambda *a, **kw: {"files": {}, "report": {"n": 200}})
    directory = campaign / "hardware_migrations" / migration.MIGRATION_NAME
    return SimpleNamespace(campaign=campaign, prepared=prepared, directory=directory, old=old, current=current,
                           models=models, pids=pids, target=target, complete=complete,
                           run=lambda: migration.audit(lora_final, campaign, prepared, directory, current))


def test_initial_audit_freezes755_old_fits_and_exact45_pending(audit_case):
    case = audit_case
    old_results = {str(p): p.read_bytes() for p in case.campaign.rglob("training_*.json")}
    manifest, progress, reports = case.run()
    assert len(manifest["baseline_fits"]) == len(progress) == 755
    assert manifest["new_target_pids"] == case.pids[155:]
    assert len(reports) == 3
    assert (case.directory / "before/runner_status.json").is_file()
    assert old_results == {str(p): p.read_bytes() for p in case.campaign.rglob("training_*.json")}


@pytest.mark.parametrize("change", ["baseline_mutated", "baseline_missing", "wrong_new_gpu", "partial40", "receipt_missing_result"])
def test_resuming_rejects_changed_originals_or_unapproved_work(audit_case, change):
    case = audit_case
    case.run()
    if change.startswith("baseline"):
        target = case.target(case.models[0], case.pids[0])
        if change == "baseline_mutated":
            migration.write(target / "training_result.json", {"changed": True})
        else:
            (target / "training_result.json").unlink()
    elif change == "wrong_new_gpu":
        case.complete(case.models[-1], case.pids[155], case.old)
    elif change == "partial40":
        target = case.target(case.models[-1], case.pids[155])
        migration.write(target / "training_config.json", {"environment": case.old})
    else:
        migration.write(case.directory / "new_fits" / (case.pids[155] + ".json"), {"completed": True})
    with pytest.raises(ValueError): case.run()


def test_completed80_fit_recover_receipt_then_detects_subsequent_mutation(audit_case):
    case = audit_case
    original_manifest, _, _ = case.run()
    target = case.complete(case.models[-1], case.pids[155], case.current)
    manifest, progress, _ = case.run()
    assert manifest == original_manifest and len(progress) == 756
    receipt_path = case.directory / "new_fits" / (case.pids[155] + ".json")
    receipt = migration.read(receipt_path)
    assert receipt["hardware_migration_sha256"] == migration.sha(case.directory / "migration.json")
    migration.write(target / "training_result.json", {"changed": True})
    with pytest.raises(ValueError, match="Previously recorded 80GB fit changed"):
        case.run()


def test_only_complete_registered80_checkpoint_can_resume(audit_case):
    case = audit_case
    case.run()
    model, pid = case.models[-1], case.pids[155]
    target = case.target(model, pid)
    for split in ("train", "validation"):
        migration.write(case.prepared["bundle"] / "personal" / pid / (split + ".jsonl"), {})
    parsed = lora_train.parser().parse_args(lora_development.train_arguments({**model, "pid": pid}, case.prepared["bundle"], target.parents[1]))
    config = {"schema_version": 1, "mode": "personal", "pid": pid, "model": model["model"],
              "model_revision": model["revision"], "environment": case.current,
              "manifest_sha256": migration.sha(case.prepared["bundle"] / "manifest.json"),
              "training_data_sha256": migration.sha(case.prepared["bundle"] / "personal" / pid / "train.jsonl"),
              "validation_data_sha256": migration.sha(case.prepared["bundle"] / "personal" / pid / "validation.jsonl"),
              "hyperparameters": lora_train.hyperparameters(parsed)}
    migration.write(target / "training_config.json", config)
    checkpoint = target / "checkpoints/checkpoint-25"
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_config.json", "adapter_model.safetensors", "rng_state.pth"):
        migration.write(checkpoint / name, {})
    assert len(case.run()[1]) == 755
    config["hyperparameters"]["learning_rate"] = .1
    migration.write(target / "training_config.json", config)
    with pytest.raises(ValueError, match="Partial 80GB target configuration changed"):
        case.run()


def test_audit_failure_records_failure_without_rewriting_legacy_status(audit_case, monkeypatch):
    case = audit_case
    monkeypatch.setattr(migration, "verify_source", lambda *a: None)
    monkeypatch.setattr(lora_train, "environment", lambda: case.current)
    def fail(*args): raise ValueError("injected mismatch")
    monkeypatch.setattr(migration, "prepare_unchanged", fail)
    monkeypatch.setattr(lora_final, "lock_path", lambda c: c / "worker.lock")
    args = SimpleNamespace(repo=ROOT, campaign=case.campaign, max_wall_hours=10, audit_only=False)
    before = (case.campaign / "runner_status.json").read_bytes()
    with pytest.raises(ValueError, match="injected mismatch"):
        migration.run(args)
    assert migration.read(case.directory / "runner_status.json")["status"] == "failed"
    assert (case.campaign / "runner_status.json").read_bytes() == before


def test_existing_worker_lock_prevents_duplicate_launch(audit_case, monkeypatch):
    case = audit_case
    monkeypatch.setattr(migration, "verify_source", lambda *a: None)
    monkeypatch.setattr(lora_final, "lock_path", lambda c: c / "worker.lock")
    with (case.campaign / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="already active"):
            migration.run(SimpleNamespace(repo=ROOT, campaign=case.campaign, max_wall_hours=10, audit_only=False))
    assert not (case.directory / "runner_status.json").exists()


def test_worker_trains_only_next_registered8b_fit_and_stops_at_budget_boundary(audit_case, monkeypatch):
    case = audit_case
    manifest, progress, reports = case.run()
    frozen_targets = {str(p): p.read_bytes() for p in case.campaign.rglob("training_*.json")}
    monkeypatch.setattr(migration, "verify_source", lambda *a: None)
    monkeypatch.setattr(lora_train, "environment", lambda: case.current)
    monkeypatch.setattr(migration, "prepare_unchanged", lambda *a: case.prepared)
    monkeypatch.setattr(migration, "audit", lambda *a: (manifest, progress, reports))
    monkeypatch.setattr(lora_final, "lock_path", lambda c: c / "worker.lock")
    clock, commands = [0.0], []
    monkeypatch.setattr(migration.time, "monotonic", lambda: clock[0])
    def execute(command, **kwargs):
        commands.append(command)
        assert command[:4] == [sys.executable, "-u", "-m", "src.lora_train"]
        parsed = lora_train.parser().parse_args(command[4:])
        assert parsed.model == migration.MODEL and parsed.pid == [case.pids[155]]
        assert parsed.learning_rate == .0004 and parsed.epochs == 3 and parsed.seed == 42
        assert parsed.dtype == "bfloat16" and parsed.max_length == 8192 and parsed.batch_size == 1
        assert parsed.gradient_accumulation == 8 and parsed.rank == 8 and parsed.max_steps == -1
        assert parsed.resume_from_checkpoint is None and kwargs["check"] is True
        case.complete(case.models[-1], parsed.pid[0], case.current)
        clock[0] = 3601
    monkeypatch.setattr(migration.subprocess, "run", execute)
    migration.run(SimpleNamespace(repo=ROOT, campaign=case.campaign, max_wall_hours=1, audit_only=False))
    assert len(commands) == 1
    status = migration.read(case.campaign / "runner_status.json")
    assert status["status"] == "budget_limit" and status["completed_targets"] == 756
    assert (case.directory / "new_fits" / (case.pids[155] + ".json")).is_file()
    assert all(Path(path).read_bytes() == raw for path, raw in frozen_targets.items())
