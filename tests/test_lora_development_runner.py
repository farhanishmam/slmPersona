"""CPU-only checks for development selection summaries and durable recovery."""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import lora_development as development


def models(count=4):
    return [
        {"model": model, "revision": "a" * 40, "smoke_campaign": campaign}
        for model, campaign in development.MODEL_CAMPAIGNS[:count]
    ]


def results_for(model_records, pids):
    """Make each model's intended best arm distinct, with nonconstant person loss."""
    rows = []
    for job in development.job_grid(model_records, pids):
        model_index = next(i for i, m in enumerate(model_records) if m["model"] == job["model"])
        trial_index = next(i for i, t in enumerate(development.TRIALS) if t["name"] == job["name"])
        loss = 0.2 + (0.1 if trial_index != model_index % len(development.TRIALS) else 0)
        rows.append({**job, "validation_loss": loss + 0.001 * pids.index(job["pid"])})
    return rows


def test_full_240_target_summary_selects_each_model_separately():
    model_records, pids = models(), [str(i) for i in range(20)]
    rows = results_for(model_records, pids)
    summary = development.summarize(rows, model_records, pids)

    assert len(rows) == 240
    assert summary["status"] == "complete"
    assert summary["completed_targets"] == summary["expected_targets"] == 240
    assert summary["final_test_evaluated"] is False
    assert len(summary["candidates"]) == 12
    assert len(summary["development_recommendations"]) == 4
    for i, recommendation in enumerate(summary["development_recommendations"]):
        assert recommendation["model"] == model_records[i]["model"]
        assert recommendation["name"] == development.TRIALS[i % 3]["name"]
        assert recommendation["participants"] == 20
        assert recommendation["mean_validation_loss"] == pytest.approx(0.2095)


def test_summary_cannot_call_missing_target_complete():
    model_records, pids = models(1), ["1", "2"]
    rows = results_for(model_records, pids)
    with pytest.raises(ValueError, match="incomplete"):
        development.summarize(rows[:-1], model_records, pids)


@pytest.mark.parametrize("kind", ["duplicate", "unexpected_person", "unexpected_model", "unexpected_trial"])
def test_summary_rejects_duplicate_or_unexpected_target(kind):
    model_records, pids = models(1), ["1", "2"]
    rows = results_for(model_records, pids)
    if kind == "duplicate":
        rows.append(dict(rows[0]))
    else:
        key = {"unexpected_person": "pid", "unexpected_model": "model", "unexpected_trial": "name"}[kind]
        rows[0] = {**rows[0], key: "not-in-protocol"}
    with pytest.raises(ValueError, match="Duplicate or unexpected"):
        development.summarize(rows, model_records, pids, status="budget_limit")


@pytest.mark.parametrize("loss", [float("nan"), float("inf"), float("-inf")])
def test_summary_rejects_nonfinite_validation_loss(loss):
    model_records, pids = models(1), ["1", "2"]
    rows = results_for(model_records, pids)
    rows[0]["validation_loss"] = loss
    with pytest.raises(ValueError, match="Non-finite"):
        development.summarize(rows, model_records, pids)


def test_incomplete_model_has_no_winner_even_when_its_current_best_arm_is_complete():
    model_records, pids = models(2), ["1", "2"]
    rows = results_for(model_records, pids)
    missing = (model_records[0]["model"], development.TRIALS[-1]["name"], pids[-1])
    rows = [row for row in rows if development.job_key(row) != missing]
    summary = development.summarize(rows, model_records, pids, status="budget_limit")

    assert summary["completed_targets"] == 11
    assert summary["expected_targets"] == 12
    assert len(summary["candidates"]) == 5
    assert [row["model"] for row in summary["development_recommendations"]] == [model_records[1]["model"]]


def test_summary_ties_prefer_fewer_epochs_then_lower_learning_rate():
    model_records, pids = models(1), ["1", "2"]
    rows = results_for(model_records, pids)
    for row in rows:
        row["validation_loss"] = 0.5
    winner = development.summarize(rows, model_records, pids)["development_recommendations"][0]
    assert (winner["epochs"], winner["learning_rate"]) == (3, 2e-4)


def test_frozen_record_is_idempotent_and_rejects_changed_content(tmp_path):
    path = tmp_path / "study" / "protocol.json"
    value = {"participants": ["1", "2"], "seed": 42}
    development.freeze_json(path, value)
    original = path.read_bytes()
    development.freeze_json(path, {"seed": 42, "participants": ["1", "2"]})
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="Frozen record changed"):
        development.freeze_json(path, {**value, "seed": 7})
    assert path.read_bytes() == original
    assert not path.with_name(path.name + ".partial").exists()


def make_checkpoint(target, name, missing=()):
    checkpoint = target / "checkpoints" / name
    checkpoint.mkdir(parents=True)
    for filename in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_config.json",
                     "adapter_model.safetensors", "rng_state.pth"):
        if filename not in missing:
            (checkpoint / filename).write_text("{}")
    return checkpoint


def test_resume_chooses_latest_complete_numeric_checkpoint(tmp_path):
    make_checkpoint(tmp_path, "checkpoint-9")
    expected = make_checkpoint(tmp_path, "checkpoint-25")
    make_checkpoint(tmp_path, "checkpoint-50", missing=("rng_state.pth",))
    make_checkpoint(tmp_path, "checkpoint-75", missing=("adapter_model.safetensors",))
    make_checkpoint(tmp_path, "checkpoint-final")
    assert development.resume_checkpoint(tmp_path) == expected


def test_resume_without_complete_checkpoint_preserves_partial_files(tmp_path):
    partial = make_checkpoint(tmp_path, "checkpoint-25", missing=("optimizer.pt",))
    original = {p.name: p.read_bytes() for p in partial.iterdir()}
    with pytest.raises(RuntimeError, match="No complete checkpoint"):
        development.resume_checkpoint(tmp_path)
    assert {p.name: p.read_bytes() for p in partial.iterdir()} == original


@pytest.mark.parametrize("changed", ["hyperparameters", "environment"])
def test_completed_target_mismatch_is_rejected(monkeypatch, tmp_path, changed):
    job = next(development.job_grid(models(1), ["1"]))
    arguments = development.train_arguments(job, tmp_path / "bundle", tmp_path / "output")
    parsed = development.lora_train.parser().parse_args(arguments)
    expected_environment = {"python": "3.11.13", "gpu": [{"name": "NVIDIA A100"}]}
    config = {"hyperparameters": development.lora_train.hyperparameters(parsed),
              "environment": expected_environment}
    config[changed] = {**config[changed], "unexpected_change": True}
    monkeypatch.setattr(development.lora_train, "validate_adapter", lambda *a, **kw: config)
    with pytest.raises(ValueError, match="frozen settings/environment"):
        development.completed_config(tmp_path / "target", tmp_path / "bundle", job, arguments,
                                     expected_environment)


def test_runner_skips_validated_completion_trains_one_job_and_stops_at_budget(monkeypatch, tmp_path):
    base, campaign = tmp_path / "drive", tmp_path / "drive" / "study"
    bundle, model_records, pids, environment = campaign / "bundle", models(1), ["1", "2", "3"], {"gpu": ["fixture"]}
    monkeypatch.setattr(development, "prepare_campaign", lambda *a, **kw: (bundle, model_records, pids, environment))
    clock = [0.0]
    monkeypatch.setattr(development.time, "monotonic", lambda: clock[0])
    jobs = list(development.job_grid(model_records, pids))

    def target_for(job):
        return campaign / job["model"].split("/")[-1] / job["name"] / "adapters" / "personal" / job["pid"]

    def finish(target, loss):
        target.mkdir(parents=True, exist_ok=True)
        (target / "training_result.json").write_text(json.dumps({
            "validation_metrics": {"eval_loss": loss}, "train_metrics": {"train_runtime": 12.0}}))

    finish(target_for(jobs[0]), 0.4)
    saved_result = (target_for(jobs[0]) / "training_result.json").read_bytes()
    validated, launched = [], []

    def validate(target, actual_bundle, job, arguments, env):
        assert actual_bundle == bundle and env == environment
        assert (target / "training_result.json").is_file()
        validated.append(development.job_key(job))

    def train(command, **kwargs):
        assert command[:4] == [sys.executable, "-u", "-m", "src.lora_train"]
        arguments = development.lora_train.parser().parse_args(command[4:])
        assert arguments.mode == "personal" and arguments.pid == ["2"]
        assert kwargs["check"] is True
        assert kwargs["env"]["HF_HOME"] == str(base / model_records[0]["smoke_campaign"] / "hf-cache")
        launched.append(arguments.pid[0])
        finish(arguments.output / "personal" / arguments.pid[0], 0.3)
        clock[0] = 61.0

    monkeypatch.setattr(development, "completed_config", validate)
    monkeypatch.setattr(development.subprocess, "run", train)
    development.run_campaign(base, campaign, count=3, max_hours=1 / 60, resume=False, prepare_only=False)

    assert launched == ["2"]
    assert validated == [development.job_key(jobs[0]), development.job_key(jobs[1])]
    assert (target_for(jobs[0]) / "training_result.json").read_bytes() == saved_result
    assert not target_for(jobs[2]).exists()
    progress = json.loads((campaign / "development_progress.json").read_text())
    summary = json.loads((campaign / "development_summary.json").read_text())
    status = json.loads((campaign / "runner_status.json").read_text())
    assert [row["pid"] for row in progress] == ["1", "2"]
    assert summary["status"] == status["status"] == "budget_limit"
    assert summary["completed_targets"] == 2 and summary["expected_targets"] == 9
    assert summary["development_recommendations"] == []
    assert summary["final_test_evaluated"] is False
