"""CPU checks for registered final-cohort selection and sequential recovery."""
import copy
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import lora_final as final


@pytest.fixture
def registered_cohort(monkeypatch):
    known = {str(i) for i in range(1, 2059)}
    paper_ids = {str(i) for i in range(1, 201)}
    tuning_ids = {str(i) for i in range(195, 279)}
    excluded = paper_ids | tuning_ids
    eligible = known - excluded
    paper = {"pids": sorted(paper_ids), "dataset_revision": final.lora_data.DATASET_REVISION}
    checksum = hashlib.sha256(json.dumps(paper, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    paper["payload_sha256_without_hash_field"] = checksum
    monkeypatch.setattr(final.development, "PAPER_COHORT_PAYLOAD_SHA256", checksum)
    ranked = sorted(eligible, key=lambda pid: (hashlib.sha256(f"{final.STUDY}:42:{pid}".encode()).hexdigest(), pid))
    cohort = {
        "schema_version": 1, "study": final.STUDY, "selection_namespace": final.STUDY,
        "seed": 42, "selection_method": "sha256_namespace_seed_pid_v1", "cohort_role": "evaluation",
        "conditions": final.CONDITIONS, "dataset_revision": final.lora_data.DATASET_REVISION,
        "paper_cohort_payload_sha256": checksum, "evaluation_pids": sorted(ranked[:200]),
        "paper_development_pids": sorted(paper_ids), "prior_lora_tuning_pids": sorted(tuning_ids),
        "excluded_pids": sorted(excluded), "eligible_pids": sorted(eligible),
    }
    manifest = {"dataset_revision": final.lora_data.DATASET_REVISION, "splits": {"test": sorted(known)}}
    protocol = {"cohort": {"exclude_from_final_lora_evaluation": sorted(tuning_ids)}}
    return cohort, manifest, protocol, paper


def test_registered_selection_excludes_paper_and_all_tuning_people(registered_cohort):
    cohort, manifest, protocol, paper = registered_cohort
    selected = final.validate_cohort(cohort, manifest, protocol, paper, final.STUDY)
    assert selected == cohort["evaluation_pids"]
    assert len(selected) == len(set(selected)) == 200
    assert not set(selected) & set(cohort["excluded_pids"])


@pytest.mark.parametrize("change", ["excluded_person", "alternate_sample", "sampling_frame", "seed", "paper_payload", "tuning_ids", "duplicate_universe"])
def test_changed_final_selection_or_exclusion_fails_closed(registered_cohort, change):
    cohort, manifest, protocol, paper = copy.deepcopy(registered_cohort)
    if change == "excluded_person":
        cohort["evaluation_pids"][0] = "1"
    elif change == "alternate_sample":
        other = next(pid for pid in cohort["eligible_pids"] if pid not in cohort["evaluation_pids"])
        cohort["evaluation_pids"] = sorted(cohort["evaluation_pids"][1:] + [other])
    elif change == "sampling_frame":
        cohort["eligible_pids"][0] = "1"
    elif change == "seed":
        cohort["seed"] = 7
    elif change == "paper_payload":
        paper["pids"][0] = "2058"
    elif change == "tuning_ids":
        protocol["cohort"]["exclude_from_final_lora_evaluation"][0] = "2058"
    else:
        manifest["splits"]["test"][0] = manifest["splits"]["test"][1]
    with pytest.raises(ValueError):
        final.validate_cohort(cohort, manifest, protocol, paper, final.STUDY)


@pytest.fixture
def completed_development():
    models = [{"model": model, "revision": "a" * 40, "smoke_campaign": smoke}
              for model, smoke in final.development.MODEL_CAMPAIGNS]
    pids = [str(i) for i in range(20)]
    protocol = {"models": models, "cohort": {"new_development_pids": pids}, "trials": final.development.TRIALS}
    progress = []
    for job in final.development.job_grid(models, pids):
        best = (job["epochs"], job["learning_rate"]) == final.RECIPES[job["model"]]
        progress.append({**job, "validation_loss": .2 + .001 * pids.index(job["pid"]) + (0 if best else .1)})
    summary = final.development.summarize(progress, models, pids)
    return protocol, summary, progress


def test_recipes_are_selected_from_all_240_fits_and_match_approved_choices(completed_development):
    models = final.selected_models(*completed_development)
    assert [m["model"] for m in models] == list(final.RECIPES)
    assert [(m["epochs"], m["learning_rate"]) for m in models] == list(final.RECIPES.values())
    assert all(len(m["revision"]) == 40 for m in models)


@pytest.mark.parametrize("change", ["missing_fit", "duplicate_fit", "fit_lr", "fit_revision", "summary_loss", "nonfinite_loss", "mutable_model", "different_winner"])
def test_incomplete_or_modified_development_cannot_choose_final_recipe(completed_development, change):
    protocol, summary, progress = copy.deepcopy(completed_development)
    if change == "missing_fit":
        progress.pop()
    elif change == "duplicate_fit":
        progress.append(copy.deepcopy(progress[0]))
    elif change == "fit_lr":
        progress[0]["learning_rate"] = 1
    elif change == "fit_revision":
        progress[0]["revision"] = "b" * 40
    elif change == "summary_loss":
        summary["candidates"][0]["mean_validation_loss"] += 1
    elif change == "nonfinite_loss":
        progress[0]["validation_loss"] = float("nan")
    elif change == "mutable_model":
        protocol["models"][0]["revision"] = "main"
    else:
        for row in progress:
            if row["model"] == "Qwen/Qwen3-0.6B" and row["name"] == "longer-training":
                row["validation_loss"] = .01
        summary = final.development.summarize(progress, protocol["models"], protocol["cohort"]["new_development_pids"])
    with pytest.raises(ValueError):
        final.selected_models(protocol, summary, progress)


@pytest.fixture
def runner(monkeypatch, tmp_path):
    campaign = tmp_path / "drive" / "final"
    models = [{"model": name, "revision": "a" * 40, "smoke_campaign": smoke,
               "epochs": 3, "learning_rate": final.RECIPES[name][1]}
              for name, smoke in final.development.MODEL_CAMPAIGNS[:2]]
    prepared = {"bundle": campaign / "bundle", "pids": ["100", "200"], "models": models,
                "environment": {"gpu": ["fixture"]}, "wave_dir": tmp_path / "waves", "mapping": tmp_path / "mapping.json",
                "protocol": {"deviations": ["fixture"], "analysis": {"primary_contrast": "personal-minus-shuffled"}}}
    monkeypatch.setattr(final, "prepare_campaign", lambda *args: prepared)
    clock = [0.0]
    monkeypatch.setattr(final.time, "monotonic", lambda: clock[0])
    events, commands = [], []
    state = {"campaign": campaign, "prepared": prepared, "clock": clock, "events": events,
             "commands": commands, "evaluation_state": "complete", "fit_seconds": 1}

    def write_result(target):
        final.write_json(target / "training_result.json", {
            "validation_metrics": {"eval_loss": .5}, "train_metrics": {"train_runtime": 1.0}})

    def validate(target, bundle, job, arguments, environment):
        assert bundle == prepared["bundle"] and environment == prepared["environment"]
        assert (target / "training_result.json").is_file()
        events.append(("validate", job["model"], job["pid"]))

    def execute(command, **kwargs):
        commands.append(command)
        assert command[:3] == [sys.executable, "-u", "-m"] and kwargs["check"] is True
        values = command[4:]
        value = lambda key: values[values.index(key) + 1]
        model = value("--model")
        assert value("--revision") == "a" * 40 and value("--bundle") == str(prepared["bundle"])
        if command[3] == "src.lora_train":
            assert value("--mode") == "personal" and value("--epochs") == "3"
            assert value("--learning-rate") == str(final.RECIPES[model][1])
            pid = value("--pid")
            events.append(("train", model, pid))
            write_result(Path(value("--output")) / "personal" / pid)
            clock[0] += state["fit_seconds"]
        else:
            assert command[3] == "src.lora_eval"
            assert float(value("--max-wall-seconds")) > 0
            start = values.index("--conditions") + 1
            assert values[start:start + 3] == ["empty", "personal", "shuffled"]
            assert {(m, pid) for kind, m, pid in events if kind == "validate" and m == model} == {(model, pid) for pid in prepared["pids"]}
            events.append(("evaluate", model, None))
            output = Path(value("--output"))
            final.write_json(output / "experiment.json", {"model": model})
            final.write_json(output / "evaluation_status.json", {"status": state["evaluation_state"]})
            if state["evaluation_state"] == "complete":
                final.write_json(output / "comparison.json", {
                    "mock": False, "n": 2, "conditions": {c: 50 for c in final.CONDITIONS},
                    "paired_contrasts": [{"left": "personal", "right": c, "n": 2} for c in ("empty", "shuffled")]})

    monkeypatch.setattr(final.development, "completed_config", validate)
    monkeypatch.setattr(final.subprocess, "run", execute)
    state["write_result"] = write_result
    state["run"] = lambda **kwargs: final.run_campaign(campaign.parent, campaign, tmp_path / "cohort.json", tmp_path / "dev.json", **kwargs)
    return state


def test_runner_trains_all_people_before_each_model_evaluation_and_validates_skips(runner):
    campaign, prepared = runner["campaign"], runner["prepared"]
    first_model = prepared["models"][0]["model"]
    old_result = campaign / first_model.split("/")[-1] / "adapters/personal/100/training_result.json"
    runner["write_result"](old_result.parent)
    original = old_result.read_bytes()
    summary = runner["run"]()
    assert old_result.read_bytes() == original
    work = [(kind, model, pid) for kind, model, pid in runner["events"] if kind != "validate"]
    second = prepared["models"][1]["model"]
    assert work == [("train", first_model, "200"), ("evaluate", first_model, None),
                    ("train", second, "100"), ("train", second, "200"), ("evaluate", second, None)]
    assert summary["status"] == "complete" and summary["completed_targets"] == 4
    assert summary["final_test_evaluated"] and summary["final_test_evaluation_complete"]
    assert list(summary["evaluations"]) == [first_model, second]
    assert summary["deviations"] == ["fixture"]


def test_invalid_completed_adapter_stops_before_retraining_or_evaluation(runner, monkeypatch):
    target = runner["campaign"] / "Qwen3-0.6B/adapters/personal/100"
    runner["write_result"](target)
    original = (target / "training_result.json").read_bytes()
    def reject(*args):
        raise ValueError("adapter bytes differ")
    monkeypatch.setattr(final.development, "completed_config", reject)
    with pytest.raises(ValueError, match="bytes differ"):
        runner["run"]()
    assert not runner["commands"]
    assert (target / "training_result.json").read_bytes() == original


@pytest.mark.parametrize("resume", [False, True])
def test_partial_training_requires_explicit_complete_checkpoint_resume(runner, resume):
    target = runner["campaign"] / "Qwen3-0.6B/adapters/personal/100"
    checkpoint = target / "checkpoints/checkpoint-25"
    checkpoint.mkdir(parents=True)
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_config.json", "adapter_model.safetensors", "rng_state.pth"):
        (checkpoint / name).write_text("{}")
    if not resume:
        with pytest.raises(RuntimeError, match="explicitly resume"):
            runner["run"]()
        assert not runner["commands"] and not (target / "training_result.json").exists()
    else:
        runner["run"](resume=True)
        command = runner["commands"][0]
        assert command[command.index("--resume-from-checkpoint") + 1] == str(checkpoint)


def test_wall_budget_stops_between_fits_and_never_evaluates_partial_model(runner):
    runner["fit_seconds"] = 61
    summary = runner["run"](max_hours=1 / 60)
    assert summary["status"] == "budget_limit" and summary["completed_targets"] == 1
    assert not summary["final_test_evaluated"] and not summary["final_test_evaluation_complete"]
    assert [kind for kind, _, _ in runner["events"]] == ["train", "validate"]
    assert not (runner["campaign"] / "Qwen3-0.6B/adapters/personal/200").exists()


def test_evaluation_budget_pause_does_not_advance_to_next_model(runner):
    runner["evaluation_state"] = "budget_limit"
    summary = runner["run"]()
    assert summary["status"] == "budget_limit" and summary["completed_targets"] == 2
    assert summary["final_test_evaluated"] and not summary["final_test_evaluation_complete"]
    assert not (runner["campaign"] / "Qwen3-1.7B").exists()
    runner["evaluation_state"] = "complete"
    runner["commands"].clear()
    summary = runner["run"]()
    assert summary["status"] == "complete"
    assert runner["commands"][0][3] == "src.lora_eval" and "--resume" in runner["commands"][0]


def test_prepare_only_never_launches_training_or_final_evaluation(runner):
    assert runner["run"](prepare_only=True) is None
    assert runner["commands"] == []
