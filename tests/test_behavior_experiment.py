"""Synthetic checks for sealed test data and immutable experiment artifacts.

No test opens the local Twin2K dataset. Dataset loading is replaced by a
tripwire wherever a registration/freeze check must stop before target access.
"""
import copy
import json

import pytest

from src import behavior_data as data
from src import behavior_experiment as experiment


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def forbid_rows(*args, **kwargs):
    raise AssertionError("Target-bearing rows were loaded before the safety gate")


@pytest.fixture
def registration(tmp_path, monkeypatch):
    root, output = tmp_path / "repository", tmp_path / "experiment"
    root.mkdir()
    output.mkdir()
    source = root / "opaque-source.bin"
    source.write_bytes(b"synthetic data bytes; never decoded")
    split = {
        "splits": {"train": ["train-a", "train-b"], "validation": ["val-a", "val-b"],
                   "test": ["test-a", "test-b", "test-c"]},
        "donor_maps": {"test": {"test-a": "test-c", "test-b": "test-a", "test-c": "test-b"}},
        "source_sha256": {"opaque-source.bin": experiment.sha(source)},
    }
    write_json(output / "split.json", split)
    monkeypatch.setattr(experiment, "sources", lambda _: {"synthetic.py": "frozen-code"})
    monkeypatch.setattr(experiment, "environment", lambda: {"device": "cpu", "threads": 4})
    protocol = {
        "study": experiment.STUDY, "split_sha256": experiment.sha(output / "split.json"),
        "source_sha256": experiment.sources(root), "environment": experiment.environment(),
        "trials": experiment.trial_configs(),
    }
    write_json(output / "protocol.json", protocol)
    checks = []

    def verify_input(root_arg, output_arg, seed=42):
        assert root_arg == root and output_arg == output and seed == 42
        checks.append("source-rechecked")
        if experiment.sha(source) != split["source_sha256"]["opaque-source.bin"]:
            raise ValueError("Existing split or input files changed")
        return copy.deepcopy(split)

    monkeypatch.setattr(data, "make_split", verify_input)
    monkeypatch.setattr(data, "load_rows", forbid_rows)
    return root, output, split, source, checks


def freeze(output):
    write_json(output / "feature_encoder.json", {"synthetic": "train-fitted encoder"})
    write_json(output / "target_codec.json", {"synthetic": "train-fitted target codec"})
    checkpoint = output / "development/width-128/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"synthetic checkpoint; never loaded")
    frozen = {
        "protocol_sha256": experiment.sha(output / "protocol.json"),
        "encoder_sha256": experiment.sha(output / "feature_encoder.json"),
        "codec_sha256": experiment.sha(output / "target_codec.json"),
        "checkpoint": str(checkpoint.relative_to(output)),
        "checkpoint_sha256": experiment.sha(checkpoint), "selected_trial": "width-128",
    }
    write_json(output / "frozen_model.json", frozen)
    return frozen


def record_test_access(output):
    write_json(output / "test_access.json", {"frozen_model_sha256": experiment.sha(output / "frozen_model.json")})


def completed_evaluation(output):
    freeze(output)
    record_test_access(output)
    for condition in experiment.CONDITIONS:
        write_json(output / "runs" / condition / "run_config.json", {"condition": condition})
        raw = output / "runs" / condition / "raw.jsonl"
        raw.write_text('{"synthetic": "prediction"}\n')
        scores = output / "results" / condition / "scoring_v6/participant_summary.csv"
        scores.parent.mkdir(parents=True)
        scores.write_text("pid,model_accuracy\ntest-a,0.5\n")
        write_json(scores.parent.parent / "score_complete.json", {"synthetic": "completion"})
    comparison = {"n": 3, "synthetic": True}
    write_json(output / "comparison.json", comparison)
    write_json(output / "evaluation_complete.json", {"files": experiment.evaluation_hashes(output)})
    return comparison


@pytest.mark.parametrize("stage", ["develop", "evaluate"])
def test_source_mutation_stops_stage_before_any_rows(registration, stage):
    root, output, _, source, checks = registration
    freeze(output)
    source.write_bytes(b"changed synthetic source")
    with pytest.raises(ValueError, match="input files changed"):
        getattr(experiment, stage)(root, output)
    assert checks == ["source-rechecked"]
    assert not (output / "test_access.json").exists()


def test_evaluation_requires_frozen_model_before_target_access(registration):
    root, output, _, _, checks = registration
    with pytest.raises(FileNotFoundError):
        experiment.evaluate(root, output)
    assert checks == ["source-rechecked"]
    assert not (output / "test_access.json").exists()


@pytest.mark.parametrize("artifact", ["protocol.json", "feature_encoder.json", "target_codec.json",
                                      "development/width-128/best.pt"])
def test_changed_frozen_artifact_blocks_test_access(registration, artifact):
    root, output, _, _, _ = registration
    freeze(output)
    path = output / artifact
    if artifact == "protocol.json":
        value = json.loads(path.read_text())
        value["changed_after_freeze"] = True
        write_json(path, value)
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Frozen model artifacts changed"):
        experiment.evaluate(root, output)
    assert not (output / "test_access.json").exists()


def test_test_access_blocks_new_development_before_rows(registration):
    root, output, _, _, _ = registration
    write_json(output / "test_access.json", {"opened": True})
    with pytest.raises(ValueError, match="further development is forbidden"):
        experiment.develop(root, output)


def test_frozen_development_returns_existing_selection_without_loading_data(registration):
    root, output, _, _, _ = registration
    frozen = freeze(output)
    record_test_access(output)
    assert experiment.develop(root, output) == frozen


def test_changed_selection_after_test_access_is_rejected_before_rows(registration):
    root, output, _, _, _ = registration
    freeze(output)
    record_test_access(output)
    path = output / "frozen_model.json"
    changed = json.loads(path.read_text())
    changed["selected_trial"] = "changed-after-test-access"
    write_json(path, changed)
    with pytest.raises(ValueError, match="selection changed after test access"):
        experiment.evaluate(root, output)


def test_completed_evaluation_checks_artifacts_without_reopening_rows(registration):
    root, output, _, _, _ = registration
    report = completed_evaluation(output)
    assert experiment.evaluate(root, output) == report


@pytest.mark.parametrize("change", ["raw", "config", "scores", "comparison", "extra", "deleted"])
def test_completed_evaluation_rejects_changed_or_missing_artifacts(registration, change):
    root, output, _, _, _ = registration
    completed_evaluation(output)
    paths = {
        "raw": output / "runs/own/raw.jsonl", "config": output / "runs/own/run_config.json",
        "scores": output / "results/own/scoring_v6/participant_summary.csv",
        "comparison": output / "comparison.json", "extra": output / "results/own/extra.txt",
        "deleted": output / "runs/stranger/raw.jsonl",
    }
    if change == "deleted":
        paths[change].unlink()
    else:
        paths[change].write_text("changed synthetic artifact")
    with pytest.raises(ValueError, match="Completed evaluation artifacts changed"):
        experiment.evaluate(root, output)


def test_completed_evaluation_still_checks_test_access_binding(registration):
    root, output, _, _, _ = registration
    completed_evaluation(output)
    write_json(output / "test_access.json", {"frozen_model_sha256": "different-model"})
    with pytest.raises(ValueError, match="selection changed after test access"):
        experiment.evaluate(root, output)


def raw_fixture():
    metadata = [{"pid": pid, "question_metadata": [{"question": {"QuestionID": qid}} for qid in ("q1", "q2")]}
                for pid in ("a", "b")]
    donors = {"a": "b", "b": "a"}
    rows = [{"pid": pid, "request_order": order, "qid": qid, "raw_output": "synthetic prediction",
             "support_donor": donors[pid]}
            for pid in ("a", "b") for order, qid in enumerate(("q1", "q2"))]
    return rows, metadata, donors


@pytest.mark.parametrize("change", ["missing", "duplicate", "foreign", "qid", "donor", "serialization"])
def test_raw_predictions_require_complete_correctly_paired_coverage(change):
    rows, metadata, donors = raw_fixture()
    experiment.validate_raw(rows, metadata, donors)
    if change == "missing":
        rows.pop()
    elif change == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    else:
        key, value = {"foreign": ("pid", "outsider"), "qid": ("qid", "wrong-question"),
                      "donor": ("support_donor", "a"), "serialization": ("raw_output", 2)}[change]
        rows[0][key] = value
    with pytest.raises(ValueError):
        experiment.validate_raw(rows, metadata, donors)


def test_published_predictions_are_immutable(tmp_path):
    rows, metadata, donors = raw_fixture()
    config = {"condition": "stranger"}
    experiment.publish_predictions(tmp_path, "stranger", rows, config, metadata, donors)
    raw = tmp_path / "runs/stranger/raw.jsonl"
    saved = raw.read_bytes()
    experiment.publish_predictions(tmp_path, "stranger", rows, config, metadata, donors)
    rows[0]["raw_output"] = "changed prediction"
    with pytest.raises(ValueError, match="predictions differ"):
        experiment.publish_predictions(tmp_path, "stranger", rows, config, metadata, donors)
    assert raw.read_bytes() == saved


def test_registered_donors_preserves_registered_map(registration):
    _, _, split, _, _ = registration
    # Participant order must not silently choose a different valid permutation.
    assert experiment.registered_donors(split, list(reversed(split["splits"]["test"]))) == split["donor_maps"]["test"]


@pytest.mark.parametrize("donors", [
    {"a": "b", "b": "a"},
    {"a": "a", "b": "c", "c": "b"},
    {"a": "b", "b": "a", "c": "a"},
    {"a": "b", "b": "c", "c": "outside"},
])
def test_registered_donors_rejects_incomplete_self_duplicate_or_foreign_donors(donors):
    with pytest.raises(ValueError, match="full derangement"):
        experiment.registered_donors({"donor_maps": {"test": donors}}, ["a", "b", "c"])


@pytest.fixture
def scored_run(tmp_path, monkeypatch):
    from src import score_v6
    output = tmp_path / "scored"
    output.mkdir()
    write_json(output / "frozen_model.json", {"synthetic": "frozen"})
    write_json(output / "runs/own/run_config.json", {"condition": "own"})
    (output / "runs/own/raw.jsonl").write_text('{"synthetic": "prediction"}\n')
    cohort = object()
    calls = []

    def fake_score(run_id, runs_dir, results_dir, **kwargs):
        assert run_id == "own" and runs_dir == output / "runs"
        assert kwargs == {"strict": True, "cohort": cohort}
        calls.append("strict-scoring")
        scores = results_dir / run_id / "scoring_v6"
        scores.mkdir(parents=True)
        (scores / "participant_summary.csv").write_text("pid,model_accuracy\nsynthetic,0.5\n")
        (scores / "coverage.json").write_text('{"invalid": 0}')

    monkeypatch.setattr(score_v6, "score_run", fake_score)
    return output, cohort, calls


def test_scoring_is_strict_atomic_and_idempotent(scored_run):
    output, cohort, calls = scored_run
    experiment.score_strict(output, "own", cohort)
    marker = output / "results/own/score_complete.json"
    saved = marker.read_bytes()
    experiment.score_strict(output, "own", cohort)
    assert calls == ["strict-scoring"]
    assert marker.read_bytes() == saved
    assert json.loads(saved)["strict"] is True
    assert "participant_summary.csv" in json.loads(saved)["files"]


@pytest.mark.parametrize("artifact", ["runs/own/raw.jsonl", "runs/own/run_config.json", "frozen_model.json",
                                      "results/own/scoring_v6/participant_summary.csv",
                                      "results/own/scoring_v6/extra.txt"])
def test_scoring_refuses_tampered_inputs_or_published_scores(scored_run, artifact):
    output, cohort, calls = scored_run
    experiment.score_strict(output, "own", cohort)
    (output / artifact).write_text("changed synthetic artifact")
    with pytest.raises(ValueError, match="Published scoring artifacts changed"):
        experiment.score_strict(output, "own", cohort)
    assert calls == ["strict-scoring"]


def test_failed_strict_scoring_never_publishes_partial_results(scored_run, monkeypatch):
    from src import score_v6
    output, cohort, _ = scored_run

    def fail_score(run_id, runs_dir, results_dir, **kwargs):
        assert kwargs["strict"] is True
        partial = results_dir / run_id / "scoring_v6"
        partial.mkdir(parents=True)
        (partial / "partial.txt").write_text("partial synthetic output")
        raise ValueError("strict coverage failed")

    monkeypatch.setattr(score_v6, "score_run", fail_score)
    with pytest.raises(ValueError, match="strict coverage failed"):
        experiment.score_strict(output, "own", cohort)
    assert not (output / "results/own").exists()
    assert len(list((output / ".scoring_staging").glob("own-*"))) == 1


def test_scoring_requires_participant_results_before_publication(scored_run, monkeypatch):
    from src import score_v6
    output, cohort, _ = scored_run

    def incomplete_score(run_id, runs_dir, results_dir, **kwargs):
        assert kwargs["strict"] is True
        partial = results_dir / run_id / "scoring_v6"
        partial.mkdir(parents=True)
        (partial / "coverage.json").write_text('{"synthetic": "missing participant results"}')

    monkeypatch.setattr(score_v6, "score_run", incomplete_score)
    with pytest.raises(ValueError, match="required participant results"):
        experiment.score_strict(output, "own", cohort)
    assert not (output / "results/own").exists()
