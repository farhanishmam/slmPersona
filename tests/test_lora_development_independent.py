"""Independent LoRA development selection is explicit, frozen, and disjoint."""

import copy
import hashlib
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src import lora_data
from src import lora_development as development


INDEPENDENT_STUDY = "lora-development-independent-001"


def original_manifest():
    pids = [str(pid) for pid in range(1, 2059)]
    return {
        "dataset_revision": lora_data.DATASET_REVISION,
        "splits": {"train": pids[:1648], "validation": pids[1648:1853], "test": pids[1853:]},
        "evaluation_pids": ["1649", "1854", "1855", "1856"],
    }


def select(manifest=None, **kwargs):
    return development.select_independent_cohort(
        original_manifest() if manifest is None else manifest,
        study=INDEPENDENT_STUDY, **kwargs)


def test_selection_uses_only_untuned_original_validation_people_without_mutation():
    manifest = original_manifest()
    before = copy.deepcopy(manifest)
    result = select(manifest, prior_shared_validation_pids=["1650", "1651", "1651"])
    selected = result["new_development_pids"]
    prior = {"1649", "1650", "1651", "1854", "1855", "1856"}

    assert len(selected) == len(set(selected)) == 20
    assert set(selected) <= set(manifest["splits"]["validation"])
    assert not set(selected) & prior
    assert set(result["previous_tuning_pids"]) == prior
    assert set(result["exclude_from_final_lora_evaluation"]) == prior | set(selected)
    assert result["previous_shared_pilot_validation_pids"] == ["1650", "1651"]
    assert result["original_test_split_unchanged"] is True
    assert manifest == before


def test_selection_is_deterministic_order_independent_and_outcome_independent():
    manifest = original_manifest()
    first = select(manifest, prior_shared_validation_pids=["1650", "1651"])
    for split in manifest["splits"].values():
        split.reverse()
    manifest["evaluation_pids"].reverse()
    manifest["benchmark_outcomes"] = {pid: -999 for pid in manifest["splits"]["validation"]}
    repeated = select(manifest, prior_shared_validation_pids=["1651", "1650", "1650"])
    assert repeated == first

    pool = set(manifest["splits"]["validation"]) - set(first["previous_tuning_pids"])
    expected = sorted(sorted(pool, key=lambda pid: (
        hashlib.sha256(f"{INDEPENDENT_STUDY}:{pid}".encode()).hexdigest(), pid))[:20])
    assert first["new_development_pids"] == expected


def test_independent_selection_does_not_read_the_missing_paper_file(monkeypatch):
    def forbidden_read(*args, **kwargs):
        raise AssertionError("Independent selection attempted to read an external cohort")

    monkeypatch.setattr(pathlib.Path, "read_bytes", forbidden_read)
    monkeypatch.setattr(pathlib.Path, "read_text", forbidden_read)
    result = select()
    assert len(result["new_development_pids"]) == 20
    assert "paper_cohort_file_sha256" not in result
    assert "paper_holdout_pids" not in result


@pytest.mark.parametrize("count", [0, -1, 203])
def test_selection_rejects_invalid_count_or_insufficient_untuned_pool(count):
    with pytest.raises(ValueError):
        select(count=count, prior_shared_validation_pids=["1650", "1651"])


def test_selection_rejects_fully_consumed_validation_pool():
    manifest = original_manifest()
    with pytest.raises(ValueError):
        select(manifest, count=1, prior_shared_validation_pids=manifest["splits"]["validation"])


@pytest.mark.parametrize("change", [
    lambda m: m.update(dataset_revision="different-revision"),
    lambda m: m["splits"]["train"].pop(),
    lambda m: m["splits"]["train"].__setitem__(0, "2"),
    lambda m: m["splits"]["test"].__setitem__(0, m["splits"]["validation"][0]),
    lambda m: m.update(evaluation_pids=["1854", "1855", "1856"]),
    lambda m: m.update(evaluation_pids=["1854", "1854", "1855", "1856"]),
    lambda m: m.update(evaluation_pids=["1854", "1855", "1856", "unknown"]),
])
def test_selection_rejects_invalid_original_manifest(change):
    manifest = original_manifest()
    change(manifest)
    with pytest.raises(ValueError):
        select(manifest)


@pytest.mark.parametrize("shared_pids", [["unknown"], ["1"], ["1854"]])
def test_shared_validation_exclusions_must_be_known_original_validation_people(shared_pids):
    with pytest.raises(ValueError):
        select(prior_shared_validation_pids=shared_pids)


def test_frozen_independent_cohort_cannot_change_source_or_resample(tmp_path):
    path = tmp_path / "cohort.json"
    cohort = select()
    development.freeze_json(path, cohort)
    original = path.read_bytes()
    development.freeze_json(path, select())
    with pytest.raises(ValueError, match="Frozen record changed"):
        development.freeze_json(path, {**cohort, "cohort_source": "paper"})
    with pytest.raises(ValueError, match="Frozen record changed"):
        development.freeze_json(path, select(count=21))
    assert path.read_bytes() == original


def prepare_fixture(base, monkeypatch):
    pilot = base / "lora-validation-pilot-001" / "validation_summary.json"
    pilot.parent.mkdir(parents=True)
    pilot.write_text(json.dumps({"status": "complete", "completed_targets": 80,
                                "final_test_evaluated": False}))
    shared = base / "lora-smoke-001" / "bundle" / "shared" / "validation.jsonl"
    shared.parent.mkdir(parents=True)
    shared.write_text('{"pid": "1650"}\n{"pid": "1651"}\n')
    monkeypatch.setattr(lora_data, "load_manifest", lambda *args: original_manifest())
    monkeypatch.setattr(development, "MODEL_CAMPAIGNS", [])


def test_explicit_independent_preparation_passes_missing_paper_file_gate(tmp_path, monkeypatch):
    prepare_fixture(tmp_path, monkeypatch)
    campaign = tmp_path / INDEPENDENT_STUDY
    missing = tmp_path / "missing-original-paper-cohort.json"
    # Missing raw parquet deliberately stops preparation after cohort freezing.
    with pytest.raises(FileNotFoundError, match="Missing original pinned dataset"):
        development.prepare_campaign(tmp_path, campaign, 20, paper_cohort=missing,
                                     cohort_source="independent_lora")
    assert not missing.exists()
    cohort = json.loads((campaign / "cohort.json").read_text())
    assert cohort["new_development_pids"] == json.loads((campaign / "personal_pids.json").read_text())
    assert len(cohort["new_development_pids"]) == 20
    assert set(cohort["new_development_pids"]) <= set(original_manifest()["splits"]["validation"])


def test_default_paper_preparation_does_not_silently_fall_back(tmp_path, monkeypatch):
    prepare_fixture(tmp_path, monkeypatch)
    campaign = tmp_path / development.STUDY
    with pytest.raises(FileNotFoundError, match="Missing original paper development cohort"):
        development.prepare_campaign(tmp_path, campaign, 20,
                                     paper_cohort=tmp_path / "missing-original-paper-cohort.json")
    assert not (campaign / "cohort.json").exists()
    assert not (campaign / "personal_pids.json").exists()


@pytest.mark.parametrize("study_arguments", [[], ["--study", "lora-development-confirmation-001"]])
def test_independent_cli_cannot_reuse_default_paper_campaign(tmp_path, monkeypatch, study_arguments):
    def forbidden_runner(*args, **kwargs):
        raise AssertionError("Invalid independent campaign reached the runner")

    monkeypatch.setattr(development, "run_campaign", forbidden_runner)
    monkeypatch.setattr(sys, "argv", ["lora_development", "--drive-root", str(tmp_path),
                                      "--cohort-source", "independent_lora", "--prepare-only", *study_arguments])
    with pytest.raises(SystemExit) as error:
        development.main()
    assert error.value.code == 2
    assert not (tmp_path / "lora-development-confirmation-001").exists()
