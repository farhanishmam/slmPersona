"""The paper's exact original cohort is required before further LoRA tuning."""
import copy
import hashlib
import json
import sys

import pytest

from src import lora_data
from src import lora_development as development


def original_manifest():
    pids = [str(p) for p in range(1, 2059)]
    return {"dataset_revision": lora_data.DATASET_REVISION,
            "splits": {"train": pids[:1648], "validation": pids[1648:1853], "test": pids[1853:]},
            "evaluation_pids": ["1", "2", "201", "202"]}


def seal_fixture(path, document, monkeypatch):
    """Pin test bytes explicitly, without weakening the production CLI gate."""
    payload = {k: v for k, v in document.items() if k != "payload_sha256_without_hash_field"}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False).encode()).hexdigest()
    document["payload_sha256_without_hash_field"] = digest
    path.write_text(json.dumps(document, indent=2) + "\n")
    monkeypatch.setattr(development, "PAPER_COHORT_FILE_SHA256", lora_data.hash_file(path))
    monkeypatch.setattr(development, "PAPER_COHORT_PAYLOAD_SHA256", digest)


@pytest.fixture
def cohort_file(tmp_path, monkeypatch):
    path = tmp_path / "layer_selection_cohort_n200_seed42.json"
    document = {"seed": 42, "dataset_revision": lora_data.DATASET_REVISION,
                "pids": [str(p) for p in range(1, 201)]}
    seal_fixture(path, document, monkeypatch)
    return path


def test_selection_preserves_paper_split_and_all_prior_tuning_exclusions(cohort_file):
    manifest = original_manifest()
    before = copy.deepcopy(manifest)
    result = development.select_cohort(manifest, paper_cohort=cohort_file,
                                       prior_shared_validation_pids=["3", "203", "203", "201"])
    selected = result["new_development_pids"]
    prior = {"1", "2", "3", "201", "202", "203"}
    assert len(selected) == len(set(selected)) == 20
    assert set(selected) <= set(result["paper_development_pids"])
    assert not set(selected) & prior
    assert not set(selected) & set(result["paper_holdout_pids"])
    assert len(result["paper_holdout_pids"]) == 1858
    assert result["previous_pilot_in_paper_holdout_pids"] == ["201", "202"]
    assert result["previous_shared_pilot_validation_pids"] == ["201", "203", "3"]
    assert result["previous_tuning_in_paper_holdout_pids"] == ["201", "202", "203"]
    assert len(result["conservative_final_eligible_pids"]) == 1855
    assert len(result["exclude_from_final_lora_evaluation"]) == 203
    assert not set(result["conservative_final_eligible_pids"]) & set(result["exclude_from_final_lora_evaluation"])
    assert result["counts"]["previous_shared_pilot_validation"] == 3
    assert result["counts"]["provisional_final_eligible"] == 1855
    assert result["final_cohort_status"].startswith("not frozen")
    assert result["paper_cohort_file_sha256"] == lora_data.hash_file(cohort_file)
    assert result["original_test_split_unchanged"] is True
    assert manifest == before


def test_selection_is_deterministic_and_ignores_input_split_order(cohort_file):
    manifest = original_manifest()
    first = development.select_cohort(manifest, paper_cohort=cohort_file)
    for values in manifest["splits"].values():
        values.reverse()
    manifest["evaluation_pids"].reverse()
    assert development.select_cohort(manifest, paper_cohort=cohort_file) == first
    available = set(first["paper_development_pids"]) - set(first["previous_pilot_development_pids"])
    expected = sorted(sorted(available, key=lambda p: (hashlib.sha256(
        f"{development.STUDY}:{p}".encode()).hexdigest(), p))[:20])
    assert first["new_development_pids"] == expected


def test_missing_original_file_has_no_seeded_fallback(tmp_path):
    with pytest.raises(FileNotFoundError, match="new seed-42 sample cannot replace"):
        development.select_cohort(original_manifest(), paper_cohort=tmp_path / "missing.json")


def test_changed_original_bytes_are_rejected_even_with_identical_json(cohort_file):
    cohort_file.write_text(cohort_file.read_text() + "\n")
    with pytest.raises(ValueError, match="file SHA-256 mismatch"):
        development.select_cohort(original_manifest(), paper_cohort=cohort_file)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(pids=d["pids"][:-1]), "200 unique"),
    (lambda d: d["pids"].__setitem__(0, d["pids"][1]), "200 unique"),
    (lambda d: d["pids"].__setitem__(0, "unknown"), "unknown participant"),
    (lambda d: d.update(pids={"pid": "1"}), "list of 200 unique"),
    (lambda d: d.update(seed=43), "seed must be 42"),
    (lambda d: d.update(dataset_revision="other"), "pinned dataset revision"),
])
def test_invalid_original_payloads_are_rejected(cohort_file, monkeypatch, change, message):
    document = json.loads(cohort_file.read_text())
    change(document)
    seal_fixture(cohort_file, document, monkeypatch)
    with pytest.raises(ValueError, match=message):
        development.select_cohort(original_manifest(), paper_cohort=cohort_file)


def test_internal_hash_must_match_payload_and_expected_identity(cohort_file, monkeypatch):
    document = json.loads(cohort_file.read_text())
    document["payload_sha256_without_hash_field"] = "0" * 64
    cohort_file.write_text(json.dumps(document))
    monkeypatch.setattr(development, "PAPER_COHORT_FILE_SHA256", lora_data.hash_file(cohort_file))
    with pytest.raises(ValueError, match="internal payload SHA-256 mismatch"):
        development.select_cohort(original_manifest(), paper_cohort=cohort_file)


@pytest.mark.parametrize("change, message", [
    (lambda d: d.update(dataset_revision="other"), "pinned dataset revision"),
    (lambda d: d["splits"]["train"].pop(), "2,058 unique"),
    (lambda d: d["splits"]["train"].__setitem__(0, "2"), "2,058 unique"),
    (lambda d: d.update(evaluation_pids=["1", "2", "3", "unknown"]), "four unique known"),
])
def test_invalid_original_lora_population_is_rejected(cohort_file, change, message):
    manifest = original_manifest()
    change(manifest)
    with pytest.raises(ValueError, match=message):
        development.select_cohort(manifest, paper_cohort=cohort_file)


@pytest.mark.parametrize("count", [0, -1, 199])
def test_request_cannot_exhaust_new_development_pool(cohort_file, count):
    with pytest.raises(ValueError, match="Insufficient independent"):
        development.select_cohort(original_manifest(), count=count, paper_cohort=cohort_file)


def test_shared_validation_participants_must_be_known(cohort_file):
    with pytest.raises(ValueError, match="shared-pilot validation contains unknown"):
        development.select_cohort(original_manifest(), paper_cohort=cohort_file,
                                   prior_shared_validation_pids=["unknown"])


def test_missing_cohort_stops_cli_before_cohort_write_or_training(tmp_path, monkeypatch):
    pilot = tmp_path / "lora-validation-pilot-001/validation_summary.json"
    pilot.parent.mkdir()
    pilot.write_text(json.dumps({"status": "complete", "completed_targets": 80,
                                "final_test_evaluated": False}))
    shared = tmp_path / "lora-smoke-001/bundle/shared/validation.jsonl"
    shared.parent.mkdir(parents=True)
    shared.write_text('{"pid": "3"}\n{"pid": "3"}\n')
    monkeypatch.setattr(lora_data, "load_manifest", lambda path: original_manifest())
    monkeypatch.setattr(sys, "argv", ["lora_development", "--drive-root", str(tmp_path),
                                      "--paper-cohort", str(tmp_path / "missing.json"), "--prepare-only"])
    with pytest.raises(FileNotFoundError, match="Missing original paper development cohort"):
        development.main()
    campaign = tmp_path / development.STUDY
    assert not (campaign / "cohort.json").exists()
    assert not (campaign / "personal_pids.json").exists()
    assert not (campaign / "bundle").exists()
    assert json.loads((campaign / "runner_status.json").read_text())["status"] == "failed"
