"""CPU integrity tests for the read-only four-model loss-check provenance gate v2."""
import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts import lora_loss_check_preflight_v2 as preflight
from src import lora_development, lora_eval, lora_train


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


@pytest.fixture
def campaign_case(tmp_path, monkeypatch):
    campaign = tmp_path / preflight.STUDY
    bundle = campaign / "bundle"
    pids = [str(i) for i in range(200)]
    for pid in pids:
        for split in ("train", "validation"):
            path = bundle / "personal" / pid / f"{split}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"pid": pid, "split": split}) + "\n")
    files = {str(p.relative_to(bundle)): preflight.sha(p) for p in bundle.rglob("*.jsonl")}
    write(bundle / "manifest.json", {"schema_version": 1, "files": files, "evaluation_pids": pids,
                                    "personal_question_splits": {p: {"train": ["A"], "validation": ["B"]}
                                                                 for p in pids}})
    old = {"python": "3.11.15", "packages": {"torch": "2.8.0"}, "source_sha256": {"synthetic": "frozen"},
           "gpu": [{"name": "NVIDIA A100-SXM4-40GB", "memory_mib": 40960, "driver": "580.82.07"}]}
    new = copy.deepcopy(old)
    new["gpu"] = [{"name": "NVIDIA A100-SXM4-80GB", "memory_mib": 81920, "driver": "580.82.07"}]
    models = [{"model": model, "revision": revision, "epochs": 3, "learning_rate": preflight.LEARNING_RATES[model]}
              for model, revision in preflight.MODELS.items()]
    protocol = {"study": preflight.STUDY, "source_id": preflight.SOURCE_ID, "environment": old,
                "evaluation_pids": pids, "donor_map": lora_eval.derangement(pids, 42), "seed": 42,
                "bundle_sha256": preflight.sha(bundle / "manifest.json"), "models": models}
    write(campaign / "final_protocol.json", protocol)
    for name in preflight.ORIGINAL_FILES - {"final_protocol.json", "bundle/manifest.json"}:
        write(campaign / name, {"synthetic": name})
    baseline, records = {}, {}
    for model in models:
        short = model["model"].split("/")[-1]
        arguments = lora_development.train_arguments({**model, "pid": "0"}, bundle, campaign / short / "adapters")
        hp = lora_train.hyperparameters(lora_train.parser().parse_args(arguments))
        for i, pid in enumerate(pids):
            relative = f"{short}/adapters/personal/{pid}"
            target = campaign / relative
            (target / "adapter").mkdir(parents=True)
            (target / "adapter/adapter_model.safetensors").write_bytes(f"synthetic-{short}-{pid}".encode())
            config = {"schema_version": 1, "mode": "personal", "pid": pid, "model": model["model"],
                      "model_revision": model["revision"], "manifest_sha256": protocol["bundle_sha256"],
                      "environment": new if short == "Qwen3-8B" and i >= 155 else old,
                      "hyperparameters": hp, "training_data_sha256": preflight.sha(bundle / "personal" / pid / "train.jsonl"),
                      "validation_data_sha256": preflight.sha(bundle / "personal" / pid / "validation.jsonl")}
            write(target / "training_config.json", config)
            result = {**{k: config[k] for k in ("model", "model_revision", "manifest_sha256", "mode", "pid")},
                      "status": "complete", "config_sha256": lora_train.canonical_hash(config),
                      "validation_metrics": {"eval_loss": 1.5},
                      "adapter_sha256": {"adapter_model.safetensors": preflight.sha(target / "adapter/adapter_model.safetensors")}}
            write(target / "training_result.json", result)
            record = {"config_sha256": preflight.sha(target / "training_config.json"),
                      "result_sha256": preflight.sha(target / "training_result.json"),
                      "adapter_sha256": result["adapter_sha256"]}
            records[relative] = record
            if short != "Qwen3-8B" or i < 155:
                baseline[relative] = record
    migration = {"study": preflight.STUDY, "campaign_dir": str(campaign), "source_id": preflight.SOURCE_ID,
                 "source_archive_sha256": preflight.ARCHIVE_SHA256,
                 "model_revision": preflight.MODELS["Qwen/Qwen3-8B"], "scientific_settings_changed": [],
                 "hardware_changed": ["gpu.name", "gpu.memory_mib"], "from_environment": old, "to_environment": new,
                 "new_target_pids": pids[155:], "baseline_fits": baseline,
                 "original_files_sha256": {n: preflight.sha(campaign / n) for n in preflight.ORIGINAL_FILES}}
    migration_dir = campaign / "hardware_migrations" / preflight.MIGRATION_NAME
    manifest = migration_dir / "migration.json"
    write(manifest, migration)
    digest = preflight.sha(manifest)
    monkeypatch.setattr(preflight, "MIGRATION_SHA256", digest)
    # Source verification is tested separately using a complete synthetic archive/manifest.
    monkeypatch.setattr(preflight, "verify_source", lambda *args: None)
    for pid in pids[155:]:
        relative = f"Qwen3-8B/adapters/personal/{pid}"
        write(migration_dir / "new_fits" / f"{pid}.json",
              {"target": relative, "hardware_migration_sha256": digest, **records[relative]})
    return {"campaign": campaign, "migration": manifest, "migration_dir": migration_dir,
            "old": old, "new": new}


def check(case, model="Qwen/Qwen3-8B", **kwargs):
    return preflight.verify(case["campaign"], model, **kwargs)


@pytest.mark.parametrize("model,groups", [("Qwen/Qwen3-0.6B", {"A100-40GB": 200, "A100-80GB": 0}),
                                         ("Qwen/Qwen3-1.7B", {"A100-40GB": 200, "A100-80GB": 0}),
                                         ("Qwen/Qwen3-4B", {"A100-40GB": 200, "A100-80GB": 0}),
                                         ("Qwen/Qwen3-8B", {"A100-40GB": 155, "A100-80GB": 45})])
def test_registered_inventory_passes_without_any_write(campaign_case, model, groups, capsys):
    campaign = campaign_case["campaign"]
    before = {str(p): (p.stat().st_mtime_ns, preflight.sha(p)) for p in campaign.rglob("*") if p.is_file()}
    report = check(campaign_case, model)
    assert report["status"] == "passed" and report["n_adapters"] == 200
    assert report["training_hardware_counts"] == groups
    assert not report["runtime_checked"] and report["diagnostic_environment"] is None
    assert len(report["adapter_records_sha256"]) == 64
    assert {str(p): (p.stat().st_mtime_ns, preflight.sha(p)) for p in campaign.rglob("*") if p.is_file()} == before
    assert "200/200" in capsys.readouterr().err


@pytest.mark.parametrize("change", ["missing", "wrong-manifest", "wrong-result", "wrong-target"])
def test_new_fit_requires_its_exact_migration_receipt(campaign_case, change):
    path = campaign_case["migration_dir"] / "new_fits/155.json"
    if change == "missing":
        path.unlink()
    else:
        receipt = preflight.read(path)
        key = {"wrong-manifest": "hardware_migration_sha256", "wrong-result": "result_sha256",
               "wrong-target": "target"}[change]
        receipt[key] = "changed"
        write(path, receipt)
    with pytest.raises(ValueError, match="receipt"):
        check(campaign_case)


@pytest.mark.parametrize("group,pid", [("legacy", "0"), ("new", "155")])
def test_recorded_training_loss_cannot_change(campaign_case, group, pid):
    path = campaign_case["campaign"] / f"Qwen3-8B/adapters/personal/{pid}/training_result.json"
    result = preflight.read(path)
    result["validation_metrics"]["eval_loss"] += 0.02
    write(path, result)
    with pytest.raises(ValueError, match="Original fit changed|receipt"):
        check(campaign_case)


@pytest.mark.parametrize("field", ["hyperparameters", "environment", "training_data_sha256", "validation_data_sha256"])
def test_self_consistent_new_config_still_must_match_frozen_recipe(campaign_case, field):
    target = campaign_case["campaign"] / "Qwen3-8B/adapters/personal/155"
    config = preflight.read(target / "training_config.json")
    if field == "hyperparameters":
        config[field]["learning_rate"] = 0.0002
    elif field == "environment":
        config[field] = campaign_case["old"]
    else:
        config[field] = "0" * 64
    write(target / "training_config.json", config)
    result = preflight.read(target / "training_result.json")
    result["config_sha256"] = lora_train.canonical_hash(config)
    write(target / "training_result.json", result)
    with pytest.raises(ValueError, match="frozen settings/environment|different .* data"):
        check(campaign_case)


@pytest.mark.parametrize("artifact", ["weights", "manifest", "protocol", "bundle-data"])
def test_changed_provenance_or_data_is_rejected(campaign_case, artifact):
    campaign = campaign_case["campaign"]
    path = {"weights": campaign / "Qwen3-8B/adapters/personal/155/adapter/adapter_model.safetensors",
            "manifest": campaign_case["migration"], "protocol": campaign / "final_protocol.json",
            "bundle-data": campaign / "bundle/personal/0/validation.jsonl"}[artifact]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        check(campaign_case)


def test_runtime_may_change_gpu_but_not_packages(campaign_case, monkeypatch):
    current = copy.deepcopy(campaign_case["old"])
    current["gpu"] = [{"name": "NVIDIA L4", "memory_mib": 23034, "driver": "different-diagnostic-driver"}]
    monkeypatch.setattr(lora_train, "environment", lambda: current)
    report = check(campaign_case, check_runtime=True)
    assert report["runtime_checked"] and report["diagnostic_environment"] == current
    current["packages"]["torch"] = "different"
    with pytest.raises(ValueError, match="Diagnostic Python, packages or executed source"):
        check(campaign_case, check_runtime=True)


def test_constants_match_the_actual_frozen_protocol():
    path = Path(__file__).resolve().parents[1] / "outputs/lora-final-analysis-20261115/final_protocol.json"
    protocol = preflight.read(path)
    assert {m["model"]: m["revision"] for m in protocol["models"]} == preflight.MODELS
    assert {m["model"]: m["learning_rate"] for m in protocol["models"]} == preflight.LEARNING_RATES
    assert all(m["epochs"] == 3 for m in protocol["models"])


@pytest.mark.parametrize("model", ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"])
@pytest.mark.parametrize("field", ["revision", "learning_rate", "epochs"])
def test_small_models_cannot_adopt_a_different_recipe(campaign_case, monkeypatch, model, field):
    # Rebind the synthetic manifest so this exercises the recipe check itself,
    # not merely the outer immutable-file hash check.
    path = campaign_case["campaign"] / "final_protocol.json"
    protocol = preflight.read(path)
    entry = next(m for m in protocol["models"] if m["model"] == model)
    entry[field] = {"revision": "0" * 40, "learning_rate": 0.001, "epochs": 5}[field]
    write(path, protocol)
    migration = preflight.read(campaign_case["migration"])
    migration["original_files_sha256"]["final_protocol.json"] = preflight.sha(path)
    write(campaign_case["migration"], migration)
    monkeypatch.setattr(preflight, "MIGRATION_SHA256", preflight.sha(campaign_case["migration"]))
    with pytest.raises(ValueError, match="Frozen model revision or training recipe differs"):
        check(campaign_case, model)


@pytest.mark.parametrize("model", ["Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"])
def test_small_model_reference_losses_remain_bound_to_original_fits(campaign_case, model):
    path = campaign_case["campaign"] / model.split("/")[-1] / "adapters/personal/0/training_result.json"
    result = preflight.read(path)
    result["validation_metrics"]["eval_loss"] += 0.02
    write(path, result)
    with pytest.raises(ValueError, match="Original fit changed"):
        check(campaign_case, model)


@pytest.mark.parametrize("change", ["none", "changed", "extra", "archive", "traversal"])
def test_source_verification_uses_pinned_archive_and_executed_files(tmp_path, monkeypatch, change):
    repo, campaign = tmp_path / "repo", tmp_path / "campaign"
    (repo / "src").mkdir(parents=True)
    campaign.mkdir()
    (campaign / "source.zip").write_bytes(b"synthetic archive")
    script = repo / "src/lora_train.py"
    script.write_text("# synthetic frozen source\n")
    files = {"src/lora_train.py": preflight.sha(script)}
    if change == "traversal":
        files["../foreign"] = "0" * 64
    source_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    write(repo / "SOURCE_MANIFEST.json", {"files": files, "source_id": source_id})
    monkeypatch.setattr(preflight, "SOURCE_ID", source_id)
    monkeypatch.setattr(preflight, "ARCHIVE_SHA256", preflight.sha(campaign / "source.zip"))
    if change == "changed": script.write_text("# changed\n")
    elif change == "extra": (repo / "src/lora_unreviewed.py").write_text("# extra\n")
    elif change == "archive": (campaign / "source.zip").write_bytes(b"different")
    if change == "none":
        preflight.verify_source(repo, campaign)
    else:
        with pytest.raises(ValueError):
            preflight.verify_source(repo, campaign)
