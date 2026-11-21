"""Synthetic integrity checks for the explicit A100 40GB→80GB overlay."""
import copy
import inspect
import json
from pathlib import Path

import pytest

from scripts import lora_a10080_eval as overlay
from src import lora_development, lora_eval, lora_train


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


@pytest.fixture
def migration_case(tmp_path):
    campaign = tmp_path / overlay.STUDY
    bundle = campaign / "bundle"
    pids = [str(i) for i in range(200)]
    write(bundle / "manifest.json", {"evaluation_pids": pids})
    model = {"model": overlay.MODEL, "revision": overlay.REVISION, "epochs": 3, "learning_rate": 0.0004}
    write(campaign / "final_protocol.json", {"models": [model]})
    parsed = lora_train.parser().parse_args(lora_development.train_arguments(
        {**model, "pid": "0"}, bundle, campaign / "Qwen3-8B/adapters"))
    hyperparameters = lora_train.hyperparameters(parsed)
    old = {"python": "3.11.15", "packages": {"torch": "2.8.0"},
           "source_sha256": {"lora_train.py": "frozen-source"},
           "gpu": [{"name": "NVIDIA A100-SXM4-40GB", "memory_mib": 40960, "driver": "580.82.07"}]}
    new = copy.deepcopy(old)
    new["gpu"] = [{"name": "NVIDIA A100-SXM4-80GB", "memory_mib": 81920, "driver": "580.82.07"}]
    baseline, configs, paths = {}, {}, {}
    for index, pid in enumerate(pids):
        target = campaign / "Qwen3-8B/adapters/personal" / pid
        adapter = target / "adapter"
        adapter.mkdir(parents=True)
        for split in ("train", "validation"):
            support = bundle / "personal" / pid / (split + ".jsonl")
            support.parent.mkdir(parents=True, exist_ok=True)
            support.write_text('{"synthetic": "support data only"}\n')
        config = {"schema_version": 1, "mode": "personal", "pid": pid, "model": overlay.MODEL,
                  "model_revision": overlay.REVISION, "manifest_sha256": overlay.file_sha(bundle / "manifest.json"),
                  "environment": old if index < 155 else new, "hyperparameters": copy.deepcopy(hyperparameters),
                  "training_data_sha256": overlay.file_sha(bundle / "personal" / pid / "train.jsonl"),
                  "validation_data_sha256": overlay.file_sha(bundle / "personal" / pid / "validation.jsonl")}
        result = {"adapter_sha256": {"adapter_model.safetensors": "a" * 64}}
        write(target / "training_config.json", config)
        write(target / "training_result.json", result)
        configs[pid], paths[pid] = config, adapter
        if index < 155:
            baseline[str(target.relative_to(campaign))] = {
                "config_sha256": overlay.file_sha(target / "training_config.json"),
                "result_sha256": overlay.file_sha(target / "training_result.json"),
                "adapter_sha256": result["adapter_sha256"],
            }
    migration = {"study": overlay.STUDY, "campaign_dir": str(campaign), "model_revision": overlay.REVISION,
                 "from_environment": old, "to_environment": new, "baseline_fits": baseline,
                 "new_target_pids": pids[155:],
                 "original_files_sha256": {"final_protocol.json": overlay.file_sha(campaign / "final_protocol.json"),
                                           "bundle/manifest.json": overlay.file_sha(bundle / "manifest.json")},
                 "script_sha256": {"lora_a10080_eval.py": overlay.file_sha(overlay.__file__)}}
    manifest = campaign / "migration/manifest.json"
    write(manifest, migration)
    raw = campaign.parent / "lora-smoke-001/data/raw"
    argv = ["--bundle", str(bundle), "--adapters", str(campaign / "Qwen3-8B/adapters"),
            "--output", str(campaign / "Qwen3-8B/evaluation"), "--model", overlay.MODEL,
            "--revision", overlay.REVISION, "--conditions", *overlay.CONDITIONS,
            "--wave-dir", str(raw / "wave_split/chunks"),
            "--mapping", str(raw / "LLM_simulation_results/wave4_formatted_to_catalog_mapping.json")]
    return {"campaign": campaign, "manifest": manifest, "migration": migration,
            "argv": argv, "paths": paths, "configs": configs}


def gate(case):
    return overlay.MigrationGate(case["manifest"], case["migration"], case["argv"])


def test_both_hardware_groups_are_exact_and_identity_binds_every_adapter(migration_case):
    c = migration_case
    g = gate(c)
    before = copy.deepcopy(c["configs"])
    for pid, path in c["paths"].items():
        g.validate_training(path, c["configs"][pid], c["migration"]["to_environment"])
    identity = g.identity(c["paths"], c["migration"]["to_environment"])
    counts = list(identity["adapter_training_environment_sha256"].values())
    assert counts.count(overlay.value_sha(c["migration"]["from_environment"])) == 155
    assert counts.count(overlay.value_sha(c["migration"]["to_environment"])) == 45
    assert identity["manifest_sha256"] == overlay.file_sha(c["manifest"])
    assert identity["overlay_sha256"] == overlay.file_sha(overlay.__file__)
    assert c["configs"] == before


@pytest.mark.parametrize("change", ["packages", "source", "driver", "memory", "name", "script", "pid", "path"])
def test_unapproved_migration_identity_is_rejected(migration_case, change):
    c = migration_case
    m = c["migration"]
    if change == "packages": m["to_environment"]["packages"]["torch"] = "different"
    elif change == "source": m["to_environment"]["source_sha256"]["lora_train.py"] = "changed"
    elif change in {"driver", "name"}: m["to_environment"]["gpu"][0][change] = "unapproved"
    elif change == "memory": m["to_environment"]["gpu"][0]["memory_mib"] = 40960
    elif change == "script": m["script_sha256"]["lora_a10080_eval.py"] = "0" * 64
    elif change == "pid": m["new_target_pids"][-1] = "foreign"
    else:
        key = next(iter(m["baseline_fits"]))
        m["baseline_fits"]["../" + key] = m["baseline_fits"].pop(key)
    write(c["manifest"], m)
    with pytest.raises(ValueError): gate(c)


@pytest.mark.parametrize("flag,value", [("--output", "/tmp/foreign-output"), ("--bundle", "/tmp/foreign-bundle"),
                                       ("--model", "Qwen/Qwen3-4B"), ("--backend", "mock"),
                                       ("--dtype", "float16"), ("--max-context", "4096")])
def test_foreign_paths_models_or_recipes_are_rejected(migration_case, flag, value):
    c = migration_case
    if flag in c["argv"]: c["argv"][c["argv"].index(flag) + 1] = value
    else: c["argv"] += [flag, value]
    with pytest.raises(ValueError): gate(c)


@pytest.mark.parametrize("change", ["old-config", "old-result", "old-env", "new-env", "actual-env", "foreign-path"])
def test_adapter_provenance_cannot_be_relabelled_or_changed(migration_case, change):
    c = migration_case
    g = gate(c)
    pid = "155" if change == "new-env" else "0"
    path = c["paths"][pid]
    trained = copy.deepcopy(c["configs"][pid])
    actual = copy.deepcopy(c["migration"]["to_environment"])
    if change == "old-config": (path.parent / "training_config.json").write_text("changed")
    elif change == "old-result": (path.parent / "training_result.json").write_text("changed")
    elif change == "old-env": trained["environment"] = actual
    elif change == "new-env": trained["environment"] = c["migration"]["from_environment"]
    elif change == "actual-env": actual = c["migration"]["from_environment"]
    else: path = path.parent.parent / "foreign/adapter"
    with pytest.raises(ValueError): g.validate_training(path, trained, actual)


@pytest.mark.parametrize("change", ["learning-rate", "epochs", "rank", "seed", "target-modules",
                                    "model", "revision", "pid", "mode", "manifest", "train-data", "validation-data"])
def test_new_80gb_fits_must_use_full_original_recipe_and_support_data(migration_case, change):
    c = migration_case
    g = gate(c)
    path = c["paths"]["155"]
    trained = copy.deepcopy(c["configs"]["155"])
    hyperparameter_changes = {"learning-rate": ("learning_rate", 0.0002), "epochs": ("epochs", 5),
                             "rank": ("rank", 16), "seed": ("seed", 43),
                             "target-modules": ("target_modules", ["q_proj"])}
    if change in hyperparameter_changes:
        key, value = hyperparameter_changes[change]
        trained["hyperparameters"][key] = value
    elif change in {"train-data", "validation-data"}:
        split = "train" if change == "train-data" else "validation"
        (c["campaign"] / "bundle/personal/155" / (split + ".jsonl")).write_text("changed synthetic support")
    else:
        key, value = {"model": ("model", "Qwen/Qwen3-4B"), "revision": ("model_revision", "0" * 40),
                      "pid": ("pid", "156"), "mode": ("mode", "shared"),
                      "manifest": ("manifest_sha256", "0" * 64)}[change]
        trained[key] = value
    # Even rewriting the new config consistently cannot bypass the registered recipe.
    write(path.parent / "training_config.json", trained)
    with pytest.raises(ValueError, match="training identity, recipe, or support data"):
        g.validate_training(path, trained, c["migration"]["to_environment"])


@pytest.mark.parametrize("artifact", ["final_protocol.json", "bundle/manifest.json"])
def test_migration_binds_original_protocol_and_bundle(migration_case, artifact):
    c = migration_case
    path = c["campaign"] / artifact
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="protocol or bundle changed"):
        gate(c)


def test_incomplete_or_changed_manifest_cannot_become_evaluation_identity(migration_case):
    c = migration_case
    g = gate(c)
    with pytest.raises(ValueError, match="incomplete"):
        g.identity(c["paths"], c["migration"]["to_environment"])
    for pid, path in c["paths"].items():
        g.validate_training(path, c["configs"][pid], c["migration"]["to_environment"])
    c["manifest"].write_text(c["manifest"].read_text() + " ")
    with pytest.raises(ValueError, match="changed"):
        g.identity(c["paths"], c["migration"]["to_environment"])


def test_legacy_evaluation_is_rejected_even_with_resume(migration_case):
    c = migration_case
    write(c["campaign"] / "Qwen3-8B/evaluation/experiment.json", {"environment": c["migration"]["from_environment"]})
    c["argv"].append("--resume")
    with pytest.raises(ValueError, match="legacy"):
        gate(c)


def test_exact_migration_resume_passes_precheck_but_keeps_full_original_guard(migration_case):
    c = migration_case
    identity = {"environment": c["migration"]["to_environment"], "hardware_migration": {
        "manifest_sha256": overlay.file_sha(c["manifest"]), "overlay_sha256": overlay.file_sha(overlay.__file__)}}
    write(c["campaign"] / "Qwen3-8B/evaluation/experiment.json", identity)
    with pytest.raises(ValueError, match="explicit"):
        gate(c)
    c["argv"].append("--resume")
    gate(c)
    # The original output guard still rejects any change beyond the migration fields.
    changed = copy.deepcopy(identity); changed["different"] = True
    with pytest.raises(ValueError, match="Resume rejected"):
        lora_eval.guard_output(c["campaign"] / "Qwen3-8B/evaluation", changed, resume=True)


def test_frozen_evaluator_contains_exactly_the_two_audited_sites():
    source = inspect.getsource(lora_eval.main)
    assert source.count(overlay.ENVIRONMENT_GATE) == 1
    assert source.count(overlay.IDENTITY_GATE) == 1


def test_overlay_binds_identity_before_guard_without_mutating_original_module(migration_case, monkeypatch):
    c = migration_case
    original_main = lora_eval.main
    fake_source = '''def main(argv=None):
    from types import SimpleNamespace
    paths = synthetic_paths
    identity_environment = synthetic_env
    if True:
        for path in paths.values():
            trained = synthetic_configs[path.parent.name]
GATE
    identity = {"environment": identity_environment}
    args = SimpleNamespace(output=synthetic_output, resume=False)
GUARD
    return identity
'''.replace("GATE", overlay.ENVIRONMENT_GATE).replace("GUARD", overlay.IDENTITY_GATE)
    monkeypatch.setattr(overlay.inspect, "getsource", lambda _: fake_source)
    for name, value in {"synthetic_paths": c["paths"], "synthetic_env": c["migration"]["to_environment"],
                        "synthetic_configs": c["configs"], "synthetic_output": c["campaign"] / "Qwen3-8B/evaluation"}.items():
        monkeypatch.setattr(lora_eval, name, value, raising=False)
    observed = []

    def guard(output, identity, resume):
        assert "hardware_migration" in identity
        assert len(identity["hardware_migration"]["adapter_training_environment_sha256"]) == 200
        observed.append(identity)

    monkeypatch.setattr(lora_eval, "guard_output", guard)
    result = overlay.run_evaluation(c["argv"], c["manifest"], c["migration"])
    assert observed == [result] and observed[0] is result
    assert lora_eval.main is original_main
    assert not hasattr(lora_eval, "_migration_validate_training")


def test_source_drift_fails_before_any_evaluation(migration_case, monkeypatch):
    c = migration_case
    monkeypatch.setattr(overlay.inspect, "getsource", lambda _: "def main(argv=None): return None")
    with pytest.raises(ValueError, match="audited overlay sites"):
        overlay.run_evaluation(c["argv"], c["manifest"], c["migration"])
