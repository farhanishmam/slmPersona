"""Read-only provenance gate for all four frozen support-loss diagnostic models (v2).

Run from the extracted, verified campaign source with this external script added:
  python scripts/lora_loss_check_preflight_v2.py --campaign CAMPAIGN --model Qwen/Qwen3-8B --check-runtime

JSON is printed to stdout, progress to stderr. No model is loaded and no campaign,
receipt, adapter, or diagnostic output is created or changed. The diagnostic GPU
may differ from training; its unchanged loss-reproduction gate remains mandatory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
STUDY = "lora-final-paper-holdout-n200-001"
SOURCE_ID = "79ed913f80aa601b1e7db996679bfa2f08b28a1a92df6ef3b04bb356e9b8ced9"
ARCHIVE_SHA256 = "98d5759cdd71e263b45785c5fe9d752fff56304217676bb49789edfc0f9142e9"
MIGRATION_NAME = "a100-40gb-to-80gb-20261114"
MIGRATION_SHA256 = "8242eb7416d7fa2d8a26ddfecb1175542e13ef3bd03941fb27c22c05a220e39d"
MODELS = {"Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
          "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
          "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
          "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218"}
LEARNING_RATES = {model: 0.0002 if model == "Qwen/Qwen3-0.6B" else 0.0004 for model in MODELS}
ORIGINAL_FILES = {"final_protocol.json", "notebook_config.json", "source.zip",
                  "bundle/manifest.json", "cohort.json", "personal_pids.json"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path):
    return json.loads(Path(path).read_text())


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def verify_source(repo: Path, campaign: Path) -> None:
    require(sha(campaign / "source.zip") == ARCHIVE_SHA256, "Frozen source archive changed")
    manifest = read(repo / "SOURCE_MANIFEST.json")
    identity = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
    require(identity == manifest.get("source_id") == SOURCE_ID, "Frozen source identity differs")
    for name, expected in manifest["files"].items():
        relative = PurePosixPath(name)
        path = repo / name
        require(not relative.is_absolute() and ".." not in relative.parts
                and path.resolve().is_relative_to(repo.resolve()) and not path.is_symlink()
                and path.is_file() and sha(path) == expected, f"Frozen source changed: {name}")
    expected = {name for name in manifest["files"] if name.startswith("src/lora_") and name.endswith(".py")}
    actual = {str(path.relative_to(repo)) for path in (repo / "src").glob("lora_*.py")}
    require(actual == expected, "Unexpected LoRA source files affect provenance")


def _hardware(old: dict, new: dict) -> None:
    require(set(old) == set(new) == {"python", "packages", "source_sha256", "gpu"},
            "Malformed training environments")
    require({k: v for k, v in old.items() if k != "gpu"}
            == {k: v for k, v in new.items() if k != "gpu"}, "Migration changed more than GPU hardware")
    for env, memory in ((old, 40), (new, 80)):
        require(env["gpu"] == [{"name": f"NVIDIA A100-SXM4-{memory}GB", "memory_mib": memory * 1024,
                               "driver": "580.82.07"}], "Unapproved training hardware")


def verify(campaign: Path, model: str, *, repo: Path = ROOT, check_runtime: bool = False) -> dict:
    """Verify one model's 200 immutable fits, including the registered 8B receipts."""
    campaign, repo = Path(campaign).resolve(), Path(repo).resolve()
    require(campaign.name == STUDY and model in MODELS, "Only the four registered final-campaign models are supported")
    migration_dir = campaign / "hardware_migrations" / MIGRATION_NAME
    migration_path = migration_dir / "migration.json"
    require(sha(migration_path) == MIGRATION_SHA256, "Migration differs from the independently reviewed manifest")
    migration = read(migration_path)
    require(migration.get("study") == STUDY and migration.get("campaign_dir") == str(campaign)
            and migration.get("source_id") == SOURCE_ID
            and migration.get("source_archive_sha256") == ARCHIVE_SHA256
            and migration.get("model_revision") == MODELS["Qwen/Qwen3-8B"]
            and migration.get("scientific_settings_changed") == []
            and migration.get("hardware_changed") == ["gpu.name", "gpu.memory_mib"],
            "Migration identity or approved boundary differs")
    progress("Checking frozen source and original campaign inputs (read only).")
    verify_source(repo, campaign)
    bindings = migration["original_files_sha256"]
    require(set(bindings) == ORIGINAL_FILES, "Original campaign file inventory differs")
    for name, expected in bindings.items():
        require(sha(campaign / name) == expected, f"Original campaign input changed: {name}")
    protocol = read(campaign / "final_protocol.json")
    old, new = migration["from_environment"], migration["to_environment"]
    _hardware(old, new)
    require(protocol.get("study") == STUDY and protocol.get("environment") == old
            and protocol.get("source_id") == SOURCE_ID, "Original protocol identity or environment differs")
    pids = protocol["evaluation_pids"]
    require(isinstance(pids, list) and len(pids) == len(set(pids)) == 200
            and all(isinstance(p, str) and re.fullmatch(r"[A-Za-z0-9_-]+", p) for p in pids),
            "Expected exactly 200 distinct registered participant IDs")
    new_pids = migration["new_target_pids"]
    require(isinstance(new_pids, list) and len(new_pids) == len(set(new_pids)) == 45
            and set(new_pids) <= set(pids), "Expected exactly 45 registered new 8B fits")
    baseline = migration["baseline_fits"]
    expected_baseline = {f"{size}/adapters/personal/{pid}"
                         for size in ("Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B")
                         for pid in pids if size != "Qwen3-8B" or pid not in new_pids}
    require(set(baseline) == expected_baseline and len(baseline) == 755,
            "Migration baseline does not contain the registered 755 fits")
    sys.path.insert(0, str(repo))
    from src import lora_data, lora_development, lora_eval, lora_train
    for module in (lora_data, lora_development, lora_eval, lora_train):
        require(Path(module.__file__).resolve().parent == repo / "src", "Imported source is outside verified repo")
    runtime = None
    if check_runtime:
        runtime = lora_train.environment()
        require({k: v for k, v in runtime.items() if k != "gpu"}
                == {k: v for k, v in old.items() if k != "gpu"},
                "Diagnostic Python, packages or executed source differ from training")
    bundle = campaign / "bundle"
    progress("Hash-checking the frozen support bundle.")
    manifest = lora_data.load_manifest(bundle)
    require(protocol["bundle_sha256"] == sha(bundle / "manifest.json")
            and manifest["evaluation_pids"] == pids
            and set(manifest["personal_question_splits"]) == set(pids), "Bundle cohort or question splits differ")
    require(protocol["donor_map"] == lora_eval.derangement(pids, protocol["seed"]), "Registered donor map differs")
    entries = [entry for entry in protocol["models"] if entry["model"] == model]
    require(len(entries) == 1 and entries[0]["revision"] == MODELS[model]
            and entries[0]["epochs"] == 3 and entries[0]["learning_rate"] == LEARNING_RATES[model],
            "Frozen model revision or training recipe differs")
    model_entry, short = entries[0], model.split("/")[-1]
    records, groups = {}, {"A100-40GB": 0, "A100-80GB": 0}
    for index, pid in enumerate(pids, 1):
        relative = f"{short}/adapters/personal/{pid}"
        target = campaign / relative
        legacy = relative in baseline
        expected_environment = old if legacy else new
        job = {**model_entry, "pid": pid}
        arguments = lora_development.train_arguments(job, bundle, campaign / short / "adapters")
        lora_development.completed_config(target, bundle, job, arguments, expected_environment)
        config, result = read(target / "training_config.json"), read(target / "training_result.json")
        for split, key in (("train", "training_data_sha256"), ("validation", "validation_data_sha256")):
            require(config.get(key) == sha(bundle / "personal" / pid / f"{split}.jsonl"),
                    f"Adapter {pid} used different {split} data")
        require(math.isfinite(float(result["validation_metrics"]["eval_loss"])),
                f"Adapter {pid} has nonfinite recorded validation loss")
        record = {"config_sha256": sha(target / "training_config.json"),
                  "result_sha256": sha(target / "training_result.json"),
                  "adapter_sha256": result["adapter_sha256"]}
        if legacy:
            require(record == baseline[relative], f"Original fit changed: {relative}")
        else:
            receipt_path = migration_dir / "new_fits" / f"{pid}.json"
            expected_receipt = {"target": relative, "hardware_migration_sha256": MIGRATION_SHA256, **record}
            require(receipt_path.is_file() and read(receipt_path) == expected_receipt,
                    f"Missing or changed 80GB fit receipt: {pid}")
            record["receipt_sha256"] = sha(receipt_path)
        records[pid] = record
        groups["A100-40GB" if legacy else "A100-80GB"] += 1
        if index % 20 == 0:
            progress(f"Validated {model}: {index}/200 adapters and provenance records.")
    require(sha(migration_path) == MIGRATION_SHA256, "Migration changed during audit")
    return {"status": "passed", "study": STUDY, "model": model, "n_adapters": len(records),
            "training_hardware_counts": groups, "migration_sha256": MIGRATION_SHA256,
            "source_id": SOURCE_ID, "source_archive_sha256": ARCHIVE_SHA256,
            "final_protocol_sha256": bindings["final_protocol.json"],
            "bundle_sha256": protocol["bundle_sha256"], "preflight_sha256": sha(Path(__file__)),
            "adapter_records_sha256": lora_train.canonical_hash(records),
            "runtime_checked": check_runtime, "diagnostic_environment": runtime,
            "note": "No model loaded or files written. Run unchanged loss-check dry run and reproduction smoke next."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--model", choices=tuple(MODELS), required=True)
    parser.add_argument("--check-runtime", action="store_true",
                        help="also require the frozen Python/packages/source; actual GPU may differ")
    args = parser.parse_args(argv)
    print(json.dumps(verify(args.campaign, args.model, check_runtime=args.check_runtime), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
