"""Read-only verification of completed evaluations before a GPU transition.

Import the frozen campaign modules only when called. This module never invokes
generation, scoring, output guards, or writers, and never relabels old hardware.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def _read(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def _require(test, message):
    if not test:
        raise ValueError(message)


def verify_completed_evaluation(evaluation: Path, bundle: Path, model: dict,
                                pids: list[str], expected_environment: dict,
                                conditions=None, *, wave_dir=None, mapping=None,
                                expected_report=None):
    """Return a verified file inventory and report without modifying any byte.

    ``expected_report`` may be the corresponding evaluation_progress.json entry
    (comparison path/hash and report) or the report dictionary itself. Explicit
    wave_dir/mapping arguments are preferred; defaults use original campaign
    paths, never untrusted paths obtained from an experiment identity.
    """
    from src import lora_data, lora_development, lora_eval, lora_train, score_v6

    evaluation, bundle = Path(evaluation), Path(bundle)
    conditions = ["empty", "personal", "shuffled"] if conditions is None else list(conditions)
    _require(conditions == ["empty", "personal", "shuffled"], "Unexpected completed-evaluation conditions")
    _require(pids and len(pids) == len(set(pids)) and all(isinstance(pid, str) for pid in pids),
             "Invalid expected participant list")
    _require(evaluation.is_dir() and not evaluation.is_symlink(), "Missing or linked evaluation directory")
    _require(not any(path.is_symlink() for path in evaluation.rglob("*")), "Linked evaluation artifact")
    manifest = lora_data.load_manifest(bundle)
    _require(manifest.get("evaluation_pids") == pids and manifest.get("cohort_role") == "evaluation"
             and manifest.get("allowed_conditions") == conditions, "Evaluation cohort or condition boundary differs")
    sources = manifest.get("source_sha256", {})
    _require(bool(sources), "Bundle has no frozen scoring-data sources")
    original_files = [Path(name) for name in sources]
    _require(all(path.is_file() and lora_data.hash_file(path) == sources[str(path)] for path in original_files),
             "Original scoring-data source changed")
    _require(len({path.name for path in original_files}) == len(original_files), "Ambiguous scoring-data basenames")
    if wave_dir is None:
        parents = {path.parent.resolve() for path in original_files}
        _require(len(parents) == 1, "Specify the frozen scoring wave directory")
        wave_dir = parents.pop()
    wave_dir = Path(wave_dir)
    if mapping is None:
        mapping = bundle.parent.parent / "lora-smoke-001/data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json"
    mapping = Path(mapping)
    _require(mapping.is_file(), "Missing frozen scoring mapping")
    data_hashes = {path.name: lora_data.hash_file(path) for path in sorted(wave_dir.glob("*.parquet"))}
    _require(data_hashes == {path.name: sources[str(path)] for path in original_files},
             "Scoring wave directory differs from bundle sources")
    data_hashes["mapping"] = lora_data.hash_file(mapping)
    adapters = evaluation.parent / "adapters"
    paths, inventory = lora_eval.adapter_inventory(adapters, conditions, pids, bundle,
                                                   model["model"], model["revision"])
    _require(set(paths) == set(pids), "Adapter inventory coverage differs")
    for pid, path in paths.items():
        config = _read(path.parent / "training_config.json")
        _require(config.get("environment") == expected_environment,
                 "Completed evaluation adapter hardware/code environment differs")
        job = {**model, "pid": pid}
        arguments = lora_development.train_arguments(job, bundle, adapters)
        parsed = lora_train.parser().parse_args(arguments)
        _require(config.get("hyperparameters") == lora_train.hyperparameters(parsed),
                 "Completed evaluation adapter settings differ")
        for split in ("training", "validation"):
            filename = "train" if split == "training" else "validation"
            _require(config.get(split + "_data_sha256") == lora_data.hash_file(bundle / "personal" / pid / (filename + ".jsonl")),
                     "Completed evaluation adapter support-data hash differs")
    donor = lora_eval.derangement(pids, manifest["seed"])
    expected_identity = {
        "schema_version": 1, "bundle_sha256": lora_data.hash_file(bundle / "manifest.json"),
        "data_sha256": data_hashes, "model": model["model"], "model_revision": model["revision"],
        "conditions": conditions, "pids": pids, "donor_map": donor,
        "dtype": "bfloat16", "max_context": 8192, "backend": "transformers",
        "adapter_files": inventory, "source_sha256": lora_eval.source_hashes(),
        "environment": expected_environment, "dataset_revision": manifest["dataset_revision"], "mock": False,
    }
    identity = _read(evaluation / "experiment.json")
    _require(identity == expected_identity, "Completed evaluation identity differs from frozen inputs")
    experiment_sha = lora_eval.digest(identity)
    status = _read(evaluation / "evaluation_status.json")
    _require(status.get("status") == "complete" and status.get("experiment_sha256") == experiment_sha,
             "Evaluation is incomplete or has a foreign experiment identity")
    cohort = score_v6.load_cohort(str(wave_dir), str(mapping))
    _require(set(pids) <= set(cohort.people), "Frozen evaluation people missing from scoring data")
    expected = {(pid, order): item["question"]["QuestionID"] for pid in pids
                for order, item in enumerate(cohort.people[pid].items)}
    _require(bool(expected) and status.get("expected_requests_per_condition") == len(expected)
             and status.get("completed_requests") == {condition: len(expected) for condition in conditions},
             "Completed request counts differ from scoring data")
    scores = {}
    for condition in conditions:
        run_dir = evaluation / "runs" / condition
        config = _read(run_dir / "run_config.json")
        expected_config = {
            "run_id": condition, "condition": "lora_" + condition,
            "model": model["model"], "model_revision": model["revision"], "backend": "transformers",
            "engine": {"transformers": {"dtype": "bfloat16"}}, "elicitation": "v6_per_question",
            "temperature": 0.0, "cot": False, "experiment_sha256": experiment_sha,
        }
        _require(config == expected_config, "Completed generation settings differ")
        raw = run_dir / "raw.jsonl"
        done = lora_eval.load_done(raw, expected, donor if condition == "shuffled" else {})
        _require(done == set(expected), "Completed generation coverage differs")
        published = evaluation / "results" / condition
        score_dir = published / "scoring_v6"
        marker = _read(run_dir / "score_complete.json")
        _require(marker == _read(published / "score_complete.json"), "Score completion markers differ")
        files = marker.get("files", {})
        _require(marker.get("condition") == condition and marker.get("raw_sha256") == lora_data.hash_file(raw)
                 and marker.get("experiment_sha256") == experiment_sha
                 and isinstance(files, dict) and "participant_summary.csv" in files and score_dir.is_dir()
                 and set(files) == {path.name for path in score_dir.iterdir() if path.is_file()}
                 and all(Path(name).name == name and (score_dir / name).is_file()
                         and lora_data.hash_file(score_dir / name) == digest for name, digest in files.items()),
                 "Completed scored artifacts changed")
        with (score_dir / "participant_summary.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        _require(len(rows) == len(pids) and {row.get("pid") for row in rows} == set(pids),
                 "Scored participant coverage differs")
        table = {row["pid"]: (float(row["model_accuracy"]), float(row["human_accuracy"])) for row in rows}
        _require(all(math.isfinite(value) and 0 <= value <= 1 for values in table.values() for value in values),
                 "Scored participant values are invalid")
        scores[condition] = table
    report = _read(evaluation / "comparison.json")
    comparison_sha = lora_data.hash_file(evaluation / "comparison.json")
    _require(status.get("comparison_sha256") == comparison_sha, "Completed comparison checksum differs")
    contrasts = report.get("paired_contrasts", [])
    _require(report.get("mock") is False and report.get("n") == len(pids)
             and set(report.get("conditions", {})) == set(conditions) and len(contrasts) == 2
             and {(row.get("left"), row.get("right")) for row in contrasts}
             == {("personal", "empty"), ("personal", "shuffled")}, "Malformed completed comparison")
    for condition in conditions:
        mean = 100 * sum(scores[condition][pid][0] for pid in pids) / len(pids)
        _require(math.isclose(report["conditions"][condition], mean, rel_tol=0, abs_tol=1e-9),
                 "Comparison mean differs from scored participants")
        _require(all(scores[condition][pid][1] == scores["empty"][pid][1] for pid in pids),
                 "Human benchmark differs across conditions")
    for row in contrasts:
        delta = 100 * sum(scores[row["left"]][pid][0] - scores[row["right"]][pid][0] for pid in pids) / len(pids)
        _require(row.get("n") == len(pids) and math.isclose(row["delta_pp"], delta, rel_tol=0, abs_tol=1e-9)
                 and all(math.isfinite(row[key]) for key in ("delta_pp", "ci95_low_pp", "ci95_high_pp"))
                 and row["ci95_low_pp"] <= row["ci95_high_pp"], "Completed contrast differs or is invalid")
    if expected_report is not None:
        if "report" in expected_report:
            _require(expected_report.get("comparison_sha256") == comparison_sha
                     and Path(expected_report.get("comparison", "")).resolve() == (evaluation / "comparison.json").resolve(),
                     "Recorded comparison inventory differs")
            expected_report = expected_report["report"]
        _require(expected_report == report, "Recorded comparison report differs")
    files = {str(path.relative_to(evaluation)): lora_data.hash_file(path)
             for path in sorted(evaluation.rglob("*")) if path.is_file()}
    return {"files": files, "report": report, "comparison_sha256": comparison_sha,
            "experiment_sha256": experiment_sha}
