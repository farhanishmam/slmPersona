"""Separate participant-held-out, from-scratch structured behavior experiment.

Preparation and development never load the full scoring cohort or Wave-4
answers. The frozen v6 scorer is invoked only after selection is persisted.
This is supervised across people, not a replication of support-only LoRA.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = "scratch-behavior-independent-001"
CONDITIONS = ("own", "stranger", "empty")
DEVIATIONS = [
    "New supervised cross-participant prediction study, not a direct architecture comparison with personal LoRA.",
    "Training participants' benchmark Wave1-3 outcomes are supervised targets; original LoRA excluded benchmark QIDs globally.",
    "Randomly initialized structured network, not a language model, CORE replication, or pretrained model.",
    "Structured support answers only; free-text, form and multiselect answers are omitted.",
    "Answer-free query features include hashed question/context/option text and a price feature; no pretrained text encoder.",
    "Empty control keeps the recipient's query and uses a null support profile learned through profile dropout.",
    "New participant split excludes known prior development, final LoRA, and older local individual-result cohorts.",
    "Historical exposure through the original paper's aggregate analyses cannot be ruled out.",
    "One training seed; participant bootstrap intervals are pointwise and not multiplicity-adjusted.",
    "Frozen v6 full-cohort anchor deciles are used only for final scoring, never training or selection.",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        temporary = Path(stream.name)
    temporary.replace(path)


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Existing immutable artifact differs: {path}")
        return
    # Exclusive creation prevents concurrent processes silently replacing a protocol.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def sources(root):
    names = ["behavior_data.py", "behavior_targets.py", "behavior_model.py", "behavior_experiment.py",
             "lora_data.py", "lora_eval.py", "prompts_v6.py", "score_v6.py", "v6_core.py", "provenance.py"]
    return {"src/" + name: sha(root / "src" / name) for name in names}


def environment():
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: importlib.metadata.version(name)
                         for name in ("torch", "numpy", "pandas", "pyarrow")},
            "device": "cpu", "threads": 4}


def trial_configs():
    common = {"seed": 42, "max_epochs": 200, "patience": 20, "batch_size": 64,
              "learning_rate": 0.001, "weight_decay": 0.001, "dropout": 0.2,
              "profile_dropout": 0.2, "threads": 4, "min_delta": 1e-5, "checkpoint_every": 5}
    return [{**common, "name": f"width-{width}", "hidden": width} for width in (128, 256)]


def prepare(root, output):
    from src import behavior_data as data
    output.mkdir(parents=True, exist_ok=True)
    split = data.make_split(root, output, seed=42)
    expected = {"train": 1108, "validation": 200, "test": 200}
    # The actual split representation is checked here as well as by the data layer.
    partitions = split_partitions(split)
    if {key: len(partitions[key]) for key in expected} != expected:
        raise ValueError("Unexpected participant counts; inspect exclusions before proceeding")
    protocol = {
        "study": STUDY, "schema_version": 1, "split_sha256": sha(output / "split.json"),
        "source_sha256": sources(root), "environment": environment(),
        "trials": trial_configs(), "conditions": list(CONDITIONS),
        "selection": "Own-support validation loss; early stopping min_delta=1e-5 and patience=20; compare saved best checkpoints; candidate ties break by order; no test-based selection",
        "loss": "Equal mean over tasks, each task the mean of its observed field losses; normalized categorical CE and numeric L1",
        "target_column": "wave4_Q_wave1_3_A", "support_column": "wave1_3_persona_json",
        "wave4_policy": "Retest answers used only after model selection, in frozen v6 scoring",
        "query_hash_dimensions": 128, "primary_contrast": "own-minus-stranger",
        "secondary_contrast": "own-minus-empty", "bootstrap": {"unit": "participant", "n": 10000, "seed": 42},
        "deviations": DEVIATIONS,
    }
    immutable_json(output / "protocol.json", protocol)
    print(json.dumps({"stage": "prepared", "counts": expected, "test_labels_accessed": False}), flush=True)
    return protocol, split


def split_partitions(split):
    for name in ("splits", "partitions"):
        if name in split:
            return split[name]
    return {key: split[key] for key in ("train", "validation", "test")}


def validate_registration(root, output):
    from src import behavior_data as data
    protocol = json.loads((output / "protocol.json").read_text())
    if protocol["study"] != STUDY or protocol["split_sha256"] != sha(output / "split.json"):
        raise ValueError("Study or split changed")
    if protocol["source_sha256"] != sources(root) or protocol["environment"] != environment():
        raise ValueError("Code or environment changed; preserve this run and create a new registration")
    if protocol["trials"] != trial_configs():
        raise ValueError("Registered candidate settings changed")
    # Rehash source inputs and rediscover IDs only; never decode target columns.
    split = data.make_split(root, output, seed=42)
    return protocol, split


def develop(root, output):
    from src import behavior_data as data, behavior_targets as targets, behavior_model as model
    protocol, split = validate_registration(root, output)
    partitions = split_partitions(split)
    frozen_path = output / "frozen_model.json"
    if frozen_path.exists():
        frozen = validate_frozen(root, output)
        print(json.dumps({"stage": "already_frozen", "selected": frozen["selected_trial"]}), flush=True)
        return frozen
    if (output / "test_access.json").exists():
        raise ValueError("Test was already opened; further development is forbidden in this campaign")
    train = data.load_rows(root, partitions["train"], include_targets=True)
    validation = data.load_rows(root, partitions["validation"], include_targets=True)
    excluded_qids = data.benchmark_qids(root)
    train_features = [data.structured_support(row, excluded_qids) for row in train]
    val_features = [data.structured_support(row, excluded_qids) for row in validation]
    encoder = data.FeatureEncoder.fit(train_features)
    mapping = json.loads((root / "data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json").read_text())
    codec = targets.fit_targets(train, mapping)
    immutable_json(output / "feature_encoder.json", encoder.to_dict())
    immutable_json(output / "target_codec.json", codec.to_dict())
    x_train, x_val = encoder.transform(train_features), encoder.transform(val_features)
    y_train, y_val = codec.transform(train), codec.transform(validation)
    query_train = codec.query_features(targets.metadata_rows(train), n_hash=128)
    query_val = codec.query_features(targets.metadata_rows(validation), n_hash=128)
    if len(codec.tasks) != 17 or len(codec.target_specs) != 122 or len(codec.question_schemas) != 84:
        raise ValueError("Training schema differs from the audited frozen benchmark")
    codec.weights_from_targets(y_train)
    codec.weights_from_targets(y_val)
    print(json.dumps({"stage": "training", "input_features": int(x_train.shape[1]),
                      "target_heads": int(y_train.shape[1]), "query_features": int(query_train.shape[2]),
                      "test_labels_accessed": False}), flush=True)
    summaries = []
    for config in protocol["trials"]:
        destination = output / "development" / config["name"]
        summary_path = destination / "trial_summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text())
            if summary.get("config") != config or summary.get("checkpoint_sha256") != sha(destination / "best.pt"):
                raise ValueError("Completed trial differs from registered settings or checkpoint")
        else:
            fit_config = {key: value for key, value in config.items() if key != "name"}
            summary = model.fit(x_train, y_train, x_val, y_val, codec.target_specs, fit_config, destination,
                                train_query=query_train, val_query=query_val)
            summary = {**summary, "config": config, "checkpoint_sha256": sha(destination / "best.pt")}
            atomic_json(summary_path, summary)
        summaries.append(summary)
    chosen_index = min(range(len(summaries)), key=lambda index: summaries[index]["best_validation_loss"])
    chosen = summaries[chosen_index]
    checkpoint = output / "development" / chosen["config"]["name"] / "best.pt"
    frozen = {
        "frozen_at": now(), "protocol_sha256": sha(output / "protocol.json"),
        "selected_trial": chosen["config"]["name"], "checkpoint": str(checkpoint.relative_to(output)),
        "checkpoint_sha256": sha(checkpoint), "encoder_sha256": sha(output / "feature_encoder.json"),
        "codec_sha256": sha(output / "target_codec.json"),
        "selection_metric": "own-support validation loss", "best_validation_loss": chosen["best_validation_loss"],
        "best_epoch": chosen["best_epoch"], "trials": summaries, "test_labels_accessed": False,
    }
    immutable_json(frozen_path, frozen)
    print(json.dumps({"stage": "frozen", "selected": frozen["selected_trial"],
                      "validation_loss": frozen["best_validation_loss"], "test_labels_accessed": False}), flush=True)
    return frozen


def validate_frozen(root, output):
    validate_registration(root, output)
    frozen = json.loads((output / "frozen_model.json").read_text())
    checks = {"protocol_sha256": output / "protocol.json", "encoder_sha256": output / "feature_encoder.json",
              "codec_sha256": output / "target_codec.json", "checkpoint_sha256": output / frozen["checkpoint"]}
    if any(frozen[key] != sha(path) for key, path in checks.items()):
        raise ValueError("Frozen model artifacts changed")
    return frozen


def validate_raw(rows, metadata, donors):
    expected = {}
    for person in metadata:
        for order, item in enumerate(person["question_metadata"]):
            expected[(str(person["pid"]), order)] = item["question"]["QuestionID"]
    observed = set()
    for row in rows:
        key = (str(row["pid"]), int(row["request_order"]))
        if key not in expected or key in observed or row["qid"] != expected[key]:
            raise ValueError("Duplicate, foreign, or misordered prediction")
        if row.get("support_donor") != donors[key[0]] or not isinstance(row["raw_output"], str):
            raise ValueError("Invalid prediction provenance or serialization")
        observed.add(key)
    if observed != set(expected):
        raise ValueError("Incomplete prediction coverage")


def publish_predictions(output, condition, rows, config, metadata, donors):
    directory = output / "runs" / condition
    if directory.exists():
        if json.loads((directory / "run_config.json").read_text()) != config:
            raise ValueError("Existing prediction configuration changed")
        saved = [json.loads(line) for line in (directory / "raw.jsonl").read_text().splitlines()]
        validate_raw(saved, metadata, donors)
        if saved != rows:
            raise ValueError("Deterministic predictions differ from saved outputs")
        return
    output.joinpath("runs").mkdir(exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".predictions-", dir=output / "runs"))
    atomic_json(temporary / "run_config.json", config)
    with (temporary / "raw.jsonl").open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    validate_raw(rows, metadata, donors)
    temporary.replace(directory)


def compare_results(output, cohort, pids):
    import pandas as pd
    from src import score_v6
    order = sorted(pids, key=cohort.position.__getitem__)
    tables = {}
    for condition in CONDITIONS:
        table = pd.read_csv(output / "results" / condition / "scoring_v6/participant_summary.csv", dtype={"pid": str})
        if table.pid.duplicated().any() or set(table.pid) != set(order):
            raise ValueError("Scorer participant coverage differs")
        tables[condition] = table.set_index("pid").loc[order]
        if not np.isfinite(tables[condition][["model_accuracy", "human_accuracy"]].to_numpy()).all():
            raise ValueError("Nonfinite scored result")
    contrasts = []
    for right in ("stranger", "empty"):
        if not np.array_equal(tables["own"].human_accuracy, tables[right].human_accuracy):
            raise ValueError("Paired human benchmark mismatch")
        delta = (tables["own"].model_accuracy - tables[right].model_accuracy).to_numpy()
        low, high = score_v6.ci95(score_v6.bootstrap_means({"delta": delta})["delta"])
        contrasts.append({"left": "own", "right": right, "delta_points": float(100 * delta.mean()),
                          "ci95_low": float(100 * low), "ci95_high": float(100 * high)})
    report = {"study": STUDY, "n": len(order), "mock": False,
              "scores": {condition: float(100 * table.model_accuracy.mean()) for condition, table in tables.items()},
              "human_retest_score": float(100 * tables["own"].human_accuracy.mean()),
              "paired_contrasts": contrasts, "deviations": DEVIATIONS}
    immutable_json(output / "comparison.json", report)
    return report


def score_strict(output, condition, cohort):
    """Atomically publish strict results from the unchanged frozen scorer."""
    from src import score_v6
    published = output / "results" / condition
    identity = {"raw_sha256": sha(output / "runs" / condition / "raw.jsonl"),
                "run_config_sha256": sha(output / "runs" / condition / "run_config.json"),
                "frozen_model_sha256": sha(output / "frozen_model.json"), "strict": True}
    if published.exists():
        saved = json.loads((published / "score_complete.json").read_text())
        actual = {p.name: sha(p) for p in (published / "scoring_v6").iterdir() if p.is_file()}
        if saved != {**identity, "files": actual} or "participant_summary.csv" not in actual:
            raise ValueError("Published scoring artifacts changed")
        return
    staging = output / ".scoring_staging"
    staging.mkdir(exist_ok=True)
    attempt = Path(tempfile.mkdtemp(prefix=condition + "-", dir=staging))
    score_v6.score_run(condition, output / "runs", attempt, strict=True, cohort=cohort)
    files = {p.name: sha(p) for p in (attempt / condition / "scoring_v6").iterdir() if p.is_file()}
    if "participant_summary.csv" not in files:
        raise ValueError("Scorer did not produce required participant results")
    immutable_json(attempt / condition / "score_complete.json", {**identity, "files": files})
    published.parent.mkdir(exist_ok=True)
    (attempt / condition).replace(published)


def evaluation_hashes(output):
    paths = [output / "comparison.json"]
    for name in ("runs", "results"):
        paths += [p for p in (output / name).rglob("*") if p.is_file()]
    return {str(p.relative_to(output)): sha(p) for p in sorted(paths)}


def registered_donors(split, pids):
    donors = split["donor_maps"]["test"]
    if (set(donors) != set(pids) or set(donors.values()) != set(pids)
            or any(pid == donor for pid, donor in donors.items())):
        raise ValueError("Registered stranger map is not a full derangement")
    return donors


def evaluate(root, output):
    from src import behavior_data as data, behavior_targets as targets, behavior_model as model
    import torch
    frozen = validate_frozen(root, output)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    split = json.loads((output / "split.json").read_text())
    pids = split_partitions(split)["test"]
    access_path = output / "test_access.json"
    if not access_path.exists():
        immutable_json(access_path, {"opened_at": now(), "frozen_model_sha256": sha(output / "frozen_model.json"),
                                    "purpose": "Final one-time evaluation after model and recipe selection"})
    elif json.loads(access_path.read_text())["frozen_model_sha256"] != sha(output / "frozen_model.json"):
        raise ValueError("Model selection changed after test access")
    if (output / "evaluation_complete.json").exists():
        marker = json.loads((output / "evaluation_complete.json").read_text())
        if marker["files"] != evaluation_hashes(output):
            raise ValueError("Completed evaluation artifacts changed")
        return json.loads((output / "comparison.json").read_text())
    # No fitting occurs below. Target-bearing records are reduced to answer-free queries;
    # actual target scoring happens only after all deterministic predictions are committed.
    test_rows = data.load_rows(root, pids, include_targets=True)
    encoder = data.FeatureEncoder.from_dict(json.loads((output / "feature_encoder.json").read_text()))
    codec = targets.TargetCodec.from_dict(json.loads((output / "target_codec.json").read_text()))
    excluded_qids = data.benchmark_qids(root)
    x = encoder.transform([data.structured_support(row, excluded_qids) for row in test_rows])
    metadata = targets.metadata_rows(test_rows)
    del test_rows
    query = codec.query_features(metadata, n_hash=128)
    ordered = [str(row["pid"]) for row in metadata]
    donor_map = registered_donors(split, ordered)
    position = {pid: index for index, pid in enumerate(ordered)}
    checkpoint = output / frozen["checkpoint"]
    fitted = model.load_checkpoint(checkpoint)
    for condition in CONDITIONS:
        donors = {pid: pid if condition == "own" else donor_map[pid] if condition == "stranger" else None
                  for pid in ordered}
        inputs = x[[position[donors[pid]] for pid in ordered]] if condition == "stranger" else x
        predictions = model.predict(fitted, inputs, present=condition != "empty", query=query)
        rows = codec.decode(predictions, metadata)
        for row in rows:
            row["support_donor"] = donors[str(row["pid"])]
        config = {"model": "ScratchBehavior-MLP-" + frozen["selected_trial"],
                  "model_revision": frozen["checkpoint_sha256"], "backend": "pytorch_structured",
                  "condition": condition, "elicitation": "v6_per_question", "cot": False,
                  "frozen_model_sha256": sha(output / "frozen_model.json"), "temperature": None,
                  "prediction_rule": "Deterministic structured heads, serialized through unchanged v6 parsers"}
        publish_predictions(output, condition, rows, config, metadata, donors)
        print(json.dumps({"stage": "predicted", "condition": condition, "requests": len(rows)}), flush=True)
    from src import score_v6
    cohort = score_v6.load_cohort(str(root / "data/raw/wave_split/chunks"),
                                 str(root / "data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json"))
    for condition in CONDITIONS:
        score_strict(output, condition, cohort)
    report = compare_results(output, cohort, ordered)
    immutable_json(output / "evaluation_complete.json", {"completed_at": now(),
                   "files": evaluation_hashes(output), "n": len(ordered)})
    print(json.dumps({"stage": "complete", **report}), flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "develop", "evaluate", "all"), default="develop")
    args = parser.parse_args(argv)
    # The frozen Colab LoRA campaign has no shared path or process with this experiment.
    if "lora-final" in str(args.output) or args.output.resolve() == args.root.resolve():
        parser.error("Choose a separate behavior-experiment output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (args.output / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This behavioral experiment already has an active runner") from None
        try:
            if args.stage in ("prepare", "all"):
                prepare(args.root, args.output)
            if args.stage in ("develop", "all"):
                develop(args.root, args.output)
            if args.stage in ("evaluate", "all"):
                evaluate(args.root, args.output)
        except Exception as exc:
            atomic_json(args.output / "runner_error.json", {"at": now(), "type": type(exc).__name__, "message": str(exc)})
            raise


if __name__ == "__main__":
    main()
