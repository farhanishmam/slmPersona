"""Post hoc, exploratory follow-ups to scratch-behavior-independent-001.

Each subcommand writes to its own fresh output directory and records its
protocol before anything is scored. Registered ``src/behavior_*.py`` modules are
imported read-only; the frozen run directory is only read and hash-checked.

seed-sweep
    Refit the selected width-128 recipe under fixed seeds on the same 1,108
    training participants. As in the registered recipe, early stopping uses the
    200 validation participants. Score those validation participants under own,
    empty and several stranger maps with the unchanged strict v6 grader. Seed 42
    must reproduce the frozen development fit before any other seed is fitted.
    The scratch test cohort is never loaded.

population-baseline
    A "most common answer" lookup fitted on the 1,108 training participants.
    It is scored on the LoRA final cohort and on the scratch validation cohort.
    The baseline uses no support history. From scored participants it uses only
    answer-free question metadata, to look up the exact question they were asked.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import behavior_experiment as be  # noqa: E402  (read-only use of the registered module)

FROZEN = ROOT / "outputs" / "scratch-behavior-independent-001"
LORA_DIR = ROOT / "outputs" / "lora-final-paper-holdout-n200-001"
LORA_COHORT = LORA_DIR / "inputs" / "cohort.json"
LORA_COMPARISONS = {
    "Qwen3-0.6B": LORA_DIR / "monitoring" / "Qwen3-0.6B-comparison-20261112.json",
    "Qwen3-1.7B": LORA_DIR / "monitoring" / "Qwen3-1.7B-comparison-20261112.json",
}
MAPPING = ROOT / "data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json"
WAVE_DIR = ROOT / "data/raw/wave_split/chunks"

SWEEP_STUDY = "scratch-behavior-seed-sweep-001"
BASELINE_STUDY = "population-baseline-001"
SWEEP_SEEDS = [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
MAP_SEEDS = [1, 2, 3, 4]
MIN_CELL = 10
QUERY_HASH = 128
CLEAN_COVERAGE = ("zero_credit_unconvertible_fields", "invalid_question_objects",
                  "participants_with_missing_fields", "duplicate_replies_in_raw_jsonl",
                  "replies_outside_participant_questions")


def log(**event):
    print(json.dumps({"at": be.now(), **event}, default=str), flush=True)


def normalized(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def frozen_artifacts():
    """Hash-check the frozen run and return its protocol, selection, and split."""
    protocol = json.loads((FROZEN / "protocol.json").read_text())
    frozen = json.loads((FROZEN / "frozen_model.json").read_text())
    if be.sha(FROZEN / "split.json") != protocol["split_sha256"]:
        raise ValueError("Frozen split changed")
    for key, name in (("protocol_sha256", "protocol.json"), ("encoder_sha256", "feature_encoder.json"),
                      ("codec_sha256", "target_codec.json"), ("checkpoint_sha256", frozen["checkpoint"])):
        if be.sha(FROZEN / name) != frozen[key]:
            raise ValueError(f"Frozen artifact changed: {name}")
    if be.sources(ROOT) != protocol["source_sha256"]:
        raise ValueError("Registered source files changed since the frozen run")
    split = json.loads((FROZEN / "split.json").read_text())
    return protocol, frozen, split


def start_output(out: Path, protocol: dict):
    """Fresh directory, or a resume whose protocol is byte-for-byte the same."""
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "protocol.json").exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty and has no protocol; choose a fresh output directory")
    be.immutable_json(out / "protocol.json", protocol)
    (out / "runs").mkdir(exist_ok=True)
    (out / "results").mkdir(exist_ok=True)


def publish_and_score(out: Path, run_id: str, rows: list, config: dict, cohort) -> dict:
    """Write deterministic predictions once, then score with the strict frozen v6 grader."""
    from src import score_v6
    run_dir = out / "runs" / run_id
    if run_dir.exists():
        saved = [json.loads(line) for line in (run_dir / "raw.jsonl").read_text().splitlines()]
        if saved != normalized(rows) or json.loads((run_dir / "run_config.json").read_text()) != normalized(config):
            raise ValueError(f"Existing predictions differ for {run_id}; preserve them and use a fresh directory")
    else:
        temporary = Path(tempfile.mkdtemp(prefix=".run-", dir=out / "runs"))
        be.atomic_json(temporary / "run_config.json", config)
        with (temporary / "raw.jsonl").open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        temporary.replace(run_dir)
    published = out / "results" / run_id
    if not (published / "scoring_v6" / "participant_summary.csv").exists():
        staging = Path(tempfile.mkdtemp(prefix=".score-", dir=out))
        score_v6.score_run(run_id, out / "runs", staging, strict=True, cohort=cohort)
        (staging / run_id).replace(published)
        staging.rmdir()
    metadata = json.loads((published / "scoring_v6" / "experiment_metadata.json").read_text())
    coverage = metadata["coverage"]
    if any(coverage[key] for key in CLEAN_COVERAGE):
        raise ValueError(f"Scoring coverage problem in {run_id}: {coverage}")
    return metadata


def participant_scores(out: Path, run_id: str):
    import pandas as pd
    table = pd.read_csv(out / "results" / run_id / "scoring_v6" / "participant_summary.csv", dtype={"pid": str})
    if table.pid.duplicated().any():
        raise ValueError(f"Duplicate participants in {run_id}")
    return table.set_index("pid").sort_index()


def bootstrap_ci(values: np.ndarray) -> list:
    from src import score_v6
    low, high = score_v6.ci95(score_v6.bootstrap_means({"v": np.asarray(values, dtype=float)})["v"])
    return [float(low), float(high)]


def describe(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()), "max": float(values.max())}


def file_hashes(out: Path) -> dict:
    """SHA-256 of every committed artifact (hidden staging and the manifest itself excluded)."""
    files = {}
    for path in sorted(out.rglob("*")):
        relative = path.relative_to(out)
        if path.is_file() and path.name != "run_manifest.json" and not any(p.startswith(".") for p in relative.parts):
            files[str(relative)] = be.sha(path)
    return files


def derangement(pids: list, seed: int) -> dict:
    order = [pids[i] for i in np.random.default_rng(seed).permutation(len(pids))]
    donors = {pid: order[(i + 1) % len(order)] for i, pid in enumerate(order)}
    if any(pid == donor for pid, donor in donors.items()) or set(donors.values()) != set(pids):
        raise ValueError("Not a derangement")
    return donors


# --------------------------------------------------------------------------- seed sweep

def sweep_protocol(parent_protocol, frozen, split, maps):
    trial = next(t for t in parent_protocol["trials"] if t["name"] == frozen["selected_trial"])
    return {
        "study": SWEEP_STUDY,
        "status": "Post hoc and exploratory; designed after the parent test result was seen",
        "parent_study": be.STUDY,
        "parent_frozen_model_sha256": be.sha(FROZEN / "frozen_model.json"),
        "parent_split_sha256": parent_protocol["split_sha256"],
        "registered_source_sha256": parent_protocol["source_sha256"],
        "environment": be.environment(),
        "recipe": {key: value for key, value in trial.items() if key != "seed"},
        "seeds": SWEEP_SEEDS,
        "seed_42_gate": ("Seed 42 must reproduce the frozen width-128 development fit (training data hashes, "
                         "best epoch, best validation loss, and every weight tensor) before other seeds run"),
        "training_participants": "the parent's 1,108 training participants",
        "early_stopping_and_scored_cohort": ("the parent's 200 validation participants; because early stopping "
                                             "uses own-support loss on the same people, own-condition levels "
                                             "and own-minus contrasts are optimistic (upper bounds)"),
        "conditions": ["own", "empty", "stranger"],
        "stranger_maps": {"registered": "parent split.json donor_maps.validation",
                          **{f"map{s}": f"cycle over numpy default_rng({s}).permutation of sorted validation PIDs"
                             for s in MAP_SEEDS}},
        "stranger_map_sha256": {name: be.digest(m) for name, m in maps.items()},
        "grader": "unchanged frozen v6 grader, strict coverage",
        "summaries": ["per-seed scores and contrasts with participant-bootstrap 95% CIs",
                      "across-seed mean, SD, min, max; rank of seed 42",
                      "SD across seeds of the map-averaged own-minus-stranger contrast",
                      "SD across stranger maps of the seed-averaged own-minus-stranger contrast",
                      "seed-averaged per-person contrasts with participant-bootstrap 95% CIs"],
        "bootstrap": {"unit": "participant", "n": 10000, "seed": 42},
        "test_cohort_loaded": False,
    }


def seed_gate(destination: Path, frozen: dict):
    import torch
    reference = FROZEN / "development" / frozen["selected_trial"]
    ours = json.loads((destination / "training_identity.json").read_text())
    theirs = json.loads((reference / "training_identity.json").read_text())
    for key in ("data_sha256", "config", "source_sha256", "input_dim", "query_dim", "target_specs"):
        if ours[key] != theirs[key]:
            raise ValueError(f"Seed-42 gate failed on training identity field {key!r}")
    summary = json.loads((destination / "summary.json").read_text())
    selected = next(t for t in frozen["trials"] if t["config"]["name"] == frozen["selected_trial"])
    if (summary["best_epoch"], summary["best_validation_loss"]) != (selected["best_epoch"], selected["best_validation_loss"]):
        raise ValueError("Seed-42 gate failed: best epoch or validation loss differs")
    a = torch.load(destination / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    b = torch.load(reference / "best.pt", map_location="cpu", weights_only=True)["model_state"]
    if a.keys() != b.keys() or any(not torch.equal(a[key], b[key]) for key in a):
        raise ValueError("Seed-42 gate failed: weights differ")
    return {"passed": True, "best_epoch": summary["best_epoch"], "best_validation_loss": summary["best_validation_loss"],
            "weights_identical": True,
            "checkpoint_file_identical": be.sha(destination / "best.pt") == be.sha(reference / "best.pt")}


def seed_sweep(out: Path):
    import torch
    from src import behavior_data as data, behavior_targets as targets, behavior_model as model, score_v6
    parent_protocol, frozen, split = frozen_artifacts()
    partitions = be.split_partitions(split)
    train_ids, val_ids, test_ids = partitions["train"], sorted(partitions["validation"]), set(partitions["test"])
    if set(train_ids) & test_ids or set(val_ids) & test_ids or set(train_ids) & set(val_ids):
        raise ValueError("Partitions overlap")
    maps = {"registered": split["donor_maps"]["validation"]}
    maps.update({f"map{s}": derangement(val_ids, s) for s in MAP_SEEDS})
    for name, donors in maps.items():
        if set(donors) != set(val_ids) or any(pid == donor for pid, donor in donors.items()):
            raise ValueError(f"Stranger map {name} is not a derangement of the validation cohort")
    protocol = sweep_protocol(parent_protocol, frozen, split, maps)
    start_output(out, protocol)
    log(stage="protocol_written", study=SWEEP_STUDY)

    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    train = data.load_rows(ROOT, train_ids, include_targets=True)
    validation = data.load_rows(ROOT, val_ids, include_targets=True)
    if {row["pid"] for row in train + validation} & test_ids:
        raise ValueError("Test participant loaded")
    excluded = data.benchmark_qids(ROOT)
    train_features = [data.structured_support(row, excluded) for row in train]
    val_features = [data.structured_support(row, excluded) for row in validation]
    encoder = data.FeatureEncoder.fit(train_features)
    if normalized(encoder.to_dict()) != json.loads((FROZEN / "feature_encoder.json").read_text()):
        raise ValueError("Rebuilt feature encoder differs from the frozen encoder")
    mapping = json.loads(MAPPING.read_text())
    codec = targets.fit_targets(train, mapping)
    if normalized(codec.to_dict()) != json.loads((FROZEN / "target_codec.json").read_text()):
        raise ValueError("Rebuilt target codec differs from the frozen codec")
    x_train, x_val = encoder.transform(train_features), encoder.transform(val_features)
    y_train, y_val = codec.transform(train), codec.transform(validation)
    q_train = codec.query_features(targets.metadata_rows(train), n_hash=QUERY_HASH)
    metadata = targets.metadata_rows(validation)
    q_val = codec.query_features(metadata, n_hash=QUERY_HASH)
    codec.weights_from_targets(y_train)
    codec.weights_from_targets(y_val)
    del train, validation, train_features, val_features
    ordered = [row["pid"] for row in metadata]
    if ordered != val_ids:
        raise ValueError("Validation metadata order differs from feature order")
    position = {pid: index for index, pid in enumerate(ordered)}
    cohort = score_v6.load_cohort(str(WAVE_DIR), str(MAPPING))
    script_sha = be.sha(Path(__file__))
    recipe = {key: value for key, value in protocol["recipe"].items() if key != "name"}

    gate = None
    for seed in SWEEP_SEEDS:
        destination = out / "fits" / f"seed-{seed}"
        if (destination / "summary.json").exists():
            summary = json.loads((destination / "summary.json").read_text())
        else:
            summary = model.fit(x_train, y_train, x_val, y_val, codec.target_specs, {**recipe, "seed": seed},
                                destination, train_query=q_train, val_query=q_val)
        if seed == 42:
            gate = seed_gate(destination, frozen)
            be.atomic_json(out / "seed42_gate.json", gate)
            log(stage="seed42_gate", **gate)
        log(stage="fitted", seed=seed, best_epoch=summary["best_epoch"],
            best_validation_loss=summary["best_validation_loss"], epochs=summary["epochs_completed"])
        fitted = model.load_checkpoint(destination / "best.pt")
        checkpoint_sha = be.sha(destination / "best.pt")
        runs = [("own", None), ("empty", None)] + [("stranger", name) for name in maps]
        for condition, map_name in runs:
            donors = {pid: pid if condition == "own" else None if condition == "empty" else maps[map_name][pid]
                      for pid in ordered}
            inputs = x_val[[position[donors[pid]] for pid in ordered]] if condition == "stranger" else x_val
            predictions = model.predict(fitted, inputs, present=condition != "empty", query=q_val)
            rows = codec.decode(predictions, metadata)
            for row in rows:
                row["support_donor"] = donors[row["pid"]]
            be.validate_raw(rows, metadata, donors)
            run_id = f"seed-{seed}-{condition}" + (f"-{map_name}" if map_name else "")
            config = {"model": f"ScratchBehavior-MLP-{frozen['selected_trial']}-seed{seed}",
                      "model_revision": checkpoint_sha, "backend": "pytorch_structured", "condition": condition,
                      "stranger_map": map_name, "elicitation": "v6_per_question", "cot": False, "temperature": None,
                      "study": SWEEP_STUDY, "script_sha256": script_sha,
                      "prediction_rule": "Deterministic structured heads, serialized through unchanged v6 parsers"}
            publish_and_score(out, run_id, rows, config, cohort)
            log(stage="scored", run=run_id)
    summary = summarize_sweep(out, maps)
    be.atomic_json(out / "summary.json", summary)
    be.atomic_json(out / "run_manifest.json", {"completed_at": be.now(), "script_sha256": script_sha,
                                               "files": file_hashes(out)})
    log(stage="complete", study=SWEEP_STUDY)
    return summary


def summarize_sweep(out: Path, maps: dict) -> dict:
    map_names = list(maps)
    per_seed, grids = [], {}
    human = None
    for seed in SWEEP_SEEDS:
        tables = {"own": participant_scores(out, f"seed-{seed}-own"),
                  "empty": participant_scores(out, f"seed-{seed}-empty"),
                  **{m: participant_scores(out, f"seed-{seed}-stranger-{m}") for m in map_names}}
        index = tables["own"].index
        for name, table in tables.items():
            if not table.index.equals(index):
                raise ValueError("Participant sets differ across runs")
            if human is None:
                human = table.human_accuracy.to_numpy()
            elif not np.array_equal(human, table.human_accuracy.to_numpy()):
                raise ValueError("Human benchmark differs across runs")
        scores = {name: 100 * table.model_accuracy.to_numpy() for name, table in tables.items()}
        stranger_mean = np.mean([scores[m] for m in map_names], axis=0)
        grids[seed] = {"own": scores["own"], "empty": scores["empty"], "stranger_registered": scores["registered"],
                       "stranger_map_mean": stranger_mean, **{f"stranger_{m}": scores[m] for m in map_names}}
        contrasts = {
            "own_minus_stranger_registered": scores["own"] - scores["registered"],
            "own_minus_stranger_map_mean": scores["own"] - stranger_mean,
            "own_minus_empty": scores["own"] - scores["empty"],
            "stranger_registered_minus_empty": scores["registered"] - scores["empty"],
            "stranger_map_mean_minus_empty": stranger_mean - scores["empty"],
        }
        fit = json.loads((out / "fits" / f"seed-{seed}" / "summary.json").read_text())
        per_seed.append({
            "seed": seed, "best_epoch": fit["best_epoch"], "best_validation_loss": fit["best_validation_loss"],
            "scores": {"own": float(scores["own"].mean()), "empty": float(scores["empty"].mean()),
                       **{f"stranger_{m}": float(scores[m].mean()) for m in map_names}},
            "own_minus_stranger_by_map": {m: float((scores["own"] - scores[m]).mean()) for m in map_names},
            "contrasts": {name: {"delta": float(v.mean()), "ci95": bootstrap_ci(v)} for name, v in contrasts.items()},
        })
    contrast_names = list(per_seed[0]["contrasts"])
    across = {name: describe([row["contrasts"][name]["delta"] for row in per_seed]) for name in contrast_names}
    across["empty_score"] = describe([row["scores"]["empty"] for row in per_seed])
    across["own_score"] = describe([row["scores"]["own"] for row in per_seed])
    ranks = {}
    for name in ("own_minus_stranger_registered", "own_minus_empty", "stranger_registered_minus_empty"):
        ordered = sorted(per_seed, key=lambda row: row["contrasts"][name]["delta"], reverse=True)
        ranks[name] = 1 + [row["seed"] for row in ordered].index(42)
    seed_by_map = np.array([[row["own_minus_stranger_by_map"][m] for m in map_names] for row in per_seed])
    variance = {
        "sd_across_seeds_of_map_averaged_own_minus_stranger": float(seed_by_map.mean(axis=1).std(ddof=1)),
        "sd_across_maps_of_seed_averaged_own_minus_stranger": float(seed_by_map.mean(axis=0).std(ddof=1)),
        "seed_averaged_own_minus_stranger_by_map": dict(zip(map_names, map(float, seed_by_map.mean(axis=0)))),
        "mean_within_seed_sd_across_maps": float(seed_by_map.std(axis=1, ddof=1).mean()),
    }
    averaged = {key: np.mean([grids[s][key] for s in SWEEP_SEEDS], axis=0)
                for key in ("own", "empty", "stranger_registered", "stranger_map_mean")}
    seed_averaged = {
        "own_minus_stranger_registered": averaged["own"] - averaged["stranger_registered"],
        "own_minus_stranger_map_mean": averaged["own"] - averaged["stranger_map_mean"],
        "own_minus_empty": averaged["own"] - averaged["empty"],
        "stranger_map_mean_minus_empty": averaged["stranger_map_mean"] - averaged["empty"],
    }
    return {
        "study": SWEEP_STUDY, "status": "post hoc, exploratory", "n_participants": int(len(human)),
        "cohort": "parent validation cohort (also the early-stopping cohort)",
        "human_retest_score": float(100 * human.mean()),
        "per_seed": per_seed, "across_seeds": across, "seed_42_rank_of_10_descending": ranks,
        "variance": variance,
        "seed_averaged_per_person_contrasts": {name: {"delta": float(v.mean()), "ci95": bootstrap_ci(v)}
                                               for name, v in seed_averaged.items()},
        "seed_averaged_scores": {key: float(value.mean()) for key, value in averaged.items()},
    }


# --------------------------------------------------------------------------- population baseline

def population_statistic(values: np.ndarray, spec: dict) -> float:
    values = np.asarray(values, dtype=float)
    if spec["score_type"] == "binary":
        categories, counts = np.unique(values, return_counts=True)
        return float(categories[np.argmax(counts)])  # ties: smallest category
    if spec["score_type"] == "ordinal":
        return float(np.quantile(values, 0.5, method="lower"))
    if spec["score_type"] in ("numeric", "anchor_decile"):
        return float(np.median(values))
    raise ValueError(f"Unsupported score type {spec['score_type']}")


def fit_lookup(specs, y: np.ndarray, query: np.ndarray):
    head_level, cells = [], []
    for head, spec in enumerate(specs):
        observed = np.isfinite(y[:, head])
        if not observed.any():
            raise ValueError(f"No training values for {spec['key']}")
        head_level.append(population_statistic(y[observed, head], spec))
        groups = {}
        for person in np.flatnonzero(observed):
            groups.setdefault(query[person, head].tobytes(), []).append(y[person, head])
        cells.append({key: (population_statistic(values, spec), len(values))
                      for key, values in groups.items() if len(values) >= MIN_CELL})
    return head_level, cells


def predict_lookup(specs, query: np.ndarray, head_level, cells, use_cells: bool):
    people, heads = query.shape[:2]
    predictions = np.empty((people, heads), dtype=float)
    present = np.linalg.norm(query, axis=2) > 0
    used_cell = np.zeros((people, heads), dtype=bool)
    for person in range(people):
        for head in range(heads):
            cell = cells[head].get(query[person, head].tobytes()) if use_cells else None
            predictions[person, head] = cell[0] if cell else head_level[head]
            used_cell[person, head] = cell is not None
    return predictions, present, used_cell


def baseline_protocol(parent_protocol, cohorts):
    return {
        "study": BASELINE_STUDY,
        "status": "Post hoc and exploratory; designed after both the parent and LoRA 0.6B/1.7B results were seen",
        "parent_study": be.STUDY,
        "parent_frozen_model_sha256": be.sha(FROZEN / "frozen_model.json"),
        "parent_split_sha256": parent_protocol["split_sha256"],
        "codec": "parent target_codec.json (fitted on the 1,108 training participants)",
        "training_population": "the parent's 1,108 training participants' Wave 1-3 benchmark answers",
        "statistic_by_score_type": {"binary": "training mode; ties go to the smallest category",
                                    "ordinal": "training lower median",
                                    "numeric": "training median", "anchor_decile": "training median"},
        "variants": {
            "lookup": (f"statistic among training participants shown the identical answer-free question text "
                       f"(same {QUERY_HASH}-dim hashed query vector, including price); used only when that cell "
                       f"has at least {MIN_CELL} training participants, otherwise the head-level statistic"),
            "head": "head-level statistic for every recipient, ignoring question text",
        },
        "min_cell": MIN_CELL,
        "cohorts": {name: {"n": len(pids), "pid_sha256": be.digest(sorted(pids))} for name, pids in cohorts.items()},
        "inputs_from_scored_participants": "answer-free question metadata only; no support history",
        "grader": "unchanged frozen v6 grader, strict coverage",
        "lora_comparison": ("descriptive comparison of means with the saved LoRA comparison JSONs; per-person LoRA "
                            "scores are not available locally, so no paired intervals. Not a decision input for "
                            "the pending confirmatory LoRA models"),
        "bootstrap": {"unit": "participant", "n": 10000, "seed": 42},
        "scratch_test_cohort_loaded": False,
    }


def population_baseline(out: Path, sweep: Path | None):
    from src import behavior_data as data, behavior_targets as targets, score_v6
    parent_protocol, frozen, split = frozen_artifacts()
    partitions = be.split_partitions(split)
    train_ids, val_ids, test_ids = partitions["train"], sorted(partitions["validation"]), set(partitions["test"])
    lora_ids = sorted(str(pid) for pid in json.loads(LORA_COHORT.read_text())["evaluation_pids"])
    if set(lora_ids) != set(split["exclusions"]["prior_lora_final_pids"]) or len(lora_ids) != 200:
        raise ValueError("LoRA final cohort differs from the parent's recorded exclusion")
    for name, pids in (("LoRA", lora_ids), ("validation", val_ids)):
        if set(pids) & set(train_ids) or set(pids) & test_ids:
            raise ValueError(f"{name} cohort overlaps training or the scratch test cohort")
    cohorts = {"lora-final": lora_ids, "scratch-validation": val_ids}
    protocol = baseline_protocol(parent_protocol, cohorts)
    start_output(out, protocol)
    log(stage="protocol_written", study=BASELINE_STUDY)

    codec = targets.TargetCodec.from_dict(json.loads((FROZEN / "target_codec.json").read_text()))
    specs = codec.target_specs
    train = data.load_rows(ROOT, train_ids, include_targets=True)
    y_train = codec.transform(train)
    q_train = codec.query_features(targets.metadata_rows(train), n_hash=QUERY_HASH)
    del train
    head_level, cells = fit_lookup(specs, y_train, q_train)
    cohort = score_v6.load_cohort(str(WAVE_DIR), str(MAPPING))
    script_sha = be.sha(Path(__file__))
    coverage = {}
    for cohort_name, pids in cohorts.items():
        rows = data.load_rows(ROOT, pids, include_targets=True)
        if {row["pid"] for row in rows} & test_ids:
            raise ValueError("Scratch test participant loaded")
        metadata = targets.metadata_rows(rows)
        del rows
        query = codec.query_features(metadata, n_hash=QUERY_HASH)
        donors = {row["pid"]: None for row in metadata}
        for variant in ("lookup", "head"):
            predictions, present, used_cell = predict_lookup(specs, query, head_level, cells, variant == "lookup")
            rows = codec.decode(predictions, metadata)
            for row in rows:
                row["support_donor"] = None
            be.validate_raw(rows, metadata, donors)
            run_id = f"{cohort_name}-{variant}"
            config = {"model": f"PopulationBaseline-{variant}", "model_revision": be.sha(FROZEN / "target_codec.json"),
                      "backend": "lookup_table", "condition": f"population_{variant}", "elicitation": "v6_per_question",
                      "cot": False, "temperature": None, "study": BASELINE_STUDY, "script_sha256": script_sha,
                      "prediction_rule": protocol["variants"][variant]}
            publish_and_score(out, run_id, rows, config, cohort)
            if variant == "lookup":
                by_task = {}
                for task in codec.tasks:
                    heads = [i for i, s in enumerate(specs) if s["task"] == task]
                    shown = present[:, heads]
                    by_task[task] = float(used_cell[:, heads][shown].mean()) if shown.any() else None
                coverage[cohort_name] = {"overall_cell_rate": float(used_cell[present].mean()),
                                         "cell_rate_by_task": by_task}
            log(stage="scored", run=run_id)
    be.atomic_json(out / "lookup_coverage.json", coverage)
    summary = summarize_baseline(out, codec, cohorts, coverage, sweep)
    be.atomic_json(out / "summary.json", summary)
    be.atomic_json(out / "run_manifest.json", {"completed_at": be.now(), "script_sha256": script_sha,
                                               "files": file_hashes(out)})
    log(stage="complete", study=BASELINE_STUDY)
    return summary


def task_table(out: Path, run_id: str) -> dict:
    import pandas as pd
    table = pd.read_csv(out / "results" / run_id / "scoring_v6" / "all_participant_task_scores.csv")
    grouped = table.groupby("task")[["model_accuracy", "human_accuracy"]].mean() * 100
    return {task: {"baseline": float(row.model_accuracy), "human_retest": float(row.human_accuracy)}
            for task, row in grouped.iterrows()}


def summarize_baseline(out: Path, codec, cohorts, coverage, sweep: Path | None) -> dict:
    result = {"study": BASELINE_STUDY, "status": "post hoc, exploratory", "cohorts": {}}
    for cohort_name in cohorts:
        entry = {}
        for variant in ("lookup", "head"):
            table = participant_scores(out, f"{cohort_name}-{variant}")
            model, human = 100 * table.model_accuracy.to_numpy(), 100 * table.human_accuracy.to_numpy()
            entry[variant] = {"n": int(len(table)), "score": float(model.mean()), "ci95": bootstrap_ci(model),
                              "human_retest_score": float(human.mean()),
                              "baseline_minus_human": {"delta": float((model - human).mean()),
                                                       "ci95": bootstrap_ci(model - human)},
                              "by_task": task_table(out, f"{cohort_name}-{variant}")}
        lookup, head = (participant_scores(out, f"{cohort_name}-{v}") for v in ("lookup", "head"))
        difference = 100 * (lookup.model_accuracy - head.model_accuracy).to_numpy()
        entry["lookup_minus_head"] = {"delta": float(difference.mean()), "ci95": bootstrap_ci(difference)}
        entry["lookup_cell_coverage"] = coverage[cohort_name]
        result["cohorts"][cohort_name] = entry
    lora = {}
    baseline = result["cohorts"]["lora-final"]["lookup"]["score"]
    for name, path in LORA_COMPARISONS.items():
        conditions = json.loads(path.read_text())["conditions"]
        lora[name] = {condition: {"score": float(score), "baseline_minus_condition": float(baseline - score)}
                      for condition, score in conditions.items()}
    result["lora_means_vs_lookup_baseline"] = {
        "note": "Descriptive means only; per-person LoRA scores are not local, so no paired intervals.",
        "lookup_baseline": baseline, "models": lora,
    }
    if sweep is not None and (sweep / "summary.json").exists():
        result["validation_network_vs_lookup"] = network_vs_lookup(out, sweep)
    return result


def network_vs_lookup(out: Path, sweep: Path) -> dict:
    lookup = participant_scores(out, "scratch-validation-lookup")
    rows = {}
    for label, seeds in (("seed_42", [42]), ("seed_average", SWEEP_SEEDS)):
        for condition in ("empty", "own"):
            tables = [participant_scores(sweep, f"seed-{s}-{condition}") for s in seeds]
            if any(not t.index.equals(lookup.index) for t in tables):
                raise ValueError("Validation participant sets differ")
            network = 100 * np.mean([t.model_accuracy.to_numpy() for t in tables], axis=0)
            difference = network - 100 * lookup.model_accuracy.to_numpy()
            rows[f"{label}_{condition}_minus_lookup"] = {"delta": float(difference.mean()),
                                                         "ci95": bootstrap_ci(difference)}
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("seed-sweep", "population-baseline"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sweep", type=Path, help="seed-sweep output, for the validation network-vs-lookup comparison")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if output == FROZEN.resolve() or LORA_DIR.resolve() in (output, *output.parents) or output == ROOT:
        parser.error("Choose a fresh output directory outside the frozen scratch and LoRA campaign folders")
    started = time.monotonic()
    if args.command == "seed-sweep":
        seed_sweep(output)
    else:
        population_baseline(output, args.sweep.resolve() if args.sweep else None)
    log(stage="finished", elapsed_seconds=round(time.monotonic() - started, 1))


if __name__ == "__main__":
    main()
