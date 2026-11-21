"""Participant-disjoint data preparation for the exploratory scratch predictor.

This module never reads Wave-4 retest answers. Split construction reads only
participant identifiers (and hashes opaque source bytes). Support feature and
encoder vocabularies must be fitted using the frozen training partition only.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from src.lora_data import DATASET_REVISION, answer_text, hash_file, questions
from src.prompts_v6 import remove_answers


STUDY = "scratch-behavior-independent-001"
INPUT_DIR = Path("outputs/lora-final-paper-holdout-n200-001/inputs")
MAPPING_PATH = Path("data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json")
CHUNK_DIR = Path("data/raw/wave_split/chunks")
SUPPORT_COLUMN = "wave1_3_persona_json"
TARGET_COLUMN = "wave4_Q_wave1_3_A"


def _json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _ids(values: Iterable, label: str) -> set[str]:
    raw = [str(value) for value in values]
    if len(raw) != len(set(raw)) or any(not value for value in raw):
        raise ValueError(f"Duplicate or empty participant IDs in {label}")
    return set(raw)


def _rank(pids: Iterable[str], namespace: str, seed: int) -> list[str]:
    return sorted(pids, key=lambda pid: (hashlib.sha256(f"{namespace}:{seed}:{pid}".encode()).hexdigest(), pid))


def _donors(pids: list[str], split: str, seed: int) -> dict[str, str]:
    order = _rank(pids, f"{STUDY}:donor:{split}", seed)
    if len(order) < 2:
        raise ValueError("A stranger mapping needs at least two participants")
    return {pid: order[(i + 1) % len(order)] for i, pid in enumerate(order)}


def _build_split(universe: set[str], paper: set[str], tuning: set[str], final: set[str], historical: set[str], seed: int) -> dict:
    if (len(universe), len(paper), len(tuning), len(final), len(historical)) != (2058, 200, 84, 200, 100):
        raise ValueError("Participant source counts differ from the audited experiment")
    prior = paper | tuning | final
    if len(paper | tuning) != 278 or len(prior) != 478 or final & (paper | tuning):
        raise ValueError("Previously frozen cohort exclusions differ from the audit")
    excluded = prior | historical
    if not excluded <= universe or len(excluded) != 550:
        raise ValueError("Historical exclusions differ from the audited 550-person union")
    available = universe - excluded
    ranked = _rank(available, STUDY, seed)
    splits = {"test": sorted(ranked[:200]), "validation": sorted(ranked[200:400]), "train": sorted(ranked[400:])}
    if [len(splits[k]) for k in ("train", "validation", "test")] != [1108, 200, 200]:
        raise ValueError("Unexpected train/validation/test counts")
    return {
        "schema_version": 1,
        "study": STUDY,
        "seed": seed,
        "dataset_revision": DATASET_REVISION,
        "selection_method": "sha256_namespace_seed_pid_v1",
        "selection_namespace": STUDY,
        "selection_uses_benchmark_outcomes": False,
        "splits": splits,
        "donor_maps": {name: _donors(pids, name, seed) for name, pids in splits.items()},
        "exclusions": {
            "paper_development_pids": sorted(paper),
            "prior_lora_tuning_pids": sorted(tuning),
            "prior_lora_final_pids": sorted(final),
            "historical_result_pids": sorted(historical),
            "all_pids": sorted(excluded),
        },
        "counts": {"universe": len(universe), "excluded": len(excluded), "eligible": len(available), **{k: len(v) for k, v in splits.items()}},
        "evaluation_scope": "Newly held out for this experiment, excluding known previous tuning/final cohorts and local individual-result participants; not a claim of no historical use in any other study.",
        "target_policy": "Wave1-3 benchmark labels may supervise training participants only; validation labels select settings; test labels remain sealed until the final protocol is frozen. Wave4 retest answers are never training targets.",
    }


def benchmark_qids(root: Path | str) -> set[str]:
    """Read all 84 globally excluded benchmark IDs from answer-free metadata."""
    entries = json.loads((Path(root) / MAPPING_PATH).read_text())
    if not isinstance(entries, list) or any(not isinstance(e, dict) or not e.get("QuestionID") for e in entries):
        raise ValueError("Malformed benchmark mapping")
    ids = {str(entry["QuestionID"]) for entry in entries}
    if len(ids) != 84:
        raise ValueError("Expected the frozen mapping's 84 benchmark QuestionIDs")
    return ids


def _chunk_paths(root: Path) -> list[Path]:
    files = sorted((root / CHUNK_DIR).glob("wave_persona_chunk_*.parquet"))
    if not files:
        raise FileNotFoundError("No raw Twin2K parquet chunks")
    return files


def make_split(root: Path | str, output: Path | str, seed: int = 42) -> dict:
    """Freeze the audited split before any target column is selected or decoded.

    Existing split files are accepted only if their complete deterministic
    payload and source-file hashes still agree; they are never overwritten.
    """
    import pyarrow.parquet as pq

    root, output = Path(root).resolve(), Path(output)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("Seed must be an integer")
    paths = _chunk_paths(root)
    all_ids = []
    for path in paths:
        all_ids.extend(pq.read_table(path, columns=["pid"]).column("pid").to_pylist())
    universe = _ids(all_ids, "raw dataset")
    cohort_path = root / INPUT_DIR / "cohort.json"
    development_path = root / INPUT_DIR / "development_protocol.json"
    paper_path = root / INPUT_DIR / "layer_selection_cohort_n200_seed42.json"
    metadata_path = root / "data/raw/download_manifest.json"
    cohort = json.loads(cohort_path.read_text())
    development = json.loads(development_path.read_text())
    paper_source = json.loads(paper_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("repo_id") != "LLM-Digital-Twin/Twin-2K-500" or metadata.get("revision") != DATASET_REVISION or cohort.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Dataset revision differs from the frozen source")
    paper = _ids(cohort["paper_development_pids"], "paper cohort")
    tuning = _ids(cohort["prior_lora_tuning_pids"], "LoRA tuning cohort")
    final = _ids(cohort["evaluation_pids"], "LoRA final cohort")
    if paper != _ids(paper_source["pids"], "paper source") or tuning != _ids(development["cohort"]["exclude_from_final_lora_evaluation"], "development source"):
        raise ValueError("Cohort IDs disagree with their original manifests")
    if universe != set(cohort["eligible_pids"]) | set(cohort["excluded_pids"]):
        raise ValueError("Raw participant universe differs from the frozen cohort")
    historical = set()
    result_paths = sorted((root / "results").glob("*/per_person.csv"))
    for path in result_paths:
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            key = next((key for key in ("pid", "participant_id", "") if key in (reader.fieldnames or [])), None)
            if key is None:
                raise ValueError(f"No participant-ID field in {path.relative_to(root)}")
            # Never inspect score/response fields; historical exposure is ID-only.
            historical.update(_ids((row[key] for row in reader), str(path.relative_to(root))))
    payload = _build_split(universe, paper, tuning, final, historical, seed)
    payload["excluded_benchmark_qids"] = sorted(benchmark_qids(root))
    source_paths = [*paths, cohort_path, development_path, paper_path, metadata_path, root / MAPPING_PATH, *result_paths]
    payload["source_sha256"] = {str(path.relative_to(root)): hash_file(path) for path in source_paths}
    payload["source_revision_evidence"] = "revision_metadata_plus_newly_recorded_local_file_hashes"
    output.mkdir(parents=True, exist_ok=True)
    target = output / "split.json"
    try:
        with target.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except FileExistsError:
        if json.loads(target.read_text()) != payload:
            raise ValueError("Existing split or input files changed; refusing to overwrite the frozen split") from None
    return payload


def load_rows(root: Path | str, pids: Iterable[str], include_targets: bool = False) -> list[dict]:
    """Project permitted columns and filter participants before decoding JSON.

    The caller must construct the frozen split first and request only its
    intended partition. Test target loading is reserved for final evaluation.
    """
    import pyarrow as pa
    import pyarrow.dataset as ds

    root = Path(root)
    requested = _ids(pids, "requested partition")
    if not requested:
        return []
    dataset = ds.dataset([str(p) for p in _chunk_paths(root)], format="parquet")
    pid_type = dataset.schema.field("pid").type
    if pa.types.is_integer(pid_type):
        try:
            filter_ids = [int(pid) for pid in requested]
        except ValueError:
            raise ValueError("Requested IDs do not match the integer participant schema") from None
    elif pa.types.is_string(pid_type) or pa.types.is_large_string(pid_type):
        filter_ids = sorted(requested)
    else:
        raise ValueError(f"Unsupported participant-ID type: {pid_type}")
    columns = ["pid", SUPPORT_COLUMN] + ([TARGET_COLUMN] if include_targets else [])
    table = dataset.to_table(columns=columns, filter=ds.field("pid").isin(filter_ids))
    rows = table.to_pylist()
    found = _ids((row["pid"] for row in rows), "loaded partition")
    if found != requested:
        raise ValueError("Requested participant IDs missing from raw data")
    for row in rows:
        row["pid"] = str(row["pid"])
    return sorted(rows, key=lambda row: row["pid"])


def _number(value) -> float | None:
    if isinstance(value, bool) or value is None or isinstance(value, (dict, list)):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def structured_support(row: Mapping, excluded_qids: Iterable[str]) -> dict[str, str | float]:
    """Encode answer-bearing support as typed, question-identity-safe features.

    Keys include the QID, question type, and SHA256 of answer-free question
    metadata plus its descriptive context. Reused QIDs with different meaning
    remain distinct. Benchmark QIDs, free text, forms and multiselect are omitted.
    Invalid/incomplete answers are missing features, never guessed values.
    """
    excluded = set(map(str, excluded_qids))
    if not excluded:
        raise ValueError("A nonempty global benchmark-QID exclusion set is required")
    output: dict[str, str | float] = {}
    for question, context in questions(row[SUPPORT_COLUMN]):
        qid = str(question.get("QuestionID") or "")
        kind = question.get("QuestionType")
        if qid in excluded or kind == "DB" or question.get("is_descriptive"):
            continue
        if not qid:
            raise ValueError("Support question lacks QuestionID")
        settings = question.get("Settings") or {}
        if (kind not in {"MC", "Matrix", "Slider", "TE"}
                or settings.get("Selector") in {"MAVR", "MAHR", "FORM"}
                or (kind == "TE" and settings.get("ContentType") != "ValidNumber")):
            continue
        try:
            # Existing strict checks validate option ranges, matrix shape, slider
            # bounds, and inconsistent text/position answers before extraction.
            answer_text(question)
        except ValueError:
            continue
        metadata = {"question": remove_answers(question), "context": context}
        signature = hashlib.sha256(_json_bytes(metadata)).hexdigest()
        key = f"{qid}|{kind}|{signature}"
        answers = question["Answers"]
        extracted = {}
        if kind == "MC":
            options = question.get("Options") or []
            position = answers.get("SelectedByPosition")
            if position is None:
                position = options.index(answers["SelectedText"]) + 1
            extracted[key] = str(int(float(position)))
        elif kind == "Matrix":
            extracted = {f"{key}|row={i}": str(int(float(value))) for i, value in enumerate(answers["SelectedByPosition"])}
        elif kind == "Slider":
            extracted = {f"{key}|statement={i}": _number(value) for i, value in enumerate(answers["Values"])}
        else:
            extracted[key] = _number(answers.get("Text"))
        for feature, value in extracted.items():
            if value is None:
                continue
            if feature in output and output[feature] != value:
                raise ValueError("Conflicting duplicated support feature; cannot silently choose an answer")
            output[feature] = value
    return output


class FeatureEncoder:
    """Train-fitted numeric scaling and categorical vocabulary with missingness.

    Feature discovery happens only in ``fit``. ``transform`` never adds a key,
    category, or statistic; unseen keys are ignored and unseen categories have
    an explicit unknown slot. Records contain support features, not targets.
    """

    def __init__(self, features: list[dict]):
        self.features = features
        self.n_features = sum(2 if f["kind"] == "numeric" else len(f["categories"]) + 2 for f in features)

    @classmethod
    def fit(cls, records: Iterable[Mapping[str, str | float]]) -> "FeatureEncoder":
        records = list(records)
        if not records:
            raise ValueError("Cannot fit an encoder without training records")
        keys = sorted({key for record in records for key in record})
        features = []
        for key in keys:
            values = [record[key] for record in records if key in record and record[key] is not None]
            if not values:
                continue
            if all(isinstance(value, str) for value in values):
                features.append({"key": key, "kind": "categorical", "categories": sorted(set(values))})
            elif all(not isinstance(value, (str, bool)) and _number(value) is not None for value in values):
                numbers = np.asarray(values, dtype=np.float64)
                std = float(numbers.std())
                features.append({"key": key, "kind": "numeric", "median": float(np.median(numbers)), "std": std if std > 1e-12 else 1.0})
            else:
                raise ValueError("Mixed or invalid feature types in training records")
        if not features:
            raise ValueError("No usable training support features")
        return cls(features)

    def transform(self, records: Iterable[Mapping[str, str | float]]) -> np.ndarray:
        records = list(records)
        result = np.zeros((len(records), self.n_features), dtype=np.float32)
        offset = 0
        for feature in self.features:
            key = feature["key"]
            if feature["kind"] == "numeric":
                for i, record in enumerate(records):
                    value = _number(record.get(key))
                    if value is None:
                        result[i, offset + 1] = 1.0
                    else:
                        result[i, offset] = np.clip((value - feature["median"]) / feature["std"], -5.0, 5.0)
                offset += 2
            else:
                lookup = {category: index for index, category in enumerate(feature["categories"])}
                unknown, missing = len(lookup), len(lookup) + 1
                for i, record in enumerate(records):
                    value = record.get(key)
                    index = missing if value is None else lookup.get(value, unknown)
                    result[i, offset + index] = 1.0
                offset += len(lookup) + 2
        return result

    def to_dict(self) -> dict:
        return {"schema_version": 1, "numeric_clip": 5.0, "features": self.features, "n_features": self.n_features}

    @classmethod
    def from_dict(cls, value: Mapping) -> "FeatureEncoder":
        if value.get("schema_version") != 1 or value.get("numeric_clip") != 5.0:
            raise ValueError("Unsupported feature encoder schema")
        features = value.get("features")
        if not isinstance(features, list) or not features:
            raise ValueError("Empty or malformed feature encoder")
        keys = []
        for feature in features:
            keys.append(feature["key"])
            if feature["kind"] == "numeric":
                if _number(feature.get("median")) is None or _number(feature.get("std")) is None or feature["std"] <= 0:
                    raise ValueError("Invalid numeric encoder statistics")
            elif feature["kind"] == "categorical":
                categories = feature.get("categories")
                if not isinstance(categories, list) or any(not isinstance(c, str) for c in categories) or len(set(categories)) != len(categories):
                    raise ValueError("Invalid categorical vocabulary")
            else:
                raise ValueError("Invalid encoder feature kind")
        if keys != sorted(set(keys)):
            raise ValueError("Encoder feature keys must be unique and sorted")
        encoder = cls(features)
        if value.get("n_features") != encoder.n_features:
            raise ValueError("Encoder dimension differs from metadata")
        return encoder
