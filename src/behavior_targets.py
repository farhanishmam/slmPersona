"""Structured, participant-held-out targets and frozen-v6 output formatting.

This codec never loads the full scoring cohort or Wave-4 retest answers.
Fitting and transforming labels must receive explicitly selected train or
validation rows. Inference accepts only ``metadata_rows`` output, which has no
Answers fields. Anchor predictions remain raw estimates: pooled grader deciles
are deliberately unavailable here.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from src import prompts_v6, v6_core as core

TARGET_COLUMN = "wave4_Q_wave1_3_A"
SCHEMA_VERSION = 1
QUERY_NAMESPACE = "twin2k-behavior-query-v1"


def _records(rows):
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    result = list(rows)
    if any(not isinstance(row, dict) for row in result):
        raise ValueError("Rows must be dictionaries or a pandas DataFrame")
    return result


def _blocks(row):
    if TARGET_COLUMN not in row:
        raise ValueError(f"Label rows require {TARGET_COLUMN}")
    raw = row[TARGET_COLUMN]
    if isinstance(raw, str):
        raw = json.loads(raw)
    blocks = []

    def walk(node):
        if isinstance(node, list):
            for child in node:
                walk(child)
        elif isinstance(node, dict) and "Questions" in node:
            if not isinstance(node["Questions"], list):
                raise ValueError("Questions must be a list")
            blocks.append(node)
        elif isinstance(node, dict) and "data" in node:
            walk(node["data"])
        else:
            raise ValueError("Expected questionnaire blocks or a data wrapper")

    walk(raw)
    if not blocks:
        raise ValueError("Empty benchmark questionnaire")
    return blocks


def _has_answers(value):
    if isinstance(value, dict):
        return "Answers" in value or any(_has_answers(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_answers(v) for v in value)
    return False


def metadata_rows(rows):
    """Return only PID and answer-free, ordered benchmark question metadata.

    This reads no other source column, including Wave-4 answers or support data.
    The result is the required input to decoding and query feature extraction.
    """
    result = []
    for row in _records(rows):
        blocks = prompts_v6.remove_answers(_blocks(row))
        result.append({"pid": str(row["pid"]),
                       "question_metadata": core.flatten_scorable_questions(blocks)})
    return result


def _metadata_records(rows):
    result = _records(rows)
    for row in result:
        if set(row) != {"pid", "question_metadata"} or _has_answers(row):
            raise ValueError("Inference requires answer-free metadata_rows output only")
        if not isinstance(row["question_metadata"], list) or not row["question_metadata"]:
            raise ValueError("Missing ordered question metadata")
    return result


def _shape(question):
    """Structural response schema; pricing text deliberately varies by person."""
    keys = ("QuestionID", "QuestionType", "Options", "Rows", "Columns", "Statements", "Range")
    shape = {key: question.get(key) for key in keys}
    shape["Settings"] = {key: (question.get("Settings") or {}).get(key)
                         for key in ("Selector", "SubSelector", "ContentType")}
    return shape


def _key(qid, column):
    return f"{qid}:{column}"


def _finite(value, label):
    if isinstance(value, (bool, dict, list)):
        raise ValueError(f"Invalid numeric value for {label}")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"Invalid numeric value for {label}") from None
    if not math.isfinite(value):
        raise ValueError(f"Non-finite numeric value for {label}")
    return value


def _validate_value(value, spec):
    value = _finite(value, spec["key"])
    if spec["kind"] == "categorical":
        if not value.is_integer() or not 1 <= value <= spec["n_classes"]:
            raise ValueError(f"Invalid category for {spec['key']}")
    elif spec["kind"] == "bounded":
        if not spec["minimum"] <= value <= spec["maximum"]:
            raise ValueError(f"Value outside legal bounds for {spec['key']}")
    return value


def _number_text(value):
    # Avoid scientific notation, which some frozen numeric parser paths reject.
    return np.format_float_positional(float(value), unique=True, trim="-")


@lru_cache(maxsize=16384)
def _hashed_query(text, n_hash):
    vector = np.zeros(n_hash + 2, dtype=np.float32)
    tokens = Counter(re.findall(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*", text.lower()))
    for token, count in tokens.items():
        digest = hashlib.sha256(f"{QUERY_NAMESPACE}:{token}".encode()).digest()
        index = int.from_bytes(digest[:8], "big") % n_hash
        vector[index] += count * (1 if digest[8] & 1 else -1)
    norm = float(np.linalg.norm(vector[:n_hash]))
    if norm:
        vector[:n_hash] /= norm
    match = re.search(r"\$\s*([0-9][0-9,]*(?:\.[0-9]+)?)", text)
    if match:
        price = float(match.group(1).replace(",", ""))
        if not math.isfinite(price):
            raise ValueError("Non-finite dollar amount in question metadata")
        vector[n_hash] = math.log1p(price) / 10.0
        vector[n_hash + 1] = 1.0
    vector.setflags(write=False)
    return vector


class TargetCodec:
    """Fixed conditional target heads, metadata queries, and v6 serialization."""

    def __init__(self, target_specs, question_schemas, mapping):
        self.target_specs = list(target_specs)
        self.question_schemas = dict(question_schemas)
        self.mapping = list(mapping)
        self.key_to_index = {spec["key"]: i for i, spec in enumerate(self.target_specs)}
        if not self.target_specs or len(self.key_to_index) != len(self.target_specs):
            raise ValueError("Target heads must be nonempty and unique")
        self.tasks = sorted({spec["task"] for spec in self.target_specs})
        self.fields_by_qid = {}
        for entry in self.mapping:
            self.fields_by_qid.setdefault(entry["QuestionID"], []).append(entry["catalog_csv_column"])
        self._task_indices = {task: [i for i, s in enumerate(self.target_specs) if s["task"] == task]
                              for task in self.tasks}

    @classmethod
    def fit(cls, train_rows, mapping):
        """Fit head schemas from training participants; inspect no retest data."""
        rows = _records(train_rows)
        if not rows or len({str(r["pid"]) for r in rows}) != len(rows):
            raise ValueError("Need nonempty, unique training participants")
        mapping = list(mapping)
        core.configure(mapping)
        schemas, specs = {}, {}
        for row in metadata_rows(rows):
            seen = set()
            for item in row["question_metadata"]:
                q = item["question"]
                qid = str(q.get("QuestionID") or "")
                if not qid or qid in seen:
                    raise ValueError("Missing or duplicate benchmark QID within a participant")
                seen.add(qid)
                shape = _shape(q)
                if qid in schemas and schemas[qid] != shape:
                    raise ValueError(f"Inconsistent response schema for {qid}")
                schemas[qid] = shape
                fields = core.build_score_meta([item]).to_dict("records")
                if not fields:
                    raise ValueError(f"No canonical target mapping for {qid}")
                typ = q["QuestionType"]
                expected_fields = {"MC": 1, "TE": 1,
                                   "Matrix": len(q.get("Rows") or []),
                                   "Slider": max(1, len(q.get("Statements") or []))}.get(typ)
                if not expected_fields or len(fields) != expected_fields:
                    raise ValueError(f"Canonical mapping does not match response fields for {qid}")
                if typ in ("MC", "Matrix") and len(q.get("Options" if typ == "MC" else "Columns") or []) < 2:
                    raise ValueError(f"At least two legal response options are required for {qid}")
                for field_index, field in enumerate(fields):
                    if not field["include"]:
                        if not (field["task"] == "Anchoring" and q["QuestionType"] == "MC"):
                            raise ValueError("Unexpected excluded target field")
                        continue
                    if not field["task"]:
                        raise ValueError(f"Unknown task for {qid}")
                    key = _key(qid, field["column"])
                    spec = {"key": key, "qid": qid, "column": field["column"],
                            "task": field["task"], "question_type": q["QuestionType"],
                            "score_type": field["score_type"],
                            "field_index": field_index, "weight": None}
                    if q["QuestionType"] in ("MC", "Matrix"):
                        spec.update(kind="categorical", n_classes=int(field["maximum"]),
                                    minimum=1, maximum=int(field["maximum"]))
                    elif field["score_type"] == "numeric":
                        low, high = float(field["minimum"]), float(field["maximum"])
                        if not math.isfinite(low) or not math.isfinite(high) or low >= high:
                            raise ValueError(f"Invalid target bounds for {key}")
                        spec.update(kind="bounded", minimum=low, maximum=high)
                    elif field["score_type"] == "anchor_decile":
                        spec.update(kind="unbounded", minimum=None, maximum=None)
                    else:
                        raise ValueError(f"Unsupported score type for {key}")
                    if key in specs and specs[key] != spec:
                        raise ValueError(f"Inconsistent head schema for {key}")
                    specs[key] = spec
        codec = cls([specs[key] for key in sorted(specs)], schemas, mapping)
        codec.transform(rows)  # Fail closed on invalid training label formats/bounds.
        return codec

    def _check_item(self, item):
        q = item["question"]
        qid = q.get("QuestionID")
        if qid not in self.question_schemas or _shape(q) != self.question_schemas[qid]:
            raise ValueError(f"Unknown or changed response schema for {qid}")
        return qid

    def transform(self, rows):
        """Raw targets [people, heads]; absent randomized branches are NaN."""
        rows = _records(rows)
        result = np.full((len(rows), len(self.target_specs)), np.nan, dtype=np.float64)
        core.configure(self.mapping)
        for row_index, row in enumerate(rows):
            seen = set()
            for item in core.flatten_scorable_questions(_blocks(row)):
                qid = self._check_item(item)
                if qid in seen:
                    raise ValueError("Duplicate benchmark QID within a participant")
                seen.add(qid)
                truth = core.question_truth_to_columns(item["question"])
                for column, value in truth.items():
                    head = self.key_to_index.get(_key(qid, column))
                    if head is None or value is None:
                        continue
                    result[row_index, head] = _validate_value(value, self.target_specs[head])
        return result

    def weights_from_targets(self, targets):
        """Equal task weights and equal observed field weights within each task."""
        targets = np.asarray(targets)
        if targets.ndim != 2 or targets.shape[1] != len(self.target_specs):
            raise ValueError("Target array has the wrong shape")
        observed = np.isfinite(targets)
        weights = np.zeros(targets.shape, dtype=np.float32)
        for task, indices in self._task_indices.items():
            mask = observed[:, indices]
            counts = mask.sum(axis=1)
            if np.any(counts == 0):
                raise ValueError(f"Participant has no observed scored field for task {task}")
            weights[:, indices] = mask / (len(self.tasks) * counts[:, None])
        return weights

    def task_weights(self, rows):
        return self.weights_from_targets(self.transform(rows))

    def query_features(self, rows, n_hash=128):
        """Recipient question features [N,H,n_hash+2], independent of answers.

        Signed SHA-256 word bags are L2-normalized; final features are
        log1p(first dollar amount)/10 and its presence indicator. No vocabulary,
        embedding, or scaler is fitted on participant data. This preserves the
        varying products/prices in pricing SLOT QIDs QID9_1...QID9_40.
        """
        if isinstance(n_hash, bool) or not isinstance(n_hash, int) or n_hash < 1:
            raise ValueError("n_hash must be a positive integer")
        rows = _metadata_records(rows)
        out = np.zeros((len(rows), len(self.target_specs), n_hash + 2), dtype=np.float32)
        for person_index, row in enumerate(rows):
            seen = set()
            for item in row["question_metadata"]:
                qid = self._check_item(item)
                if qid in seen:
                    raise ValueError("Duplicate benchmark QID within a participant")
                seen.add(qid)
                q = item["question"]
                parts = [item.get("context_text", ""), q.get("QuestionText", ""),
                         *(q.get("Options") or []), *(q.get("Columns") or [])]
                for field_index, column in enumerate(self.fields_by_qid[qid]):
                    head = self.key_to_index.get(_key(qid, column))
                    if head is None:
                        continue
                    labels = q.get("Rows") if q["QuestionType"] == "Matrix" else q.get("Statements")
                    subitem = labels[field_index] if labels else ""
                    text = "\n".join(str(p) for p in [*parts, subitem])
                    out[person_index, head] = _hashed_query(text, n_hash)
        return out

    def decode(self, predictions, rows):
        """Raw numeric predictions + metadata-only rows -> frozen-v6 raw rows."""
        rows = _metadata_records(rows)
        predictions = np.asarray(predictions)
        if predictions.shape != (len(rows), len(self.target_specs)):
            raise ValueError("Prediction array has the wrong shape")
        outputs = []
        for person_index, row in enumerate(rows):
            seen = set()
            for order, item in enumerate(row["question_metadata"]):
                qid = self._check_item(item)
                if qid in seen:
                    raise ValueError("Duplicate benchmark QID within a participant")
                seen.add(qid)
                q = item["question"]
                values = []
                for column in self.fields_by_qid[qid]:
                    head = self.key_to_index.get(_key(qid, column))
                    if head is None:
                        if q["QuestionType"] != "MC" or core.twin2k_task_for_item(item) != "Anchoring":
                            raise ValueError("Missing scored prediction head")
                        values.append(1.0)  # Unscored anchor stimulus-check item.
                    else:
                        values.append(_validate_value(predictions[person_index, head], self.target_specs[head]))
                typ = q["QuestionType"]
                if typ == "MC":
                    raw = str(q["Options"][int(values[0]) - 1])
                elif typ == "Matrix":
                    raw = "\n".join(f"{i}. {q['Columns'][int(v) - 1]}" for i, v in enumerate(values, 1))
                elif typ == "Slider" and len(values) > 1:
                    # Explicit list markers avoid the frozen multi-number parser
                    # interpreting a leading decimal prefix as a list marker.
                    raw = "\n".join(f"{i}. {_number_text(v)}" for i, v in enumerate(values, 1))
                elif typ in ("Slider", "TE"):
                    raw = _number_text(values[0])
                else:
                    raise ValueError(f"Unsupported target question type {typ}")
                outputs.append({"pid": str(row["pid"]), "request_order": order, "qid": qid,
                                "item_id": f"v6_{order}", "raw_output": raw})
        return outputs

    def to_dict(self):
        return {"schema_version": SCHEMA_VERSION, "query_namespace": QUERY_NAMESPACE,
                "target_specs": self.target_specs, "question_schemas": self.question_schemas,
                "mapping": self.mapping}

    @classmethod
    def from_dict(cls, value):
        if value.get("schema_version") != SCHEMA_VERSION or value.get("query_namespace") != QUERY_NAMESPACE:
            raise ValueError("Unsupported behavior target codec schema")
        if _has_answers(value):
            raise ValueError("Codec metadata must not contain Answers")
        return cls(value["target_specs"], value["question_schemas"], value["mapping"])

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def fit_targets(train_rows, mapping):
    return TargetCodec.fit(train_rows, mapping)
