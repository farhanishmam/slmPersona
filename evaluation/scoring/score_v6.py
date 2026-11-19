"""Team-standard scoring: Jay's frozen v6 protocol applied to this pipeline's runs.

    python -m src.score_v6 --run-id <run_id> [--strict] [--allow-missing]

Scoring is `corrected_official_anchor_pooling_parser_v6`, the scorer used for
every result on the team repo (baselines on `main`, vector steering on
`vector-steering`). The truth conversion, parsers, 17-task mapping, field
scores, pooled anchor deciles and equal-weight aggregation all come from
`src/v6_core.py`, which is copied verbatim from Jay's notebook. Summary:

    field score   binary: exact match. ordinal/numeric: 1 - |pred - truth| / range,
                  0 if the prediction is outside the legal range.
                  anchoring: 1 - |decile(pred) - decile(truth)| / 9, with deciles
                  from pooled wave1_3 answers (Q164+Q166, Q168+Q170, N=2,058).
    unparseable   ZERO CREDIT (never dropped). An MC answer that names no unique
                  option becomes option 0, which scores 0.
    participant   mean of the 17 task means (each task = mean of its fields)
    cohort        mean over participants; human = wave4 retest vs wave1_3
    relative      cohort model mean / cohort human mean
    95% CI        participant bootstrap, 10,000 replicates, seed 42, percentile

Runs made with `--elicitation v6_per_question` (src/prompts_v6.py, the
default for direct-answer conditions) ask one call per question exactly like
Jay's, so their replies go through his own conversion path unchanged
(convert_person_questions). Older and grounded runs ask one call per scored
column; for those, a small adapter feeds each reply to his parsers:

    MC              our reply -> parse_mc (unchanged)
    Matrix          each row's reply -> parse_matrix on a one-row copy of the question
    Slider          each statement's reply -> parse_slider on a one-statement copy
    TE              our reply -> parse_te (unchanged)
    Anchoring       one call answers the anchor MC ("Answer 1:") and the estimate
                    ("Answer 2:"); each line goes to parse_mc / parse_te
    CoT conditions  the reply from the last "Response:" marker on goes to the
                    parser; the marker is removed for MC and Matrix (his option
                    parsers expect the bare answer) and kept for Slider and TE
                    (his number parser has an "Answer:/Response: <n>" rule)

Jay's notebooks stop with an error when a reply cannot be converted at all
(STRICT_COVERAGE). His runs never hit that case. Here such a field gets zero
credit, which is the rule his parser already applies to unrecognised MC answers,
matrix rows and missing slider items. Pass --strict to get his stop-on-error
behaviour.

Outputs, in results/{run_id}/scoring_v6/ (Jay's file names and columns):

    participant_summary.csv          one row per participant
    task_summary.csv                 one row per task
    all_participant_task_scores.csv  participant x task
    all_field_scores.csv.gz          participant x scored field
    invalid_generation_records.csv   replies that could not be converted
    bootstrap_ci_v6.csv              one row, same columns as his
                                     full_text_persona_bootstrap_ci_v6.csv
    experiment_metadata.json
    scoring_protocol_frozen.json
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import pathlib
import re
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

sys.path.insert(0, str(next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())))
from src import provenance
from src import v6_core as core

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
WAVE_DIR = ROOT / "data" / "raw" / "wave_split" / "chunks"
MAPPING_PATH = ROOT / "data" / "raw" / "LLM_simulation_results" / "wave4_formatted_to_catalog_mapping.json"

SCORING_VERSION = "corrected_official_anchor_pooling_parser_v6"
DATASET_REPO = "LLM-Digital-Twin/Twin-2K-500"
DATASET_REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
EXPECTED_PARTICIPANTS = 2058
EXPECTED_TASKS = 17
EXPECTED_HUMAN_ACCURACY = 0.8173166441179647  # Jay's frozen full-cohort benchmark
N_BOOT = 10_000
BOOTSTRAP_SEED = 42

ANCHOR_QID_GROUPS = [("QID164", "QID166"), ("QID168", "QID170")]
# Our anchoring call is keyed by the estimate's formatted column and also
# answers the anchor MC that precedes it (see src/data.py ANCHOR_CONTEXT).
ANCHOR_MC_SOURCE = {"QID163": "Q164", "QID165": "Q166", "QID167": "Q168", "QID169": "Q170"}

# Same marker as src/grade.py: a digit after "response" is an anchoring line.
RESPONSE_RE = re.compile(r"response\s*[:\-]", re.IGNORECASE)
ANCHOR_LINE_RE = re.compile(r"(?:answer|response)\s*([12])\s*[:\-][ \t]*(.*)", re.IGNORECASE)

PARTICIPANT_COLUMNS = [
    "pid", "condition", "expected_fields", "predicted_fields", "missing_fields",
    "extra_fields", "invalid_question_objects", "n_tasks",
    "model_accuracy", "human_accuracy", "relative_accuracy",
]
INVALID_COLUMNS = ["pid", "condition", "request_order", "qid", "question_type", "reason", "raw", "column"]
CI_COLUMNS = [
    "model", "accuracy", "accuracy_ci_low", "accuracy_ci_high",
    "human_accuracy", "human_ci_low", "human_ci_high",
    "human_relative", "relative_ci_low", "relative_ci_high",
]


class CoverageError(RuntimeError):
    """A participant has scored fields with no model reply (or, under --strict, an unconvertible reply)."""


# ---------------------------------------------------------------------------
# Cohort: per-participant questions and truth, exactly as Jay's load_person
# ---------------------------------------------------------------------------


def parse_json_field(x):
    """Jay's cell 7 helper: the wave_split answer columns are JSON strings."""
    if isinstance(x, str):
        return json.loads(x)
    return x


class Person:
    __slots__ = ("pid", "items", "truth", "retest", "meta", "specs", "anchor_cuts")

    def __init__(self, pid: str, eval_holdout, wave4_retest, anchor_cuts):
        self.pid = pid
        self.items = core.flatten_scorable_questions(eval_holdout)
        self.truth = core.blocks_to_truth(eval_holdout)
        self.retest = core.blocks_to_truth(wave4_retest)
        self.meta = core.build_score_meta(self.items)
        included = self.meta[self.meta["include"]]
        if int((included["score_type"] == "UNKNOWN").sum()):
            raise RuntimeError(f"PID {pid}: unknown v6 score types")
        self.specs = [spec for _, spec in included.iterrows()]
        self.anchor_cuts = anchor_cuts


def _canonical_column(qid: str) -> str:
    cols = sorted({e["catalog_csv_column"] for e in core.mapping_by_qid.get(qid, []) if e.get("catalog_csv_column")})
    if len(cols) != 1:
        raise RuntimeError(f"Expected exactly one canonical column for {qid}; found {cols}")
    return cols[0]


def anchor_decile_cuts(truths: list[dict]) -> dict:
    """Pooled 10th..90th percentile thresholds per anchor pair (Jay's cell 26)."""
    cuts = {}
    for group in ANCHOR_QID_GROUPS:
        cols = [_canonical_column(q) for q in group]
        pooled = np.asarray(
            [float(t[c]) for c in cols for t in truths if t.get(c) is not None and pd.notna(t.get(c))],
            dtype=float,
        )
        if pooled.size == 0:
            raise RuntimeError(f"No anchor values found for {group}")
        thresholds = np.percentile(pooled, np.arange(10, 100, 10))
        for c in cols:
            cuts[c] = thresholds.copy()
    return cuts


class Cohort:
    """All 2,058 participants of the pinned dataset, in dataset order (the
    bootstrap resamples positions in this order, so it must not change)."""

    def __init__(self, wave_df: pd.DataFrame, wave4_mapping: list[dict]):
        core.configure(wave4_mapping)
        wave_df = wave_df.assign(pid=wave_df["pid"].astype(str))
        if wave_df["pid"].duplicated().any():
            raise RuntimeError("wave_split has duplicate pids")
        self.order = wave_df["pid"].tolist()
        blocks = {
            pid: (parse_json_field(a), parse_json_field(b))
            for pid, a, b in zip(wave_df["pid"], wave_df["wave4_Q_wave1_3_A"], wave_df["wave4_Q_wave4_A"])
        }
        cuts = anchor_decile_cuts([core.blocks_to_truth(b[0]) for b in blocks.values()])
        core.configure(wave4_mapping, cuts)
        self.anchor_cuts = cuts
        self.people = {pid: Person(pid, *blocks[pid], cuts) for pid in self.order}
        self.position = {pid: i for i, pid in enumerate(self.order)}


@functools.lru_cache(maxsize=1)
def load_cohort(wave_dir: str = str(WAVE_DIR), mapping_path: str = str(MAPPING_PATH)) -> Cohort:
    files = sorted(pathlib.Path(wave_dir).glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No wave_split parquet chunks in {wave_dir}. Run: python scripts/fetch_data.py"
        )
    cols = ["pid", "wave4_Q_wave1_3_A", "wave4_Q_wave4_A"]
    wave_df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    mapping = json.loads(pathlib.Path(mapping_path).read_text(encoding="utf-8"))
    return Cohort(wave_df, mapping)


# ---------------------------------------------------------------------------
# Adapter: our per-column replies -> Jay's parsers
# ---------------------------------------------------------------------------


def final_response(text: str, keep_marker: bool = False) -> str:
    """CoT replies end with "Response: <answer>": drop everything before the
    LAST marker. With keep_marker the marker stays, so Jay's numeric parser
    reads the line with its own "Answer:/Response: <number>" rule (the line
    often repeats the prompt's range hint after the number)."""
    last = None
    for last in RESPONSE_RE.finditer(text):
        pass
    if last is None:
        return text
    return text[last.start():] if keep_marker else text[last.end():].strip()


def anchor_answer(text: str, k: int) -> str | None:
    """Text of the last "Answer k:" / "Response k:" line of an anchoring reply."""
    found = None
    for m in ANCHOR_LINE_RE.finditer(text):
        if m.group(1) == str(k):
            found = m.group(2).strip()
    return found


def _invalid(reason: str) -> dict:
    return {"valid": False, "reason": reason}


def parse_column(raw: str, question: dict, k: int, n_columns: int, cot: bool, anchor_line: int | None):
    """Parse one of our replies for the k-th mapped column of `question`.

    -> (value, parsed) where parsed is the v6 parser's dict; value is None
    when the reply cannot be converted.
    """
    qtype = question.get("QuestionType")
    if anchor_line is not None:
        text = anchor_answer(raw, anchor_line)
        if text is None:
            return None, _invalid(f"no_answer_{anchor_line}_line")
    elif cot:
        text = final_response(raw, keep_marker=qtype in ("Slider", "TE"))
    else:
        text = raw

    if qtype == "MC":
        parsed = core.parse_mc(text, question)
        return (parsed["position"] if parsed.get("valid") else None), parsed
    if qtype == "Matrix":
        rows = question.get("Rows", [])
        if len(rows) != n_columns:
            raise RuntimeError(f"{question.get('QuestionID')}: {len(rows)} rows vs {n_columns} mapped columns")
        parsed = core.parse_matrix(text, {**question, "Rows": [rows[k]]})
        return (parsed["positions"][0] if parsed.get("valid") else None), parsed
    if qtype == "Slider":
        sub = question
        if n_columns > 1:
            statements = question.get("Statements", [])
            if len(statements) != n_columns:
                raise RuntimeError(
                    f"{question.get('QuestionID')}: {len(statements)} statements vs {n_columns} mapped columns"
                )
            sub = {**question, "Statements": [statements[k]]}
        parsed = core.parse_slider(text, sub)
        return (parsed["values"][0] if parsed.get("valid") else None), parsed
    if qtype == "TE":
        parsed = core.parse_te(text, question)
        return (parsed["value"] if parsed.get("valid") else None), parsed
    return None, _invalid(f"unsupported_type_{qtype}")


def convert_person_columns(person: Person, replies: dict[str, str], condition: str, cot: bool):
    """-> (predictions, invalid_columns, invalid_records) for one participant.

    `replies` maps our item_id (the formatted column name) to the raw reply.
    Columns with no reply are left out of both outputs (they count as missing).
    """
    predictions, invalid_cols, records = {}, set(), []
    for order, item in enumerate(person.items):
        q = item["question"]
        qid = q.get("QuestionID")
        entries = core.mapping_by_qid.get(qid, [])
        anchoring = core.twin2k_task_for_item(item) == "Anchoring"
        for k, entry in enumerate(entries):
            source = ANCHOR_MC_SOURCE.get(qid, entry["formatted_column"])
            raw = replies.get(source)
            if raw is None:
                continue
            line = None
            if anchoring:
                line = 1 if q.get("QuestionType") == "MC" else 2
            value, parsed = parse_column(raw, q, k, len(entries), cot, line)
            col = entry["catalog_csv_column"]
            if value is None:
                invalid_cols.add(col)
                records.append({
                    "pid": person.pid, "condition": condition, "request_order": order, "qid": qid,
                    "question_type": q.get("QuestionType"), "reason": parsed, "raw": raw, "column": col,
                })
            else:
                predictions[col] = value
    return predictions, invalid_cols, records


def convert_person_questions(person: Person, replies, condition: str, qids: dict | None = None):
    """Jay's own path: one reply per scorable question, keyed by his
    request_order (a list is read as request_order 0..n-1). Mirrors his score
    adapter exactly; questions with no reply count as missing. `qids`
    (request_order -> QuestionID from the run) is checked against the dataset."""
    if not isinstance(replies, dict):
        replies = dict(enumerate(replies))
    predictions, invalid_cols, records = {}, set(), []
    for order, item in enumerate(person.items):
        q = item["question"]
        if order not in replies:
            continue
        if qids is not None and qids.get(order) != q.get("QuestionID"):
            raise RuntimeError(
                f"PID {person.pid} request_order {order}: run has {qids.get(order)!r}, "
                f"dataset has {q.get('QuestionID')!r}"
            )
        converted = core.prediction_to_columns(replies[order], q)
        if converted["valid"]:
            predictions.update(converted["columns"])
        else:
            for e in core.mapping_by_qid.get(q.get("QuestionID"), []):
                invalid_cols.add(e["catalog_csv_column"])
            records.append({
                "pid": person.pid, "condition": condition, "request_order": order,
                "qid": q.get("QuestionID"), "question_type": q.get("QuestionType"),
                "reason": converted.get("parsed", converted), "raw": replies[order], "column": None,
            })
    return predictions, invalid_cols, records


# ---------------------------------------------------------------------------
# Participant scoring (Jay's score_participant_condition)
# ---------------------------------------------------------------------------


def score_person(person: Person, predictions: dict, invalid_cols: set, invalid_records: list,
                 condition: str, strict: bool = False, allow_missing: bool = False):
    expected = set(person.truth)
    predicted = set(predictions)
    missing = sorted(expected - predicted)
    extra = sorted(predicted - expected)
    if strict and (missing or extra or invalid_records):
        raise CoverageError(
            f"PID {person.pid}, {condition}: frozen-v6 coverage/parsing failure | "
            f"predicted={len(predicted)}/{len(expected)} | missing={len(missing)} | "
            f"extra={len(extra)} | invalid_questions={len(invalid_records)}"
        )
    unanswered = [c for c in missing if c not in invalid_cols]
    if unanswered and not allow_missing:
        raise CoverageError(
            f"PID {person.pid}, {condition}: {len(unanswered)} fields have no model reply "
            f"(e.g. {unanswered[:3]}); pass --allow-missing to score a partial run"
        )

    field_rows = []
    for spec in person.specs:
        col = spec["column"]
        pred = predictions.get(col)
        truth = person.truth.get(col)
        retest = person.retest.get(col)
        if col in invalid_cols and truth is not None:
            model_acc = 0.0  # unconvertible reply: zero credit, never dropped
        else:
            model_acc = core.score_field(pred, truth, spec, person.anchor_cuts)
        field_rows.append({
            "pid": person.pid,
            "condition": condition,
            "qid": spec["qid"],
            "column": col,
            "task": spec["task"],
            "score_type": spec["score_type"],
            "model_prediction": pred,
            "wave13_truth": truth,
            "wave4_response": retest,
            "model_accuracy": model_acc,
            "human_accuracy": core.score_field(retest, truth, spec, person.anchor_cuts),
        })

    field_df = pd.DataFrame(field_rows)
    task_df = (
        field_df.groupby("task", as_index=False)
        .agg(
            n_fields=("column", "count"),
            model_accuracy=("model_accuracy", "mean"),
            human_accuracy=("human_accuracy", "mean"),
        )
    )
    task_df.insert(0, "pid", person.pid)
    task_df.insert(1, "condition", condition)
    n_tasks = len(task_df)
    if n_tasks != EXPECTED_TASKS and not allow_missing:
        raise CoverageError(f"PID {person.pid}, {condition}: expected 17 task scores; found {n_tasks}")

    model_overall = float(task_df["model_accuracy"].mean())
    human_overall = float(task_df["human_accuracy"].mean())
    summary = {
        "pid": person.pid,
        "condition": condition,
        "expected_fields": len(expected),
        "predicted_fields": len(predicted),
        "missing_fields": len(missing),
        "extra_fields": len(extra),
        "invalid_question_objects": len(invalid_records),
        "n_tasks": n_tasks,
        "model_accuracy": model_overall,
        "human_accuracy": human_overall,
        "relative_accuracy": model_overall / human_overall if human_overall > 0 else np.nan,
    }
    return summary, field_df, task_df


def score_people(cohort: Cohort, convert, pids, condition: str, strict=False, allow_missing=False):
    """Score `pids` (dataset order) with `convert(person) -> (pred, invalid_cols, records)`."""
    summaries, fields, tasks, invalid = [], [], [], []
    for pid in sorted(pids, key=cohort.position.__getitem__):
        person = cohort.people[pid]
        predictions, invalid_cols, records = convert(person)
        summary, field_df, task_df = score_person(
            person, predictions, invalid_cols, records, condition, strict, allow_missing
        )
        summaries.append(summary)
        fields.append(field_df)
        tasks.append(task_df)
        invalid.extend(records)
    return (
        pd.DataFrame(summaries, columns=PARTICIPANT_COLUMNS),
        pd.concat(fields, ignore_index=True),
        pd.concat(tasks, ignore_index=True),
        pd.DataFrame(invalid, columns=INVALID_COLUMNS),
    )


def task_summary(task_scores: pd.DataFrame) -> pd.DataFrame:
    """Jay's per-run task table (parser-v6 notebook, cell 58)."""
    out = task_scores.groupby("task", as_index=False).agg(
        participants=("pid", "nunique"),
        model_accuracy=("model_accuracy", "mean"),
        human_accuracy=("human_accuracy", "mean"),
    )
    out["model_percent"] = 100 * out["model_accuracy"]
    out["human_percent"] = 100 * out["human_accuracy"]
    out["relative_percent"] = 100 * out["model_accuracy"] / out["human_accuracy"]
    return out


# ---------------------------------------------------------------------------
# Bootstrap (Jay's participant bootstrap: seed 42, 10,000 replicates)
# ---------------------------------------------------------------------------


def bootstrap_means(arrays: dict[str, np.ndarray], n_boot: int = N_BOOT, seed: int = BOOTSTRAP_SEED) -> dict:
    """Replicate means of every array under ONE shared resample per replicate.

    Draws `rng.integers(0, n, size=n)` once per replicate, as every one of
    Jay's notebooks does, so CIs computed here, in one call or in separate
    calls, equal his bit for bit when the participant order is the same.
    Arrays may be 1-D (participants) or 2-D (participants x tasks).
    """
    first = next(iter(arrays.values()))
    n = len(first)
    rng = np.random.default_rng(seed)
    out = {k: np.empty((n_boot,) + np.shape(v)[1:]) for k, v in arrays.items()}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        for k, v in arrays.items():
            out[k][b] = v[idx].mean(axis=0) if v.ndim == 1 else np.nanmean(v[idx], axis=0)
    return out


def ci95(draws: np.ndarray) -> tuple[float, float]:
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    return low, high


def bootstrap_ci_row(model_label: str, participant_summary: pd.DataFrame) -> tuple[dict, dict]:
    """One row of Jay's `full_text_persona_bootstrap_ci_v6.csv`, plus the
    `bootstrap_ci` block of his experiment_metadata.json."""
    model = participant_summary["model_accuracy"].to_numpy(dtype=float)
    human = participant_summary["human_accuracy"].to_numpy(dtype=float)
    boot = bootstrap_means({"model": model, "human": human})
    relative = boot["model"] / boot["human"]
    (m_lo, m_hi), (h_lo, h_hi), (r_lo, r_hi) = ci95(boot["model"]), ci95(boot["human"]), ci95(relative)
    row = {
        "model": model_label,
        "accuracy": float(model.mean()), "accuracy_ci_low": float(m_lo), "accuracy_ci_high": float(m_hi),
        "human_accuracy": float(human.mean()), "human_ci_low": float(h_lo), "human_ci_high": float(h_hi),
        "human_relative": float(model.mean() / human.mean()),
        "relative_ci_low": float(r_lo), "relative_ci_high": float(r_hi),
    }
    block = {
        "n_boot": N_BOOT,
        "seed": BOOTSTRAP_SEED,
        "model_accuracy_ci95": [float(m_lo), float(m_hi)],
        "human_accuracy_ci95": [float(h_lo), float(h_hi)],
        "relative_accuracy_ci95": [float(r_lo), float(r_hi)],
    }
    return row, block


# ---------------------------------------------------------------------------
# Run-level grading
# ---------------------------------------------------------------------------


def vendored_core_sha256() -> str:
    """Hash of the vendored block of src/v6_core.py only, so editing its
    docstring cannot look like a scoring change."""
    text = pathlib.Path(core.__file__).read_text(encoding="utf-8")
    start = text.index("# BEGIN VENDORED CELLS")
    end = text.index("# END VENDORED CELLS")
    return hashlib.sha256(text[start:end].encode("utf-8")).hexdigest()


def load_replies(raw_path: pathlib.Path) -> tuple[dict[str, dict[str, str]], int]:
    """-> ({pid: {item_id: raw_output}}, n_duplicates). The last reply wins
    for a repeated (pid, item_id); torn lines are skipped like src/grade.py."""
    replies: dict[str, dict[str, str]] = {}
    n_dup = 0
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            per = replies.setdefault(str(r["pid"]), {})
            n_dup += r["item_id"] in per
            per[r["item_id"]] = r.get("raw_output") or ""
    return replies, n_dup


def load_replies_v6(raw_path: pathlib.Path) -> tuple[dict, dict, int]:
    """v6_per_question runs -> ({pid: {request_order: raw}}, {pid: {request_order: qid}}, n_dup)."""
    replies: dict[str, dict[int, str]] = {}
    qids: dict[str, dict[int, str]] = {}
    n_dup = 0
    with open(raw_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid, order = str(r["pid"]), int(r["request_order"])
            per = replies.setdefault(pid, {})
            n_dup += order in per
            per[order] = r.get("raw_output") or ""
            qids.setdefault(pid, {})[order] = r.get("qid")
    return replies, qids, n_dup


def run_environment(run_dir: pathlib.Path, run_cfg: dict) -> dict:
    """What scripts/v6_tables.py compares across paired runs. `fingerprint`
    is None for runs made before src/provenance.py existed."""
    backend = run_cfg.get("backend")
    engine = run_cfg.get("engine") or {}
    section = engine.get("vllm" if backend == "vllm" else "transformers") or {}
    first = provenance.load_first(run_dir)
    return {
        "backend": backend,
        "elicitation": run_cfg.get("elicitation"),
        "dtype": section.get("dtype"),
        "model_revision": run_cfg.get("model_revision"),
        "git_commit": (first or {}).get("git", {}).get("commit"),
        "fingerprint": provenance.fingerprint(first) if first else None,
    }


def model_label_for(run_cfg: dict) -> str:
    return str(run_cfg.get("model", "?")).split("/")[-1]


def score_run(run_id: str, runs_dir: pathlib.Path = ROOT / "runs", results_dir: pathlib.Path = ROOT / "results",
              strict: bool = False, allow_missing: bool = False, cohort: Cohort | None = None) -> dict:
    run_dir = pathlib.Path(runs_dir) / run_id
    run_cfg = json.loads((run_dir / "run_config.json").read_text())
    condition = run_cfg.get("condition") or run_cfg.get("variant") or "?"
    cot = bool(run_cfg.get("cot", False))
    per_question = str(run_cfg.get("elicitation", "")).startswith("v6")
    model_label = model_label_for(run_cfg)

    out = pathlib.Path(results_dir) / run_id / "scoring_v6"
    protocol = {
        "protocol": "twin2k_v6_per_column_adapter",
        "scoring_version": SCORING_VERSION,
        "vendored_core_sha256": vendored_core_sha256(),
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "participant_aggregation": "equal-weight mean of 17 task means",
        "cohort_aggregation": "equal-weight mean across participants",
        "cot_final_response": cot,
        **({"elicitation": "v6_per_question"} if per_question else {}),
        "bootstrap": {"method": "participant bootstrap percentile CI", "n_boot": N_BOOT, "seed": BOOTSTRAP_SEED},
    }
    protocol_path = out / "scoring_protocol_frozen.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise RuntimeError(
            f"{protocol_path} holds a different scoring protocol. Preserve it and score into a new results dir."
        )

    cohort = cohort or load_cohort()
    if per_question:
        replies, qids, n_dup = load_replies_v6(run_dir / "raw.jsonl")
        convert = lambda person: convert_person_questions(person, replies[person.pid], condition, qids[person.pid])
    else:
        replies, n_dup = load_replies(run_dir / "raw.jsonl")
        convert = lambda person: convert_person_columns(person, replies[person.pid], condition, cot)
    unknown = sorted(set(replies) - set(cohort.people))
    if unknown:
        raise RuntimeError(f"{len(unknown)} pids in raw.jsonl are not in the dataset, e.g. {unknown[:3]}")

    summary_df, fields_df, tasks_df, invalid_df = score_people(
        cohort, convert, replies.keys(), condition, strict=strict, allow_missing=allow_missing,
    )
    tasks_tbl = task_summary(tasks_df)
    ci_row, ci_block = bootstrap_ci_row(model_label, summary_df)

    out.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    summary_df.to_csv(out / "participant_summary.csv", index=False)
    tasks_tbl.to_csv(out / "task_summary.csv", index=False)
    tasks_df.to_csv(out / "all_participant_task_scores.csv", index=False)
    fields_df.to_csv(out / "all_field_scores.csv.gz", index=False, compression="gzip")
    invalid_df.to_csv(out / "invalid_generation_records.csv", index=False)
    pd.DataFrame([ci_row], columns=CI_COLUMNS).to_csv(out / "bootstrap_ci_v6.csv", index=False)

    n_people = len(summary_df)
    scored = fields_df["model_accuracy"].notna()
    bad = pd.MultiIndex.from_frame(invalid_df[["pid", "column"]].dropna())
    zero_credit = int(pd.MultiIndex.from_frame(fields_df[["pid", "column"]]).isin(bad).sum())
    if per_question:
        outside = sum(o >= len(cohort.people[pid].items) for pid in replies for o in replies[pid])
    else:
        asked = {(pid, c) for pid in replies for c in replies[pid]}
        used = {(p.pid, ANCHOR_MC_SOURCE.get(e["QuestionID"], e["formatted_column"]))
                for p in (cohort.people[pid] for pid in replies)
                for item in p.items for e in core.mapping_by_qid.get(item["question"].get("QuestionID"), [])}
        outside = len(asked - used)
    mean_model = float(summary_df["model_accuracy"].mean())
    mean_human = float(summary_df["human_accuracy"].mean())
    metadata = {
        "experiment_name": f"{model_label} Twin2K {condition}",
        "run_id": run_id,
        "condition": condition,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_label": model_label,
        "model": run_cfg.get("model"),
        "dataset_repo": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "full_cohort_n": EXPECTED_PARTICIPANTS,
        "n_participants": n_people,
        "complete_cohort": n_people == EXPECTED_PARTICIPANTS,
        "target_truth": "wave4_Q_wave1_3_A",
        "human_retest": "wave4_Q_wave4_A",
        "temperature": run_cfg.get("temperature"),
        "scoring": "Twin2K released-evaluator-aligned field scoring and equal-weight 17-task participant mean",
        "scoring_version": SCORING_VERSION,
        "anchoring_rule": (
            "Pool held-out Wave1-3 values for QID164/QID166 and QID168/QID170 separately across all "
            "2,058 participants; use pooled 10th-90th percentile thresholds; threshold ties map to the "
            "lower decile."
        ),
        "mean_model_accuracy": mean_model,
        "mean_human_accuracy": mean_human,
        "human_relative_accuracy": mean_model / mean_human,
        "bootstrap_ci": ci_block,
        "coverage": {
            "scored_fields": int(scored.sum()),
            "zero_credit_unconvertible_fields": zero_credit,
            "invalid_question_objects": int(summary_df["invalid_question_objects"].sum()),
            "participants_with_missing_fields": int((summary_df["missing_fields"] > 0).sum()),
            "duplicate_replies_in_raw_jsonl": int(n_dup),
            "replies_outside_participant_questions": int(outside),
        },
        "adaptation": {
            "elicitation": run_cfg.get("elicitation", "per_column"),
            "parser_input": ("one reply per question, Jay's conversion path unchanged" if per_question
                             else "one reply per scored column (Jay: one reply per question)"),
            "cot_final_response": cot,
            "unparseable_rule": "error (--strict)" if strict else "zero credit",
        },
        "vendored_core_sha256": protocol["vendored_core_sha256"],
        "environment": run_environment(run_dir, run_cfg),
    }
    if n_people == EXPECTED_PARTICIPANTS and abs(mean_human - EXPECTED_HUMAN_ACCURACY) > 5e-12:
        raise RuntimeError(f"Human benchmark mismatch: {mean_human} != {EXPECTED_HUMAN_ACCURACY}")
    (out / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n")
    return metadata


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-id", required=True, nargs="+")
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--strict", action="store_true", help="stop on any unconvertible reply (Jay's STRICT_COVERAGE)")
    ap.add_argument("--allow-missing", action="store_true", help="score a partial run (fields with no reply are dropped)")
    args = ap.parse_args()
    for run_id in args.run_id:
        meta = score_run(run_id, pathlib.Path(args.runs_dir), pathlib.Path(args.results_dir),
                         strict=args.strict, allow_missing=args.allow_missing)
        ci = meta["bootstrap_ci"]["model_accuracy_ci95"]
        print(
            f"{run_id}: v6 accuracy {100 * meta['mean_model_accuracy']:.4f}% "
            f"[{100 * ci[0]:.4f}, {100 * ci[1]:.4f}] | human {100 * meta['mean_human_accuracy']:.4f}% | "
            f"relative {100 * meta['human_relative_accuracy']:.4f}% | N={meta['n_participants']} | "
            f"zero-credit fields {meta['coverage']['zero_credit_unconvertible_fields']}"
        )


if __name__ == "__main__":
    main()
