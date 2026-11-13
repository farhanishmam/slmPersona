"""Team-standard v6 scorer pinned to Jay's own outputs.

The data tests need data/raw/wave_split (scripts/fetch_data.py) and Jay's
regression fixture (scripts/fetch_v6_fixture.py); they skip without them.
"""

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import score_v6, v6_core as core

FIXTURE = ROOT / "data" / "fixtures" / "v6_empty_qwen3_8b"
JAY_EMPTY_8B = 0.6536130896803167  # EXPECTED_HISTORICAL_EMPTY_ACCURACY in his notebook
JAY_HUMAN_CI = (0.8142056578186829, 0.8203202416283973)  # results/final_analysis/full_text_persona_bootstrap_ci_v6.csv

needs_data = pytest.mark.skipif(
    not (score_v6.WAVE_DIR.exists() and (FIXTURE / "replies_by_question.csv.gz").exists()),
    reason="wave_split or v6 fixture not fetched",
)

# ---------------------------------------------------------------------------
# Adapter units (synthetic questions; no data needed)
# ---------------------------------------------------------------------------

MC = {"QuestionID": "QID9_1", "QuestionType": "MC",
      "Options": ["Yes, I would purchase the product", "No, I would not purchase the product"]}
MATRIX = {"QuestionID": "QID287", "QuestionType": "Matrix", "Rows": ["a", "b"],
          "Columns": ["Strongly oppose", "Somewhat oppose", "Neither", "Somewhat support", "Strongly support"]}
SLIDER = {"QuestionID": "QID290", "QuestionType": "Slider", "Statements": ["a", "b"], "Range": {"Min": 0, "Max": 100}}
TE = {"QuestionID": "QID164", "QuestionType": "TE", "Settings": {"ContentType": "ValidNumber"}}


@pytest.mark.parametrize("raw, cot, expected", [
    ("2", False, 2),
    ("Option 1", False, 1),
    ("No, I would not purchase the product", False, 2),
    ("I am not sure", False, 0),             # no unique option -> option 0 -> zero credit
    ("Reasoning: price is low.\n\nResponse: 1", True, 1),
    ("Response: 1", False, 0),               # zero-shot replies are parsed as-is (Jay's rule)
])
def test_mc(raw, cot, expected):
    value, parsed = score_v6.parse_column(raw, MC, 0, 1, cot, None)
    assert value == expected and parsed["valid"]


@pytest.mark.parametrize("raw, expected", [
    ("4", 4),
    ("4. Somewhat support", 4),
    ("Strongly support", 5),
    ("7", 7),            # kept: out of range scores 0 in score_field
    ("4\n\nBecause...", None),  # more lines than rows: cannot be converted
])
def test_matrix_row(raw, expected):
    value, _ = score_v6.parse_column(raw, MATRIX, 1, 2, False, None)
    assert value == expected


def test_slider_and_te():
    assert score_v6.parse_column("35", SLIDER, 1, 2, False, None)[0] == 35.0
    echo = "Reasoning: supportive.\n\nResponse: 65 The number must be between 0 and 100."
    assert score_v6.parse_column(echo, SLIDER, 1, 2, True, None)[0] == 65.0   # his "Response: <n>" rule
    assert score_v6.parse_column("65 The number must be between 0 and 100.", SLIDER, 1, 2, False, None)[0] is None
    assert score_v6.parse_column("about 30 or 40", SLIDER, 1, 2, False, None)[0] is None
    assert score_v6.parse_column("Answer: 12", TE, 0, 1, False, None)[0] == 12.0


def test_anchor_lines():
    raw = "Answer 1: 2\nAnswer 2: 45"
    assert score_v6.parse_column(raw, {**MC, "Options": ["more", "fewer"]}, 0, 1, False, 1)[0] == 2
    assert score_v6.parse_column(raw, TE, 0, 1, False, 2)[0] == 45.0
    cot = "Reasoning: ... Response 1 means more.\nResponse 1: 1\nResponse 2: 30 countries"
    assert score_v6.parse_column(cot, TE, 0, 1, True, 2)[0] == 30.0
    assert score_v6.parse_column("45", TE, 0, 1, False, 2)[0] is None  # no "Answer 2:" line


def test_score_field_rules():
    ordinal = {"score_type": "ordinal", "minimum": 1, "maximum": 5, "column": "x"}
    assert core.score_field(4, 5, ordinal, {}) == pytest.approx(0.75)
    assert core.score_field(0, 1, ordinal, {}) == 0.0   # unparseable MC (option 0)
    assert core.score_field(7, 5, ordinal, {}) == 0.0   # out of range
    numeric = {"score_type": "numeric", "minimum": 0, "maximum": 100, "column": "x"}
    assert core.score_field(101, 100, numeric, {}) == 0.0
    cuts = {"a": np.array([10, 20, 30, 40, 50, 60, 70, 80, 90])}
    anchor = {"score_type": "anchor_decile", "minimum": 1, "maximum": 10, "column": "a"}
    assert core.score_field(10, 95, anchor, cuts) == pytest.approx(1 - 9 / 9)  # tie -> lower decile


def test_bootstrap_shares_one_resample_per_replicate():
    x = np.arange(50, dtype=float)
    joint = score_v6.bootstrap_means({"a": x, "b": 2 * x}, n_boot=200)
    alone = score_v6.bootstrap_means({"a": x}, n_boot=200)
    assert np.array_equal(joint["a"], alone["a"])
    assert np.allclose(joint["b"], 2 * joint["a"])


# ---------------------------------------------------------------------------
# Jay's regression fixture (Qwen3-8B Empty, 2,058 participants)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def cohort():
    return score_v6.load_cohort()


@pytest.fixture(scope="module")
def fixture():
    replies = pd.read_csv(FIXTURE / "replies_by_question.csv.gz", dtype={"pid": str}, keep_default_na=False)
    reference = pd.read_csv(FIXTURE / "reference_participant_summary.csv", dtype={"pid": str})
    by_pid = {pid: g.sort_values("request_order")["raw"].tolist() for pid, g in replies.groupby("pid")}
    return by_pid, reference


def _assert_matches(observed: pd.DataFrame, reference: pd.DataFrame, exact_counts: bool):
    cmp = reference.merge(observed, on="pid", suffixes=("_ref", "_obs"), validate="one_to_one")
    assert len(cmp) == 2058
    for col in ("model_accuracy", "human_accuracy", "relative_accuracy"):
        assert np.abs(cmp[f"{col}_ref"] - cmp[f"{col}_obs"]).max() <= 1e-12, col
    counts = ["expected_fields", "n_tasks"]
    if exact_counts:
        counts += ["predicted_fields", "missing_fields", "extra_fields", "invalid_question_objects"]
    for col in counts:
        assert (cmp[f"{col}_ref"] == cmp[f"{col}_obs"]).all(), col


@needs_data
def test_core_reproduces_jay_fixture(cohort, fixture):
    """His question-level path through the vendored core: every participant."""
    by_pid, reference = fixture
    summary, _, _, invalid = score_v6.score_people(
        cohort,
        lambda p: score_v6.convert_person_questions(p, by_pid[p.pid], "empty_persona_zero_shot"),
        by_pid, "empty_persona_zero_shot", strict=True,
    )
    assert invalid.empty
    _assert_matches(summary, reference, exact_counts=True)
    assert abs(summary["model_accuracy"].mean() - JAY_EMPTY_8B) <= 1e-12


def _split_to_columns(person, raws):
    """Re-express Jay's question-level replies in OUR elicitation: one reply per
    column, anchors as two "Answer k:" lines. Scores must not change."""
    out, anchor_mc = {}, {}
    for order, item in enumerate(person.items):
        q, raw = item["question"], raws[order]
        qid, qtype = q["QuestionID"], q["QuestionType"]
        entries = core.mapping_by_qid[qid]
        cols = [e["formatted_column"] for e in entries]
        if qid in score_v6.ANCHOR_MC_SOURCE:
            anchor_mc[score_v6.ANCHOR_MC_SOURCE[qid]] = raw
        elif core.twin2k_task_for_item(item) == "Anchoring":
            out[cols[0]] = f"Answer 1: {anchor_mc.pop(cols[0])}\nAnswer 2: {raw}"
        elif qtype == "Matrix":
            try:
                parts = [json.dumps(x) if isinstance(x, str) else str(x) for x in json.loads(raw)]
            except (ValueError, TypeError):
                parts = [line for line in raw.splitlines() if core.strip_list_prefix(line)]
            assert len(parts) == len(cols)
            out.update(zip(cols, parts))
        elif qtype == "Slider" and len(cols) > 1:
            parsed = core.parse_slider(raw, q)
            values = [repr(v) for v in parsed["values"]]
            for i in parsed["missing_slider_items"]:
                values[i - 1] = ""  # Jay pads these with an out-of-range value (zero credit)
            out.update(zip(cols, values))
        else:
            out[cols[0]] = raw
    assert not anchor_mc
    return out


@needs_data
def test_adapter_reproduces_jay_fixture(cohort, fixture):
    """Our per-column adapter, fed the same answers, gives his exact scores."""
    by_pid, reference = fixture
    replies = {pid: _split_to_columns(cohort.people[pid], raws) for pid, raws in by_pid.items()}
    summary, _, _, _ = score_v6.score_people(
        cohort,
        lambda p: score_v6.convert_person_columns(p, replies[p.pid], "empty_persona_zero_shot", cot=False),
        replies, "empty_persona_zero_shot",
    )
    _assert_matches(summary, reference, exact_counts=False)


@needs_data
def test_human_benchmark_and_bootstrap_ci(fixture):
    """Seed-42 participant bootstrap in dataset order = his published human CI, bit for bit."""
    _, reference = fixture
    row, _ = score_v6.bootstrap_ci_row("Qwen3-8B", reference)
    assert abs(row["human_accuracy"] - score_v6.EXPECTED_HUMAN_ACCURACY) <= 5e-12
    assert (row["human_ci_low"], row["human_ci_high"]) == JAY_HUMAN_CI
