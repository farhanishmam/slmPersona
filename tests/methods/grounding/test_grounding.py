"""Rich self-report grounding: prompts, routing, CoT parsing, cost, table math."""

import json
import pathlib
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import conditions, prompts
from src.cost import CostLedger, Gen
from src.grade import parse_output
from src.route import parse_expert

MC7 = SimpleNamespace(kind="mc", prompt_min=1, prompt_max=7, context_text=None)
SLIDER = SimpleNamespace(kind="numeric", prompt_min=0, prompt_max=100, context_text=None)
ANCHOR = SimpleNamespace(kind="numeric", prompt_min=None, prompt_max=None,
                         context_text="Do you think there are more or fewer than 12...")


@pytest.fixture(scope="module")
def items():
    return pd.read_parquet(ROOT / "data" / "processed" / "items.parquet").set_index(
        "item_id", drop=False
    )


# --- CoT parsing -----------------------------------------------------------

COT_CASES = [
    # numbers in the reasoning must never be graded; only the final Response line
    ("Step 1) Options 1 and 7 differ...\nStep 4) ...\nResponse: 5", MC7, 5.0, "parsed"),
    ("Step 1) A person choosing 1...\nResponse: 3 - Incorrect", MC7, 3.0, "parsed"),
    ("Step 2) Given their score of 95...\nResponse: 70", SLIDER, 70.0, "parsed"),
    # multiple Response markers: the LAST one wins
    ("Response: 2\nWait, reconsidering...\nResponse: 6", MC7, 6.0, "parsed"),
    # CoT that runs out of tokens before the answer line
    ("Step 1) The kind of person who would choose option", MC7, 1.0, "parsed"),
    # anchor CoT two-line contract
    ("Step 3) ...\nResponse 1: 1\nResponse 2: 54", ANCHOR, 54.0, "parsed"),
    ("Response 1: 2\nResponse 2: 1,000", ANCHOR, 1000.0, "parsed"),
    # out-of-range final answer stays out-of-range
    ("Step 4) ...\nResponse: 9", MC7, None, "out_of_range"),
]


@pytest.mark.parametrize("raw,item,value,status", COT_CASES)
def test_cot_parse(raw, item, value, status):
    got_value, got_status = parse_output(raw, item)
    assert got_status == status
    assert got_value == value or (value is None and got_value is None)


def test_legacy_outputs_unchanged():
    # the zero-shot contract must grade exactly as before the CoT parser existed
    assert parse_output("3", MC7) == (3.0, "parsed")
    assert parse_output("I would say 3 because...", MC7) == (3.0, "parsed")
    assert parse_output("Answer: 4", MC7) == (4.0, "parsed")


# --- expert routing --------------------------------------------------------

@pytest.mark.parametrize("raw,expert,fallback", [
    ("psychologist", "psychologist", False),
    ("Behavioral_Economist", "behavioral_economist", False),
    ("behavioral economist", "behavioral_economist", False),
    ("The political scientist would best answer this.", "political_scientist", False),
    ("Demographer.", "demographer", False),
    ("I am not sure.", "behavioral_economist", True),
    ("", "behavioral_economist", True),
])
def test_parse_expert(raw, expert, fallback):
    assert parse_expert(raw) == (expert, fallback)


# --- prompt construction ---------------------------------------------------

def test_zero_shot_path_is_byte_identical_to_legacy(items):
    """render_for_condition on the legacy variants must not change a byte of the
    pilot's prompts — it dispatches into the untouched render()."""
    for name in ("persona_text", "persona_summary"):
        cond = conditions.get(name)
        for iid in ("Q161", "Q164", "False Cons. self _1"):
            legacy = prompts.render("[PERSONA]", items.loc[iid])
            routed = prompts.render_for_condition(cond, "[PERSONA]", items.loc[iid])
            assert routed == legacy


def test_grounded_prompt_contains_all_blocks(items):
    cond = conditions.get("rich_self_report_grounding_summary")
    system, user = prompts.render_for_condition(
        cond, "[PERSONA]", items.loc["Q161"], "- Note one.\n- Note two.", "psychologist"
    )
    assert "[PERSONA]" in user
    assert "written by a psychologist" in user
    assert "- Note one." in user
    assert "Step 1)" in user and "Step 4)" in user  # categorical CoT
    assert user.rstrip().endswith("Answer: [Masked]")
    assert "Response: <option number>" in user


def test_grounded_numeric_and_anchor_templates(items):
    cond = conditions.get("rich_self_report_grounding_summary")
    numeric = [i for i in items.itertuples()
               if i.kind == "numeric" and (i.context_text != i.context_text or i.context_text is None)][0]
    _, user = prompts.render_for_condition(cond, "[P]", items.loc[numeric.item_id], "- n", "demographer")
    assert "Response: <number>" in user and "Step 4)" not in user
    _, user = prompts.render_for_condition(cond, "[P]", items.loc["Q164"], "- n", "demographer")
    assert "Response 1:" in user and "Response 2:" in user
    assert "more or fewer" in user.lower() or "Single Choice" in user  # anchor context present


def test_noreflect_ablation_omits_notes(items):
    cond = conditions.get("rich_self_report_grounding_summary_noreflect")
    _, user = prompts.render_for_condition(cond, "[PERSONA]", items.loc["Q161"], None, None)
    assert "Expert Notes" not in user
    assert "Step 1)" in user  # CoT retained


def test_nocot_ablation_keeps_notes_drops_steps(items):
    cond = conditions.get("rich_self_report_grounding_summary_nocot")
    _, user = prompts.render_for_condition(cond, "[PERSONA]", items.loc["Q161"], "- Note.", "demographer")
    assert "written by a demographer" in user
    assert "Step 1)" not in user
    assert "Reply with only the number" in user  # Toubia minimal contract


def test_empty_persona_has_no_persona_header(items):
    cond = conditions.get("empty_persona_zero_shot")
    system, user = prompts.render_for_condition(cond, None, items.loc["Q161"])
    assert "Persona Profile" not in user and "Persona Profile" not in system
    assert "Reply with only the number" in user


def test_reflect_prompt_shares_persona_prefix():
    a = prompts.render_reflect("[PERSONA]", "psychologist")
    b = prompts.render_reflect("[PERSONA]", "demographer")
    common = 0
    for x, y in zip(a[1], b[1]):
        if x != y:
            break
        common += 1
    assert common >= len(prompts.REFLECT_HEADER) + len("[PERSONA]")


# --- cost ledger -----------------------------------------------------------

def test_cost_ledger_rollup(tmp_path):
    led = CostLedger(tmp_path, {"gpu_hourly_usd": 1.0})
    led.add("reflect", [Gen("t", 100, 10)] * 4, 36.0)
    led.add("predict", [Gen("t", 200, 20)] * 2, 36.0)
    roll = led.rollup(n_personas=1, full_n=10)
    assert roll["total"]["calls"] == 6
    assert roll["total"]["prompt_tokens"] == 4 * 100 + 2 * 200
    assert roll["total"]["usd"] == pytest.approx(72 / 3600, abs=1e-4)
    assert roll["projected_full_sample"]["usd"] == pytest.approx(10 * 72 / 3600, abs=1e-3)


def test_cost_ledger_survives_torn_line(tmp_path):
    led = CostLedger(tmp_path, {})
    led.add("predict", [Gen("t", 10, 1)], 1.0)
    with open(led.path, "a") as f:
        f.write('{"stage": "predict", "calls":')  # torn write
    assert led.rollup()["total"]["calls"] == 1
