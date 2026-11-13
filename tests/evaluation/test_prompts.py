"""Golden-file tests: any template or renderer drift shows up as a git diff."""

import pathlib
import sys

import pandas as pd
import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import prompts

GOLDEN = {
    "Q161": "mc_Q161.txt",
    "False Cons. self _1": "matrix_false_cons_self_1.txt",
    "Q164": "anchor_Q164.txt",
}


@pytest.fixture(scope="module")
def items():
    return pd.read_parquet(ROOT / "data" / "processed" / "items.parquet")


@pytest.mark.parametrize("item_id", list(GOLDEN))
def test_render_matches_golden(items, item_id):
    item = items[items.item_id == item_id].iloc[0]
    system, user = prompts.render("[PERSONA]", item)
    expected = (ROOT / "tests" / "golden" / GOLDEN[item_id]).read_text()
    assert system + "\n<<<END SYSTEM>>>\n" + user == expected


def test_all_items_render(items):
    for item in items.itertuples():
        system, user = prompts.render("[PERSONA]", item)
        assert "[Masked]" in user and "### Format Instructions:" in user
        assert "None" not in user.split("## New Survey Question")[1].split("\n")[0]
