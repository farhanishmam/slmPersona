"""Parser tests on handcrafted messy outputs."""

import pathlib
import sys
from types import SimpleNamespace

import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src.grade import parse_output

MC7 = SimpleNamespace(kind="mc", prompt_min=1, prompt_max=7, context_text=None)
MATRIX5 = SimpleNamespace(kind="matrix", prompt_min=1, prompt_max=5, context_text=None)
SLIDER = SimpleNamespace(kind="numeric", prompt_min=0, prompt_max=100, context_text=None)
ANCHOR = SimpleNamespace(kind="numeric", prompt_min=None, prompt_max=None,
                         context_text="Do you think there are more or fewer than 12...")

CASES = [
    # choice: clean and messy
    ("3", MC7, 3.0, "parsed"),
    ("  5\n", MC7, 5.0, "parsed"),
    ("Answer: 4", MC7, 4.0, "parsed"),
    ("2 - Somewhat oppose", MATRIX5, 2.0, "parsed"),
    ("I would say 3 because...", MC7, 3.0, "parsed"),
    ("9", MC7, None, "out_of_range"),        # option index beyond range
    ("Strongly agree", MATRIX5, None, "no_number"),
    ("", MC7, None, "no_number"),
    # numeric bounded
    ("70", SLIDER, 70.0, "parsed"),
    ("about 55%", SLIDER, 55.0, "parsed"),
    ("150", SLIDER, None, "out_of_range"),
    # anchoring two-line format and fallbacks
    ("Answer 1: 1\nAnswer 2: 54", ANCHOR, 54.0, "parsed"),
    ("Answer 1: 2\nAnswer 2: 1,000", ANCHOR, 1000.0, "parsed"),
    ("more. I think there are 54 countries", ANCHOR, 54.0, "parsed"),
    ("no idea", ANCHOR, None, "no_number"),
]


@pytest.mark.parametrize("raw,item,value,status", CASES)
def test_parse(raw, item, value, status):
    got_value, got_status = parse_output(raw, item)
    assert got_status == status
    assert got_value == value
