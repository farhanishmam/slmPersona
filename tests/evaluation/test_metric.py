"""Grader pinned to the paper's numbers (the Phase-1 gate, as a regression test)."""

import pathlib
import sys

import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import metric

CSV_DIR = ROOT / "data" / "raw" / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"

pytestmark = pytest.mark.skipif(not CSV_DIR.exists(), reason="raw data not fetched")


def test_gate_numbers():
    truth = metric.load_formatted_csv(CSV_DIR / "responses_wave1_3_formatted.csv")
    wave4 = metric.load_formatted_csv(CSV_DIR / "responses_wave4_formatted.csv")
    llm = metric.load_formatted_csv(CSV_DIR / "responses_llm_imputed_formatted.csv")
    th = metric.decile_thresholds(truth)
    truth, wave4, llm = (metric.apply_decile_transform(d, th) for d in (truth, wave4, llm))
    truth_m, wave4_m, llm_m = metric.mask_to_common(truth, wave4, llm)

    assert 100 * metric.headline_accuracy(wave4_m, truth_m) == pytest.approx(81.72, abs=0.1)
    assert 100 * metric.headline_accuracy(llm_m, truth_m) == pytest.approx(71.72, abs=0.1)

    rand = metric.random_baseline(truth_m, seed=42)
    _, rand_m = metric.mask_to_common(truth_m, rand)
    assert 100 * metric.headline_accuracy(rand_m, truth_m) == pytest.approx(59.17, abs=1.0)
