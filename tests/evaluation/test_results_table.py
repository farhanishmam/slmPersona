"""results_table estimators pinned to the teammate's published values."""

import pathlib
import sys

import numpy as np
import pytest

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))

from src import metric

CSV_DIR = ROOT / "data" / "raw" / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"


@pytest.fixture(scope="module")
def masked():
    truth = metric.load_formatted_csv(CSV_DIR / "responses_wave1_3_formatted.csv")
    wave4 = metric.load_formatted_csv(CSV_DIR / "responses_wave4_formatted.csv")
    th = metric.decile_thresholds(truth)
    truth, wave4 = (metric.apply_decile_transform(d, th) for d in (truth, wave4))
    return metric.mask_to_common(truth, wave4)


def test_human_accuracy_matches_teammate_row(masked):
    """Her table's human_accuracy column is 0.817317 for every row — the
    two-way (wave1_3 ∧ wave4) full-sample retest. Our estimator must hit it
    to 6 decimals, or ladder rows are not comparable to hers."""
    truth_m, wave4_m = masked
    human = metric.headline_accuracy(wave4_m, truth_m)
    assert round(human, 6) == 0.817317
    assert len(truth_m) == 2058


def test_uniform_random_mean_in_her_band(masked):
    """Seed-level means must land inside her reported 100-seed percentile band
    (0.58876, 0.594317). Ten seeds keep the test fast."""
    truth_m, _ = masked
    accs = []
    for seed in range(10):
        rand = metric.random_baseline(truth_m, seed=seed)
        rand_m, t_m = metric.mask_to_common(rand, truth_m)
        accs.append(metric.headline_accuracy(rand_m, t_m))
    assert 0.5887 < float(np.mean(accs)) < 0.5944
