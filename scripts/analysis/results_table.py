"""Maintain results/results_table.csv in the teammate's ladder-table schema.

Columns (order and names match her table exactly):

    model, parameters, condition, N, model_accuracy, human_accuracy,
    human_relative, model_ci_low, model_ci_high, relative_ci_low,
    relative_ci_high, random_seed_p2_5, random_seed_p97_5, random_runs

followed by additive extras: parse_rate, prompt_tokens, completion_tokens,
gpu_hours, usd, run_id.

Estimators (validated against her Uniform Random row, which this script
reproduces to 4 decimals — the residual is her unrecorded seed set):

    model_accuracy   mean over respondents of per-person accuracy (acc_dropped)
    human_accuracy   wave-4 test-retest on the SAME respondents and mask
    human_relative   model_accuracy / human_accuracy  (ratio of means)
    model_ci_*       mean ± 1.96·SE over respondents
    relative_ci_*    mean ± 1.96·SE over per-respondent ratios acc_i/retest_i
                     (the only construction consistent with her table: her
                     relative CI midpoints sit slightly off human_relative,
                     exactly as mean-of-ratios vs ratio-of-means predicts)
    uniform random   mean over `--random-runs` seed-level headline accuracies
                     on the full-sample two-way (wave1_3 ∧ wave4) mask;
                     p2.5/p97.5 are percentiles across those seed means

Usage:
    python scripts/analysis/results_table.py --add <run_id> [--parameters 3B] [--model-name Llama-3.2-3B]
    python scripts/analysis/results_table.py --random [--random-runs 100]
    python scripts/analysis/results_table.py --show
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import metric

CSV_DIR = ROOT / "data" / "raw" / "LLM_simulation_results" / "GPT4.1-mini-simulation-llm-vs-human"
TABLE = ROOT / "results" / "results_table.csv"

COLUMNS = [
    "model", "parameters", "condition", "N",
    "model_accuracy", "human_accuracy", "human_relative",
    "model_ci_low", "model_ci_high", "relative_ci_low", "relative_ci_high",
    "random_seed_p2_5", "random_seed_p97_5", "random_runs",
    # additive extras (not in her schema)
    "parse_rate", "prompt_tokens", "completion_tokens", "gpu_hours", "usd", "run_id",
]


def _load_table() -> pd.DataFrame:
    if TABLE.exists():
        df = pd.read_csv(TABLE)
        for c in COLUMNS:  # forward-compatible with rows written by older versions
            if c not in df.columns:
                df[c] = np.nan
        return df[COLUMNS]
    return pd.DataFrame(columns=COLUMNS)


def _write(df: pd.DataFrame) -> None:
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLE, index=False)
    print(f"wrote {TABLE.relative_to(ROOT)} ({len(df)} rows)")


def _ci(series: pd.Series) -> tuple[float, float]:
    s = series.dropna()
    half = 1.96 * s.std(ddof=1) / np.sqrt(len(s))
    return float(s.mean() - half), float(s.mean() + half)


def _infer_parameters(model: str) -> str | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?:\b|-|_|$)", model)
    return f"{m.group(1)}B" if m else None


def add_run(run_id: str, model_name: str | None, parameters: str | None) -> None:
    res = ROOT / "results" / run_id
    summary = json.loads((res / "summary.json").read_text())
    per_person = pd.read_csv(res / "per_person.csv", index_col=0)
    run_cfg = json.loads((ROOT / "runs" / run_id / "run_config.json").read_text())

    acc = per_person["acc_dropped"]
    retest = per_person["retest_same_mask"]
    ratio = (acc / retest).replace([np.inf, -np.inf], np.nan)

    model = model_name or run_cfg["model"].split("/")[-1]
    cost_path = ROOT / "runs" / run_id / "cost.json"
    cost = json.loads(cost_path.read_text())["total"] if cost_path.exists() else {}

    ci_lo, ci_hi = _ci(acc)
    r_lo, r_hi = _ci(ratio)
    row = {
        "model": model,
        "parameters": parameters or _infer_parameters(model) or "—",
        "condition": run_cfg.get("condition", run_cfg.get("variant", "?")),
        "N": int(summary["n_personas"]),
        "model_accuracy": float(acc.mean()),
        "human_accuracy": float(retest.mean()),
        "human_relative": float(acc.mean() / retest.mean()),
        "model_ci_low": ci_lo,
        "model_ci_high": ci_hi,
        "relative_ci_low": r_lo,
        "relative_ci_high": r_hi,
        "random_seed_p2_5": np.nan,
        "random_seed_p97_5": np.nan,
        "random_runs": np.nan,
        "parse_rate": float(summary["parse_rate"]),
        "prompt_tokens": cost.get("prompt_tokens", np.nan),
        "completion_tokens": cost.get("completion_tokens", np.nan),
        "gpu_hours": cost.get("gpu_hours", np.nan),
        "usd": cost.get("usd", np.nan),
        "run_id": run_id,
    }

    df = _load_table()
    df = df[df.run_id != run_id]  # re-adding a re-graded run replaces its row
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    _write(df)
    print(pd.DataFrame([row]).to_string(index=False))


def add_random(n_runs: int) -> None:
    truth = metric.load_formatted_csv(CSV_DIR / "responses_wave1_3_formatted.csv")
    wave4 = metric.load_formatted_csv(CSV_DIR / "responses_wave4_formatted.csv")
    th = metric.decile_thresholds(truth)
    truth, wave4 = (metric.apply_decile_transform(d, th) for d in (truth, wave4))
    truth_m, wave4_m = metric.mask_to_common(truth, wave4)
    human = metric.headline_accuracy(wave4_m, truth_m)

    accs = []
    for seed in range(n_runs):
        rand = metric.random_baseline(truth_m, seed=seed)
        rand_m, t_m = metric.mask_to_common(rand, truth_m)
        accs.append(metric.headline_accuracy(rand_m, t_m))
    accs = np.array(accs)

    row = {
        "model": "Uniform Random",
        "parameters": "—",
        "condition": "uniform_random_no_llm",
        "N": int(len(truth_m)),
        "model_accuracy": float(accs.mean()),
        "human_accuracy": float(human),
        "human_relative": float(accs.mean() / human),
        "model_ci_low": np.nan,
        "model_ci_high": np.nan,
        "relative_ci_low": np.nan,
        "relative_ci_high": np.nan,
        "random_seed_p2_5": float(np.percentile(accs, 2.5)),
        "random_seed_p97_5": float(np.percentile(accs, 97.5)),
        "random_runs": float(n_runs),
        "parse_rate": np.nan, "prompt_tokens": np.nan, "completion_tokens": np.nan,
        "gpu_hours": np.nan, "usd": np.nan, "run_id": "uniform_random",
    }
    df = _load_table()
    df = df[df.run_id != "uniform_random"]
    df = pd.concat([pd.DataFrame([row]), df], ignore_index=True)
    _write(df)
    print(pd.DataFrame([row]).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--add", metavar="RUN_ID")
    ap.add_argument("--model-name", default=None, help="display name override for the model column")
    ap.add_argument("--parameters", default=None, help='e.g. "3B"; inferred from the model name if omitted')
    ap.add_argument("--random", action="store_true", help="add/refresh the Uniform Random row")
    ap.add_argument("--random-runs", type=int, default=100)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    if args.random:
        add_random(args.random_runs)
    if args.add:
        add_run(args.add, args.model_name, args.parameters)
    if args.show or not (args.random or args.add):
        df = _load_table()
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(df.to_string(index=False) if len(df) else "table is empty")


if __name__ == "__main__":
    main()
