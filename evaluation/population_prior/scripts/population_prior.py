"""Population-prior floor under the frozen v6 scorer (paper Sec. 3, Appendix "Population-Prior Floor").

Each variant gives every person the same answer for each field, then scores it
with src.score_v6.score_person, exactly like a twin:

    median      median of the 2,058 Wave 1-3 targets (the paper's floor, Yhat^C)
    median_low  lower median (always an observed answer; equals median here)
    mode        most common target answer (ties -> smallest value)
    loo_median  median of the other 2,057 people's targets (no own target)
    w4_median   median of the Wave 4 retest answers (no target data)

Writes aggregate tables only (no person rows) to --out:

    population_prior_accuracy.csv       accuracy, 95% participant-bootstrap CI
                                        (10,000 replicates, seed 42), PSS
    population_prior_task_accuracy.csv  task x variant accuracy, plus human retest
    population_prior_meta.json          field counts and settings

    python scripts/population_prior.py --out results/paper_summary/population_prior_v1
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import score_v6 as S  # noqa: E402


def _values(people, attr, col):
    raw = [getattr(p, attr).get(col) for p in people]
    return np.array([float(x) for x in raw if x is not None and pd.notna(x)])


def _mode(a):
    u, c = np.unique(a, return_counts=True)
    return float(u[np.argmax(c)])


def build_answers(people):
    cols = sorted({c for p in people for c in p.truth})
    const = {"median": {}, "median_low": {}, "mode": {}, "w4_median": {}}
    loo = {}
    n_frac = 0
    for c in cols:
        t = _values(people, "truth", c)
        med = float(np.median(t))
        const["median"][c] = med
        n_frac += med != np.floor(med)
        const["median_low"][c] = float(np.percentile(t, 50, method="lower"))
        const["mode"][c] = _mode(t)
        w = _values(people, "retest", c)
        const["w4_median"][c] = float(np.median(w)) if w.size else med
        s = np.sort(t)
        # Removing any copy of the same value gives the same leave-one-out median.
        loo[c] = {float(u): float(np.median(np.delete(s, np.searchsorted(s, u)))) for u in np.unique(s)}
    return cols, const, loo, n_frac


def score_variant(people, name, predict):
    summaries, tasks = [], []
    for p in people:
        summary, _, task_df = S.score_person(p, predict(p), set(), [], name)
        summaries.append(summary)
        tasks.append(task_df)
    summ = pd.DataFrame(summaries)
    acc = summ["model_accuracy"].to_numpy()
    rng = np.random.default_rng(S.BOOTSTRAP_SEED)
    idx = rng.integers(0, len(acc), (S.N_BOOT, len(acc)))
    lo, hi = np.percentile(acc[idx].mean(axis=1), [2.5, 97.5])
    row = {
        "variant": name,
        "accuracy": 100 * acc.mean(),
        "ci_low": 100 * lo,
        "ci_high": 100 * hi,
        "human": 100 * summ["human_accuracy"].mean(),
        "n": len(acc),
    }
    return row, S.task_summary(pd.concat(tasks, ignore_index=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "results" / "paper_summary" / "population_prior_v1"))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cohort = S.load_cohort()
    people = [cohort.people[pid] for pid in cohort.order]
    cols, const, loo, n_frac = build_answers(people)
    scored = {spec["column"] for p in people for spec in p.specs}

    rows, task_tabs = [], {}
    for name, table in const.items():
        row, ts = score_variant(people, name, lambda p, tb=table: {c: tb[c] for c in p.truth})
        rows.append(row)
        task_tabs[name] = ts

    def loo_predict(p):
        pred = {}
        for c, y in p.truth.items():
            pred[c] = loo[c][float(y)] if y is not None and pd.notna(y) else const["median"][c]
        return pred

    row, ts = score_variant(people, "loo_median", loo_predict)
    rows.append(row)
    task_tabs["loo_median"] = ts

    acc = pd.DataFrame(rows)
    floor = float(acc.loc[acc.variant == "median", "accuracy"].iloc[0])
    acc["pss_vs_median"] = (acc["accuracy"] - floor) / (acc["human"] - floor)
    acc.to_csv(out / "population_prior_accuracy.csv", index=False)

    wide = pd.DataFrame({k: v.set_index("task")["model_percent"] for k, v in task_tabs.items()})
    wide["human"] = task_tabs["median"].set_index("task")["human_percent"]
    wide.index.name = "task"
    wide.to_csv(out / "population_prior_task_accuracy.csv")

    meta = {
        "target_fields": len(cols),
        "scored_fields": len(scored),
        "noninteger_medians": int(n_frac),
        "participants": len(people),
        "bootstrap": {"replicates": S.N_BOOT, "seed": S.BOOTSTRAP_SEED},
        "scorer": "src.score_v6 (frozen v6)",
    }
    (out / "population_prior_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(acc.round(2).to_string(index=False))
    print(wide.round(2).to_string())


if __name__ == "__main__":
    main()
