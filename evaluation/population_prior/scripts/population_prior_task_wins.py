"""Per-task comparison of twins with the population-prior floor (paper RQ1 and Appendix).

Step 1 (--collect) gathers task-level v6 accuracy for the 20 twins that have
task scores (Empty, Full, Summary, Grounded, PSII at 0.6B-8B) into one
aggregate table, condition_task_accuracy.csv. Sources:

    Empty, Full   Jay's task_level_full_vs_empty_long.csv (origin/main,
                  archive/text_persona/pre_a100_results/final_analysis/)
    Summary       SageMaker matrixfix zero-shot runs (0.6B-4B, --summary-dir)
                  and the 8B per-column A100 run in results/colab-a100-v2
    Grounded      results/colab-a100-v2 (A100)
    PSII          own vectors, pooled dev 200 + holdout 1,858
                  (results/final_analysis_{dev200,holdout}-mentor-psii-v1)

Person-vector conditions are not included (only overall scores exist).

Step 2 (default) compares each twin with the floor from
scripts/population_prior.py and writes task_wins.csv (tasks each twin beats)
and task_floor_table.csv (floor, human, best twin per task).

    git show origin/main:archive/text_persona/pre_a100_results/final_analysis/task_level_full_vs_empty_long.csv > /tmp/jay.csv
    python scripts/population_prior_task_wins.py --collect --jay /tmp/jay.csv \\
        --summary-dir ../twin2k-slm/results
    python scripts/population_prior_task_wins.py
"""
import argparse
import pathlib

import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
OUT = ROOT / "results" / "paper_summary" / "population_prior_v1"
SIZES = [("0.6B", "0.6b"), ("1.7B", "1.7b"), ("4B", "4b"), ("8B", "8b")]
A100 = ROOT / "results" / "colab-a100-v2"


def _task_summary(path):
    return pd.read_csv(path).set_index("task")["model_percent"]


def collect(jay_csv, summary_dir):
    series = {}
    jay = pd.read_csv(jay_csv)
    for size, g in jay.groupby("model"):
        g = g.set_index("task")
        series[("Empty", size)] = g["empty_percent"]
        series[("Full", size)] = g["full_percent"]
    for size, s in SIZES:
        series[("Grounded", size)] = _task_summary(
            A100 / f"qwen3-{s}_rich_self_report_grounding_summary_colab-a100-v2/scoring_v6/task_summary.csv")
        if size == "8B":
            path = A100 / "qwen3-8b_persona_summary_zero_shot_percol-colab-a100-v2/scoring_v6/task_summary.csv"
        else:
            path = (pathlib.Path(summary_dir)
                    / f"qwen3-{s}_persona_summary_zero_shot_twin2k-matrixfix-zero-20260908_merged122/scoring_v6/task_summary.csv")
        series[("Summary", size)] = _task_summary(path)
    dev = pd.read_csv(ROOT / "results/final_analysis_dev200-mentor-psii-v1/task_level_correct_vs_zero_long.csv")
    hold = pd.read_csv(ROOT / "results/final_analysis_holdout-mentor-psii-v1/task_level_correct_vs_zero_long.csv")
    for size, _ in SIZES:
        d = dev[dev.model == size].set_index("task")["correct_percent"]
        h = hold[hold.model == size].set_index("task")["correct_percent"]
        series[("PSII", size)] = (200 * d + 1858 * h) / 2058
    rows = [
        {"condition": c, "size": size, "task": task, "accuracy_percent": v}
        for (c, size), s in series.items() for task, v in s.items()
    ]
    return pd.DataFrame(rows)


def compare(long_df, floor_csv):
    floor = pd.read_csv(floor_csv, index_col="task")
    F, H = floor["median"], floor["human"]
    wide = long_df.pivot_table(index="task", columns=["condition", "size"], values="accuracy_percent")
    wide = wide.reindex(F.index)
    wins = []
    for (cond, size), s in wide.items():
        beat = s > F
        wins.append({
            "condition": cond, "size": size, "overall": s.mean(),
            "tasks_beating_floor": int(beat.sum()),
            "tasks_won": "; ".join(s.index[beat]),
            "max_margin_over_floor": (s - F).max(),
        })
    flat = wide.copy()
    flat.columns = [f"{c} {s}" for c, s in flat.columns]
    table = pd.DataFrame({
        "floor_median": F, "human": H,
        "best_twin": flat.max(axis=1), "best_twin_condition": flat.idxmax(axis=1),
        "best_minus_floor": flat.max(axis=1) - F,
        "twins_tied_with_floor": (flat.sub(F, axis=0).abs() < 1e-9).sum(axis=1),
        "floor_mode": floor["mode"], "floor_w4_median": floor["w4_median"],
    }).sort_values("floor_median", ascending=False)
    return pd.DataFrame(wins), table, int((H > F).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--collect", action="store_true", help="rebuild condition_task_accuracy.csv from run outputs")
    ap.add_argument("--jay", help="Jay's task_level_full_vs_empty_long.csv (needed with --collect)")
    ap.add_argument("--summary-dir", default=str(ROOT.parent / "twin2k-slm" / "results"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    long_path = out / "condition_task_accuracy.csv"
    if args.collect:
        if not args.jay:
            ap.error("--collect needs --jay")
        collect(args.jay, args.summary_dir).to_csv(long_path, index=False)
    long_df = pd.read_csv(long_path)
    wins, table, human_wins = compare(long_df, out / "population_prior_task_accuracy.csv")
    wins.to_csv(out / "task_wins.csv", index=False)
    table.to_csv(out / "task_floor_table.csv")
    pd.set_option("display.width", 200)
    print(wins.round(2).to_string(index=False))
    print(table.round(2).to_string())
    print(f"human retest beats the floor on {human_wins} of {len(table)} tasks; "
          f"most tasks any twin beats it on: {wins.tasks_beating_floor.max()}")


if __name__ == "__main__":
    main()
