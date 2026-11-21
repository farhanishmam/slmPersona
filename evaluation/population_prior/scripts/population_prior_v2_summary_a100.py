"""Build population_prior_v2: v1's per-task comparison with the matched A100 Summary runs.

v1 took Summary task scores from the September SageMaker runs (0.6B-4B) and the
8B RTX PRO 6000 run. v2 replaces only those 68 rows with the per-field Summary
runs of campaign summary-a100-v3 (same A100, commit and package lock as the
grounded runs; slmPersona notebook 26). The floor and every other condition are
v1's, unchanged. Then run population_prior_task_wins.py on the v2 folder:

    python evaluation/population_prior/scripts/population_prior_v2_summary_a100.py
    python evaluation/population_prior/scripts/population_prior_task_wins.py \
        --out evaluation/population_prior/results/population_prior_v2
"""
import pathlib
import shutil

import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
V1 = ROOT / "evaluation/population_prior/results/population_prior_v1"
V2 = ROOT / "evaluation/population_prior/results/population_prior_v2"
RUNS = ROOT / "methods/grounding/results/summary-a100-v3"
SIZES = {"0.6B": "0.6b", "1.7B": "1.7b", "4B": "4b", "8B": "8b"}


def main():
    V2.mkdir(parents=True, exist_ok=False)
    long_df = pd.read_csv(V1 / "condition_task_accuracy.csv")
    keep = long_df[long_df.condition != "Summary"]
    new = []
    for size, s in SIZES.items():
        path = RUNS / f"qwen3-{s}_persona_summary_zero_shot_percol-a100-v3/scoring_v6/task_summary.csv"
        task = pd.read_csv(path)
        assert len(task) == 17 and (task.participants == 2058).all(), path
        new += [{"condition": "Summary", "size": size, "task": t, "accuracy_percent": v}
                for t, v in zip(task.task, task.model_percent)]
    out = pd.concat([keep, pd.DataFrame(new)], ignore_index=True)
    assert len(out) == len(long_df) and set(out.task) == set(long_df.task)
    out.to_csv(V2 / "condition_task_accuracy.csv", index=False)
    shutil.copy2(V1 / "population_prior_task_accuracy.csv", V2 / "population_prior_task_accuracy.csv")
    print(f"wrote {V2}: {len(new)} Summary rows replaced, {len(keep)} kept from v1")


if __name__ == "__main__":
    main()
