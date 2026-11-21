"""Build population_prior_v3: v2 with the matched A100 Empty and Full text baselines.

v1 and v2 took Empty and Full task scores from the archived L40S campaign
(archive/text_persona/pre_a100_results). v3 replaces those 136 rows with the A100
text campaign (methods/text_persona/results/{empty,full}_text_a100, the inputs of
notebook 25). Summary is v2's (summary-a100-v3), Grounded and PSII are v1's, and
the floor is unchanged. Then run population_prior_task_wins.py on the v3 folder:

    python evaluation/population_prior/scripts/population_prior_v3_text_a100.py
    python evaluation/population_prior/scripts/population_prior_task_wins.py \
        --out evaluation/population_prior/results/population_prior_v3
"""
import pathlib
import shutil

import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
V2 = ROOT / "evaluation/population_prior/results/population_prior_v2"
V3 = ROOT / "evaluation/population_prior/results/population_prior_v3"
TEXT = ROOT / "methods/text_persona/results"
SIZES = {"0.6B": "qwen3_06b", "1.7B": "qwen3_17b", "4B": "qwen3_4b", "8B": "qwen3_8b"}


def main():
    V3.mkdir(parents=True, exist_ok=False)
    long_df = pd.read_csv(V2 / "condition_task_accuracy.csv")
    keep = long_df[~long_df.condition.isin(["Empty", "Full"])]
    new = []
    for size, key in SIZES.items():
        sources = {
            "Empty": (TEXT / f"empty_text_a100/scoring_v6/{key}/task_summary.csv", "model_percent"),
            "Full": (TEXT / f"full_text_a100/scoring_v6/{key}/full_empty_task_summary.csv", "full_percent"),
        }
        for cond, (path, col) in sources.items():
            task = pd.read_csv(path)
            assert len(task) == 17 and (task.participants == 2058).all(), path
            new += [{"condition": cond, "size": size, "task": t, "accuracy_percent": v}
                    for t, v in zip(task.task, task[col])]
    out = pd.concat([keep, pd.DataFrame(new)], ignore_index=True)
    assert len(out) == len(long_df) and set(out.task) == set(long_df.task)
    out.to_csv(V3 / "condition_task_accuracy.csv", index=False)
    shutil.copy2(V2 / "population_prior_task_accuracy.csv", V3 / "population_prior_task_accuracy.csv")
    print(f"wrote {V3}: {len(new)} Empty/Full rows replaced, {len(keep)} kept from v2")


if __name__ == "__main__":
    main()
