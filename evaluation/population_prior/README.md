# Population-prior floor

Imported from `origin/pipeline/matrix-fix-reruns` (commit `251273e`, Jamie). Each variant gives every person the same answer on each field and scores it with the shared V6 scorer (`src.score_v6`), exactly as a twin is scored. No model is involved.

| Variant | Accuracy | 95% CI | PSS vs median |
|---|---:|---:|---:|
| Item median (paper floor) | 75.53 | [75.22, 75.83] | 0 |
| Leave-one-out median | 75.53 | [75.22, 75.83] | 0 |
| Wave 4 retest median | 75.47 | [75.15, 75.77] | −0.009 |
| Mode | 74.39 | [74.06, 74.70] | −0.183 |

N=2,058; 122 scored of 126 target fields; 0 non-integer medians; participant bootstrap with 10,000 replicates (seed 42). Human retest 81.73.

- [scripts/population_prior.py](scripts/population_prior.py) writes `population_prior_accuracy.csv`, `population_prior_task_accuracy.csv` and `population_prior_meta.json`. It needs `data/raw/` (not committed).
- [scripts/population_prior_task_wins.py](scripts/population_prior_task_wins.py) compares 20 twins (Empty, Full, Summary, Grounded and PSII at four sizes) with the floor, task by task, and writes `condition_task_accuracy.csv`, `task_wins.csv` and `task_floor_table.csv`.
- Outputs: [results/population_prior_v1/](results/population_prior_v1/). The flat `scripts/population_prior*.py` and `results/paper_summary/population_prior_v1/` paths are compatibility links.

**Comparison caveats.** The task comparison mixes environments. Empty and Full come from the archived L40S campaign (`archive/text_persona/pre_a100_results`). Summary 0.6B–4B come from the September SageMaker runs, read with `--collect` from an external folder (`../twin2k-slm/results`) that is not in this repository; their values are preserved in `condition_task_accuracy.csv`. The 8B Summary run used an RTX PRO 6000, although its run ID carries the `colab-a100-v2` tag (the script docstring calls it A100). Rerun `--collect` if the text baselines move to the matched A100 campaign.

**v2: matched A100 Summary.** [scripts/population_prior_v2_summary_a100.py](scripts/population_prior_v2_summary_a100.py) builds [results/population_prior_v2/](results/population_prior_v2/) from v1 by replacing only the 68 Summary rows with the per-field `summary-a100-v3` runs (same A100, commit and lock as the grounded runs); the floor and the other conditions are v1's. `population_prior_task_wins.py --out results/population_prior_v2` then gives the comparison. As in v1, no twin beats the floor on more than one task: Summary 0.6B wins Pricing by 0.02 points and Summary 8B wins Myside bias by 0.32 (0.26 in v1). The human retest beats it on 16 of 17. Rerunning the task-wins step on v1's inputs reproduces v1's outputs exactly.

**v3: all text baselines on the A100.** [scripts/population_prior_v3_text_a100.py](scripts/population_prior_v3_text_a100.py) builds [results/population_prior_v3/](results/population_prior_v3/) from v2 by replacing the 136 Empty and Full rows with the A100 text campaign ([methods/text_persona/results](../../methods/text_persona/results)). Task wins are unchanged from v2; the only rounded change in best-twin-minus-floor is Absolute vs relative savings (−15.0, was −14.9) and Less is more (−2.3, was −2.2). v3 is the paper's comparison.
