# PSII on Twin-2K-500: findings

**Date:** 2026-11-06 (development cohort), 2026-11-07 (holdout)
**Status:** complete. Sections 1–7 cover the 200 development people, and [section 8](#8-holdout) the 1,858 holdout people.
**Code:** `farhanishmam/slmPersona`, branch `pipeline/matrix-fix-reruns`, run at commit `8127259ac6adf508f15e0848012b789a7ebd6d7f`.
**Instructions followed:** `docs/psii_runbook.md` on the branch head.

## Summary

PSII did not beat its shuffled control for any of the four Qwen3 models on the 200 development people, and it lowered accuracy by 3.5 to 8.8 points compared with no injection. All 8 PSII runs failed Jay's format gate. The 8B and 4B Zero runs also failed it, on one slider question that has nothing to do with injection.

The holdout confirms this with much narrower intervals. Correct − Shuffled is between −0.66 and −0.01 points, and every interval includes zero. Correct is 2.7 to 9.4 points below Zero, and all 8 holdout PSII runs also failed the gate.

All 12 runs finished and were scored, with 12,600 replies each and no duplicates. Every run contains exactly the 200 development people and no holdout person.

| Name in this file | Condition | Injected vectors |
|---|---|---|
| Correct | `psii_demographic` | the person's own |
| Shuffled | `psii_demographic_shuffled` | a donor's (seed-42 derangement) |
| Zero | `demographic_zero_shot` | none |

All three get the same prompt. Correct − Shuffled is the main contrast, and Correct − Zero is the second.

## 1. Environment

- **GPU:** NVIDIA RTX PRO 4000 Blackwell, 24 GB, for all 12 runs.
- **Driver:** 595.91.07
- **`git rev-parse HEAD`:** `8127259ac6adf508f15e0848012b789a7ebd6d7f`
- **Packages:** torch 2.13.0, transformers 5.16.1, Python 3.12.13.
- **Backend:** `transformers`, as the runbook requires.

| Model | Node | Slurm job | Cards |
|---|---|---|---|
| 8B | grn082 | 2289699 | 0–2 |
| 4B | grn082 | 2289699 | 3–5 |
| 1.7B | grn084 | 2325952 | 0–2 |
| 0.6B | grn086 | 2325954 | 0–2 |

## 2. `smoke_report.md` (whole file)

This is `results/psii_check_dev200-mentor-psii-v1/smoke_report.md`. Its "smoke test" wording and Colab units don't fit this run, so ignore `full_run_units`.

```
# PSII smoke test

## Runs

| model | condition | people | replies | seconds_per_call | full_run_hours | full_run_units | format_gate | invalid_questions | zero_credit_fields | unmatched_choice_fields | cut_off | empty | range | comma_number | markdown | describes_self | repeated_lines | overflow_bangs | think_text | accuracy_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B | psii_demographic | 200 | 12600 | 0.5357 | 19.3 | 130 | failed | 17 | 0 | 2584 | 930 | 0 | 0 | 0 | 114 | 23 | 47 | 0 | 0 | 56.3 |
| Qwen/Qwen3-8B | psii_demographic_shuffled | 200 | 12600 | 0.5822 | 21.0 | 141 | failed | 23 | 0 | 3349 | 1237 | 0 | 0 | 0 | 124 | 53 | 5 | 0 | 0 | 55.46 |
| Qwen/Qwen3-8B | demographic_zero_shot | 200 | 12600 | 0.3671 | 13.2 | 89 | failed | 21 | 0 | 6 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 64.14 |
| Qwen/Qwen3-4B | psii_demographic | 200 | 12600 | 0.4265 | 15.4 | 103 | failed | 50 | 0 | 2001 | 983 | 0 | 9 | 1 | 17 | 38 | 5 | 0 | 0 | 57.26 |
| Qwen/Qwen3-4B | psii_demographic_shuffled | 200 | 12600 | 0.4379 | 15.8 | 106 | failed | 57 | 0 | 2410 | 1250 | 0 | 11 | 2 | 49 | 22 | 4 | 0 | 0 | 56.33 |
| Qwen/Qwen3-4B | demographic_zero_shot | 200 | 12600 | 0.2724 | 9.8 | 66 | failed | 1 | 0 | 59 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 66.04 |
| Qwen/Qwen3-1.7B | psii_demographic | 200 | 12600 | 0.2191 | 7.9 | 53 | failed | 96 | 0 | 343 | 160 | 0 | 0 | 0 | 6 | 0 | 2 | 0 | 0 | 57.19 |
| Qwen/Qwen3-1.7B | psii_demographic_shuffled | 200 | 12600 | 0.2204 | 7.9 | 53 | failed | 101 | 0 | 279 | 185 | 0 | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 57.65 |
| Qwen/Qwen3-1.7B | demographic_zero_shot | 200 | 12600 | 0.2044 | 7.4 | 50 | passed | 0 | 0 | 120 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 60.94 |
| Qwen/Qwen3-0.6B | psii_demographic | 200 | 12600 | 0.2085 | 7.5 | 51 | failed | 125 | 0 | 586 | 35 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 52.87 |
| Qwen/Qwen3-0.6B | psii_demographic_shuffled | 200 | 12600 | 0.2022 | 7.3 | 49 | failed | 110 | 0 | 566 | 31 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 53.04 |
| Qwen/Qwen3-0.6B | demographic_zero_shot | 200 | 12600 | 0.1976 | 7.1 | 48 | passed | 0 | 0 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 56.35 |

## Projected full runs (N = 2,058, all conditions above)

| model | units |
|---|---|
| Qwen/Qwen3-8B | 360 |
| Qwen/Qwen3-4B | 275 |
| Qwen/Qwen3-1.7B | 156 |
| Qwen/Qwen3-0.6B | 148 |
| total | 939 |

## Injection size (median hidden-state norm at each injection layer)

| model | layer | hidden_norm | injection_norm | noise_norm | ratio_median | ratio_max | with_noise_median | nonfinite_prompts | next_token_changed_rate |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | 13 | 50.1 | 3.4 | 9.6 | 0.068 | 0.073 | 0.204 | 0 | 0.188 |
| Qwen/Qwen3-0.6B | 17 | 95.1 | 17.3 | 9.6 | 0.182 | 0.189 | 0.208 | 0 | 0.188 |
| Qwen/Qwen3-0.6B | 21 | 232.2 | 71.8 | 9.6 | 0.309 | 0.347 | 0.312 | 0 | 0.188 |
| Qwen/Qwen3-1.7B | 13 | 161.0 | 15.0 | 13.6 | 0.093 | 0.104 | 0.125 | 0 | 0.0 |
| Qwen/Qwen3-1.7B | 17 | 367.6 | 113.0 | 13.6 | 0.307 | 0.312 | 0.309 | 0 | 0.0 |
| Qwen/Qwen3-1.7B | 21 | 1039.1 | 395.5 | 13.6 | 0.38 | 0.398 | 0.38 | 0 | 0.0 |
| Qwen/Qwen3-4B | 17 | 52.2 | 3.8 | 15.2 | 0.073 | 0.134 | 0.3 | 0 | 0.188 |
| Qwen/Qwen3-4B | 22 | 79.3 | 28.1 | 15.2 | 0.353 | 0.419 | 0.402 | 0 | 0.188 |
| Qwen/Qwen3-4B | 27 | 173.0 | 107.2 | 15.2 | 0.622 | 0.674 | 0.628 | 0 | 0.188 |
| Qwen/Qwen3-8B | 17 | 90.7 | 6.4 | 19.2 | 0.07 | 0.14 | 0.224 | 0 | 0.5 |
| Qwen/Qwen3-8B | 22 | 156.2 | 57.9 | 19.2 | 0.371 | 0.428 | 0.391 | 0 | 0.5 |
| Qwen/Qwen3-8B | 27 | 363.3 | 230.4 | 19.2 | 0.636 | 0.792 | 0.638 | 0 | 0.5 |

Jay (Qwen3-8B, block 17): ratio 0.116 (alpha 4) passed his format gate; 0.232 (alpha 8) failed it.

Accuracy covers only the smoke-test people, so it is noisy. Projected hours assume the smoke test's seconds per call.
```

## 3. Accuracy and contrasts

Values are percentages with 95% confidence intervals. Human retest accuracy is 80.96% [79.85, 82.04] for every model.

| Model | Correct | Shuffled | Zero | Correct − Shuffled | Correct − Zero |
|---|---|---|---|---|---|
| 8B | 56.30 [54.77, 57.78] | 55.46 [53.81, 57.00] | 64.14 [63.26, 65.04] | +0.84 [−1.23, +2.86] | −7.85 [−9.49, −6.29] |
| 4B | 57.26 [55.68, 58.83] | 56.33 [54.76, 57.88] | 66.04 [65.16, 66.93] | +0.93 [−1.11, +3.03] | −8.77 [−10.46, −7.14] |
| 1.7B | 57.19 [56.14, 58.25] | 57.65 [56.60, 58.71] | 60.94 [60.03, 61.85] | −0.47 [−1.47, +0.56] | −3.76 [−4.89, −2.59] |
| 0.6B | 52.87 [51.78, 53.95] | 53.04 [51.94, 54.12] | 56.35 [55.40, 57.28] | −0.17 [−1.19, +0.87] | −3.48 [−4.45, −2.55] |

- **Condition intervals:** these come from `results/<run_id>/scoring_v6/bootstrap_ci_v6.csv`.
- **Contrast intervals:** those folders have none, so they were computed with the team's `scripts/v6_tables.py` (paired bootstrap, 10,000 replicates, seed 42). The output, including task-level contrasts, is in `logs/dev200_contrasts/`, outside `results/`. A copy is in this repo at `results/final_analysis_dev200-mentor-psii-v1/`.

## 4. Format gate, cut-off and unmatched replies

Ten of the 12 runs failed; only 1.7B Zero and 0.6B Zero passed. Zero-credit fields were 0 in every run, so all the failures come from invalid questions.

| Model | Condition | Gate | Invalid questions | Cut off | Unmatched |
|---|---|---|---|---|---|
| 8B | Correct | Failed | 17 | 930 | 2,584 |
| 8B | Shuffled | Failed | 23 | 1,237 | 3,349 |
| 8B | Zero | Failed | 21 | 0 | 6 |
| 4B | Correct | Failed | 50 | 983 | 2,001 |
| 4B | Shuffled | Failed | 57 | 1,250 | 2,410 |
| 4B | Zero | Failed | 1 | 0 | 59 |
| 1.7B | Correct | Failed | 96 | 160 | 343 |
| 1.7B | Shuffled | Failed | 101 | 185 | 279 |
| 1.7B | Zero | Passed | 0 | 0 | 120 |
| 0.6B | Correct | Failed | 125 | 35 | 586 |
| 0.6B | Shuffled | Failed | 110 | 31 | 566 |
| 0.6B | Zero | Passed | 0 | 0 | 5 |

- **Zero failures:** the 8B and 4B Zero failures have nothing to do with injection. All 22 are the slider question QID290 (`could_not_parse_slider`). In 8B Zero, 179 of 200 replies give 10 values and the 21 invalid ones give 9; the one invalid 4B reply also gives 9.
- **How invalid replies score:** they get zero credit and are never dropped (`src/score_v6.py:368-369`). Unmatched choices also score zero, but the gate doesn't count them.

## 5. GPU-hours (`total.gpu_hours` in `runs/<run_id>/cost.json`)

| Model | Correct | Shuffled | Zero | Total |
|---|---|---|---|---|
| 8B | 1.875 | 2.038 | 1.285 | 5.198 |
| 4B | 1.493 | 1.533 | 0.953 | 3.979 |
| 1.7B | 0.767 | 0.771 | 0.715 | 2.253 |
| 0.6B | 0.730 | 0.708 | 0.692 | 2.130 |
| **All 12** | | | | **13.560** |

These count model-call time only. Wall clock was 01:12 to 03:15 MST with all models running in parallel. These cards ran at 0.20–0.58 s per call, against 0.48–0.94 s in the runbook's A100 smoke test. The reason hasn't been investigated.

## 6. Checks, resumes and errors

**Checks that passed:**

- The lock check passed, and the vector check printed `vector files that differ: none`.
- `git status --porcelain` was empty before every launch and at the end, and `data/raw/` is unchanged.
- The people split printed `200 development, 1858 holdout`.
- `nvidia-smi` matched `EXPECTED_GPU=RTX PRO 4000`.
- All 12 `progress.json` files show `"complete": true`.
- Conditions of the same model have matching fingerprints.

**One resume:** `qwen3-1.7b_demographic_zero_shot` crashed at startup at 01:12:58, before any reply, with `OSError: [Errno 116] Stale file handle` while reading a Triton compile-cache file. The same command resumed it on the same card under the same `--run-id`. The suspected cause is 12 processes starting at once on shared storage, but that isn't confirmed.

**Errors:**

- **Launcher bug:** at 01:02–01:03, 8B, 4B and 1.7B stopped right after their injection checks with `run_model.sh: line 101: cond: unbound variable`. This was a bug in the run's own launcher script, not in the repo. No `src.run` had started, and the injection results were kept. AlmostAgents, a separate campaign sharing these cards, had to drain those 9 cards a second time because of it.
- **HTTPS clone:** it failed with `fatal: could not read Username for 'https://github.com': terminal prompts disabled`, so the same repo was cloned over SSH.
- **Dirty checkout:** runbook section 2 leaves `?? dev_pids.txt` and `?? holdout_pids.txt`, and `src.run` refuses a dirty checkout. `.gitignore` covers neither file at this commit, so the runbook needs fixing.
- **Launcher tests:** check-only tests at 00:44 refused all four models with exit code 3, as designed, because the cards were in use.

**Departures from the run instructions:**

- **Parallel runs:** models ran at the same time rather than one after another, at the operator's request. They started in the listed order, and each injection check ran before its model's conditions.
- **GPU count:** `src.run` uses one GPU per process and has no sharding, so 12 cards at once is the most this code can use. No new Slurm job was submitted. A pending request for 3090s on `notch328` never started, because that node was draining.
- **File locations:** the PID lists and logs sit beside the checkout, not in it, with their contents unchanged.
- **Environment variables:** added `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`, `OMP/MKL/OPENBLAS_NUM_THREADS=6`, `TOKENIZERS_PARALLELISM=false` and `PYTHONUNBUFFERED=1`, and unset `TRANSFORMERS_CACHE` and `PYTHONPATH`. None of these is an experimental setting.
- **Overwritten report:** runbook sections 3 and 4 write every model's report to the same folder, so `smoke_report.md` and `.csv` were overwritten despite the rule against overwriting. Each model's copy is in `logs/`.

**Settings that look wrong (none were changed):**

- **`coef` 2.0 looks too strong:** at the deepest layer, the injection is 63.6% of the hidden-state norm for 8B, 62.2% for 4B, 38.0% for 1.7B and 30.9% for 0.6B. Jay's 8B steering passed at 11.6% and failed at 23.2%, measured at block 17, so this is only a rough guide.
- **`noise_std` 0.3 was never calibrated for these models:** at the shallowest layer the noise is larger than the injection for 8B, 4B and 0.6B, and about equal for 1.7B. Correct and Shuffled share this noise, so it could be part of why they look alike. This design can't separate those causes.

**Deviations from the Toubia protocol** (from the runbook):

- One call per question with Jay's v6 renderer (`src/prompts_v6.py`), not one block per call.
- A 14-item Wave-1 demographic profile, not the persona text.
- PSII vectors at three depth tiers (50%, 64% and 79% of the layers), coef 2.0, with seeded noise of std 0.3 for every model.
- Transformers backend in float16, with vectors built in bfloat16.
- This run used RTX PRO 4000 cards and the 200-person cohort, scored with `--allow-missing`.
- `src/psii.py` lists the other adaptations.

## 7. Output folders

These folders are on the CHPC cluster, not in this repo. Under `/scratch/general/nfs1/u1592009/slm-persona-latest/slmPersona/`, each of these 12 run IDs has both `runs/<run_id>/` and `results/<run_id>/`:

```
qwen3-8b_psii_demographic_dev200-mentor-psii-v1
qwen3-8b_psii_demographic_shuffled_dev200-mentor-psii-v1
qwen3-8b_demographic_zero_shot_dev200-mentor-psii-v1
qwen3-4b_psii_demographic_dev200-mentor-psii-v1
qwen3-4b_psii_demographic_shuffled_dev200-mentor-psii-v1
qwen3-4b_demographic_zero_shot_dev200-mentor-psii-v1
qwen3-1.7b_psii_demographic_dev200-mentor-psii-v1
qwen3-1.7b_psii_demographic_shuffled_dev200-mentor-psii-v1
qwen3-1.7b_demographic_zero_shot_dev200-mentor-psii-v1
qwen3-0.6b_psii_demographic_dev200-mentor-psii-v1
qwen3-0.6b_psii_demographic_shuffled_dev200-mentor-psii-v1
qwen3-0.6b_demographic_zero_shot_dev200-mentor-psii-v1
```

Also in `slmPersona/`: `results/psii_check_dev200-mentor-psii-v1/`, which holds the final report and injection checks.

Beside the checkout in `slm-persona-latest/`: `logs/`, `psii_ops/`, `dev_pids.txt`, `holdout_pids.txt`, and `PSII_FINDINGS.md` (the working copy of this file).

## 8. Holdout

**Status: complete.** All 12 holdout runs finished and were scored on 2026-11-07. The holdout gives the same answer as the development cohort, with much narrower intervals.

The development report advised against running the holdout at these settings and suggested testing lower settings on the development cohort first. After reading the report, the campaign owner asked for the holdout to go ahead, so it ran with no setting changed. No lower-setting test has been run.

### Setup

- **People:** the other 1,858 people in `holdout_pids.txt`. Every run contains exactly these people and no development person.
- **Same as section 1:** the four models, three conditions, commit, settings, GPU type and card placement.
- **Tag:** `holdout-mentor-psii-v1`. The run IDs are the ones in section 7 with `holdout-mentor-psii-v1` in place of `dev200-mentor-psii-v1`.
- **Commands:** runbook section 4, with logs in `logs/holdout/` on the cluster.
- **Wall clock:** 11:36 MST on 2026-11-06 to 07:09 MST on 2026-11-07, with all 12 runs in parallel.

### Accuracy and contrasts

Values are percentages with 95% confidence intervals. Human retest accuracy for these people is 81.82% [81.50, 82.14].

| Model | Correct | Shuffled | Zero | Correct − Shuffled | Correct − Zero |
|---|---|---|---|---|---|
| 8B | 54.65 [54.06, 55.24] | 54.66 [54.09, 55.23] | 64.07 [63.76, 64.39] | −0.01 [−0.77, +0.76] | −9.42 [−10.06, −8.80] |
| 4B | 56.26 [55.72, 56.78] | 56.92 [56.38, 57.45] | 65.59 [65.28, 65.90] | −0.66 [−1.35, +0.03] | −9.33 [−9.87, −8.79] |
| 1.7B | 57.55 [57.21, 57.90] | 57.69 [57.34, 58.02] | 60.30 [60.00, 60.61] | −0.13 [−0.46, +0.22] | −2.75 [−3.12, −2.37] |
| 0.6B | 53.97 [53.60, 54.34] | 54.14 [53.78, 54.50] | 56.82 [56.49, 57.15] | −0.17 [−0.49, +0.16] | −2.85 [−3.14, −2.55] |

- **Correct − Shuffled:** no model shows an effect of the person's own vectors. Every interval includes zero, and the largest gap, 4B at −0.66, points the wrong way.
- **Correct − Zero:** injection costs 2.7–2.9 points for the two small models and 9.3–9.4 points for 4B and 8B. Every interval excludes zero.
- **Source:** both kinds of interval come from `results/final_analysis_holdout-mentor-psii-v1/`, made with `scripts/v6_tables.py` (paired bootstrap, 10,000 replicates, seed 42). Task-level contrasts are in the same folder.

### Development compared with holdout

| Model | Correct − Shuffled, development | Correct − Shuffled, holdout | Correct − Zero, development | Correct − Zero, holdout |
|---|---|---|---|---|
| 8B | +0.84 | −0.01 | −7.85 | −9.42 |
| 4B | +0.93 | −0.66 | −8.77 | −9.33 |
| 1.7B | −0.47 | −0.13 | −3.76 | −2.75 |
| 0.6B | −0.17 | −0.17 | −3.48 | −2.85 |

The small positive Correct − Shuffled gaps for 8B and 4B in the development cohort were noise. On 1,858 people they are gone.

### Format gate, cut-off and unmatched replies

The same 10 of 12 runs failed as in the development cohort; only 1.7B Zero and 0.6B Zero passed. Zero-credit fields were 0 in every run.

| Model | Condition | Gate | Invalid questions | Cut off | Unmatched |
|---|---|---|---|---|---|
| 8B | Correct | Failed | 311 | 12,599 | 31,709 |
| 8B | Shuffled | Failed | 298 | 12,420 | 31,312 |
| 8B | Zero | Failed | 239 | 0 | 77 |
| 4B | Correct | Failed | 583 | 9,989 | 19,238 |
| 4B | Shuffled | Failed | 564 | 9,633 | 18,791 |
| 4B | Zero | Failed | 1 | 0 | 519 |
| 1.7B | Correct | Failed | 938 | 1,619 | 3,073 |
| 1.7B | Shuffled | Failed | 945 | 1,765 | 3,142 |
| 1.7B | Zero | Passed | 0 | 0 | 1,100 |
| 0.6B | Correct | Failed | 1,191 | 370 | 5,708 |
| 0.6B | Shuffled | Failed | 1,130 | 425 | 5,405 |
| 0.6B | Zero | Passed | 0 | 0 | 77 |

- **Zero failures:** again, all are the slider question QID290 (`could_not_parse_slider`): 239 of 1,858 replies for 8B (12.9%), and 1 for 4B. They have nothing to do with injection.
- **PSII failures:** most of 0.6B's invalid replies are on QID290, most of 1.7B's on the sliders QID154 and QID156, and most of 8B's on the matrix questions QID287–289. For 4B, the most common reason is a reply with no value the scorer can read. Per-reply details are in each run's `scoring_v6/invalid_generation_records.csv` on the cluster.
- **Empty replies:** 8B Correct also has 8.
- **Cut-off replies:** in the 8B and 4B PSII runs, 8–11% of replies were cut off.

### GPU-hours (`total.gpu_hours`)

| Model | Correct | Shuffled | Zero | Total |
|---|---|---|---|---|
| 8B | 19.468 | 19.492 | 11.869 | 50.829 |
| 4B | 14.227 | 13.499 | 8.765 | 36.491 |
| 1.7B | 7.184 | 7.307 | 6.488 | 20.979 |
| 0.6B | 6.967 | 6.671 | 6.260 | 19.898 |
| **All 12** | | | | **128.197** |

The development speeds projected about 126.

### Checks, resumes and errors

**Checks that passed:**

- `git status --porcelain` was empty before every launch and at the end, with HEAD at `8127259`.
- A check-only pass of the launcher succeeded on all four models before any GPU work, and `nvidia-smi` matched `EXPECTED_GPU=RTX PRO 4000`.
- Every run has `"complete": true` and 117,054 replies (1,858 people × 63 questions), with no duplicates.
- The environment check in `environment_check.csv` is `same` for all 8 contrasts.
- `data/raw/` has no file changed since the holdout started.

**Resumes and errors:** there were none. No run crashed, restarted or ran out of memory. The watcher, which only reports, stopped once when the operator's session ended and was restarted. The runs were not affected.

**Departures from the runbook:**

- **Injection check:** following the "same commands", it ran on the first four holdout people and is in `results/psii_check_holdout-mentor-psii-v1/` on the cluster. Those files list person IDs, so they aren't in this repo.
- **Report and tables made once:** `psii_smoke_report.py` and `v6_tables.py` were each run once with all 12 runs, not once per model as the runbook writes them. Run per model, each call would overwrite the previous model's output, so this time nothing in `results/` was overwritten.
- **Staggered starts:** the three conditions of each model started 20 seconds apart, to avoid the stale-file-handle crash seen in the development run.
- **Environment variables:** the same added variables as in the development run.
- **Report wording:** `smoke_report.md` still says "smoke test" and "smoke-test people", but here it covers the 1,858 holdout people. Ignore its `full_run_units` and projected-runs table.

### If the settings change later

Runbook rule 3 says not to look at holdout results when choosing settings. Any later change to `coef` or `noise_std` should be chosen on the development cohort only, without using these holdout numbers.

### Holdout `smoke_report.md` (whole file)

This is `results/psii_check_holdout-mentor-psii-v1/smoke_report.md`.

```
# PSII smoke test

## Runs

| model | condition | people | replies | seconds_per_call | full_run_hours | full_run_units | format_gate | invalid_questions | zero_credit_fields | unmatched_choice_fields | cut_off | empty | range | comma_number | markdown | describes_self | repeated_lines | overflow_bangs | think_text | accuracy_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-8B | psii_demographic | 1858 | 117054 | 0.5987 | 21.6 | 145 | failed | 311 | 0 | 31709 | 12599 | 8 | 1 | 0 | 1165 | 236 | 132 | 0 | 0 | 54.65 |
| Qwen/Qwen3-8B | psii_demographic_shuffled | 1858 | 117054 | 0.5995 | 21.6 | 145 | failed | 298 | 0 | 31312 | 12420 | 0 | 5 | 2 | 1827 | 191 | 136 | 0 | 0 | 54.66 |
| Qwen/Qwen3-8B | demographic_zero_shot | 1858 | 117054 | 0.365 | 13.1 | 88 | failed | 239 | 0 | 77 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 64.07 |
| Qwen/Qwen3-4B | psii_demographic | 1858 | 117054 | 0.4376 | 15.8 | 106 | failed | 583 | 0 | 19238 | 9989 | 0 | 71 | 10 | 231 | 306 | 54 | 0 | 0 | 56.26 |
| Qwen/Qwen3-4B | psii_demographic_shuffled | 1858 | 117054 | 0.4152 | 15.0 | 101 | failed | 564 | 0 | 18791 | 9633 | 0 | 47 | 12 | 147 | 269 | 62 | 0 | 0 | 56.92 |
| Qwen/Qwen3-4B | demographic_zero_shot | 1858 | 117054 | 0.2696 | 9.7 | 65 | failed | 1 | 0 | 519 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 65.59 |
| Qwen/Qwen3-1.7B | psii_demographic | 1858 | 117054 | 0.2209 | 8.0 | 54 | failed | 938 | 0 | 3073 | 1619 | 0 | 1 | 0 | 58 | 0 | 25 | 0 | 0 | 57.55 |
| Qwen/Qwen3-1.7B | psii_demographic_shuffled | 1858 | 117054 | 0.2247 | 8.1 | 54 | failed | 945 | 0 | 3142 | 1765 | 0 | 1 | 2 | 100 | 0 | 54 | 0 | 0 | 57.69 |
| Qwen/Qwen3-1.7B | demographic_zero_shot | 1858 | 117054 | 0.1996 | 7.2 | 48 | passed | 0 | 0 | 1100 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 60.3 |
| Qwen/Qwen3-0.6B | psii_demographic | 1858 | 117054 | 0.2143 | 7.7 | 52 | failed | 1191 | 0 | 5708 | 370 | 0 | 17 | 18 | 24 | 3 | 0 | 0 | 0 | 53.97 |
| Qwen/Qwen3-0.6B | psii_demographic_shuffled | 1858 | 117054 | 0.2052 | 7.4 | 50 | failed | 1130 | 0 | 5405 | 425 | 0 | 26 | 22 | 10 | 0 | 0 | 0 | 0 | 54.14 |
| Qwen/Qwen3-0.6B | demographic_zero_shot | 1858 | 117054 | 0.1925 | 6.9 | 47 | passed | 0 | 0 | 77 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 56.82 |

## Projected full runs (N = 2,058, all conditions above)

| model | units |
|---|---|
| Qwen/Qwen3-8B | 378 |
| Qwen/Qwen3-4B | 272 |
| Qwen/Qwen3-1.7B | 156 |
| Qwen/Qwen3-0.6B | 149 |
| total | 955 |

## Injection size (median hidden-state norm at each injection layer)

| model | layer | hidden_norm | injection_norm | noise_norm | ratio_median | ratio_max | with_noise_median | nonfinite_prompts | next_token_changed_rate |
|---|---|---|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | 13 | 50.0 | 3.3 | 9.6 | 0.067 | 0.069 | 0.203 | 0 | 0.562 |
| Qwen/Qwen3-0.6B | 17 | 95.0 | 17.2 | 9.6 | 0.181 | 0.196 | 0.207 | 0 | 0.562 |
| Qwen/Qwen3-0.6B | 21 | 231.9 | 76.6 | 9.6 | 0.331 | 0.366 | 0.333 | 0 | 0.562 |
| Qwen/Qwen3-1.7B | 13 | 161.1 | 15.7 | 13.6 | 0.097 | 0.098 | 0.129 | 0 | 0.062 |
| Qwen/Qwen3-1.7B | 17 | 368.6 | 115.6 | 13.6 | 0.313 | 0.342 | 0.316 | 0 | 0.062 |
| Qwen/Qwen3-1.7B | 21 | 1039.0 | 387.7 | 13.6 | 0.374 | 0.552 | 0.374 | 0 | 0.062 |
| Qwen/Qwen3-4B | 17 | 52.2 | 4.1 | 15.2 | 0.078 | 0.078 | 0.301 | 0 | 0.0 |
| Qwen/Qwen3-4B | 22 | 79.1 | 30.3 | 15.2 | 0.381 | 0.449 | 0.427 | 0 | 0.0 |
| Qwen/Qwen3-4B | 27 | 171.9 | 97.4 | 15.2 | 0.567 | 0.627 | 0.573 | 0 | 0.0 |
| Qwen/Qwen3-8B | 17 | 91.0 | 6.4 | 19.2 | 0.07 | 0.071 | 0.222 | 0 | 0.438 |
| Qwen/Qwen3-8B | 22 | 155.8 | 70.1 | 19.2 | 0.449 | 0.502 | 0.466 | 0 | 0.438 |
| Qwen/Qwen3-8B | 27 | 362.1 | 212.7 | 19.2 | 0.591 | 0.709 | 0.593 | 0 | 0.438 |

Jay (Qwen3-8B, block 17): ratio 0.116 (alpha 4) passed his format gate; 0.232 (alpha 8) failed it.

Accuracy covers only the smoke-test people, so it is noisy. Projected hours assume the smoke test's seconds per call.
```

## 9. Files on the `farhan` branch

| Path | Contents |
|---|---|
| `docs/psii_findings.md` | this file |
| `results/final_analysis_holdout-mentor-psii-v1/` | Jay's tables for the holdout (accuracy, paired contrasts, task-level contrasts) |
| `results/psii_check_holdout-mentor-psii-v1/smoke_report.md`, `.csv` | the holdout report in section 8 |
| `results/final_analysis_dev200-mentor-psii-v1/` | the development contrasts from section 3, copied from `logs/dev200_contrasts/` |
| `results/psii_check_dev200-mentor-psii-v1/smoke_report.md`, `.csv` | the development report in section 2 |

These are model- and task-level summaries only. `runs/`, per-person score files, PID lists and injection-check files hold participant data or IDs, so they stay on the cluster (section 7). `.gitignore` excludes `results/`, so these files were added with `git add -f`.
