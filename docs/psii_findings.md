# PSII on Twin-2K-500: findings

**Date:** 2026-11-06
**Status:** development cohort complete. Holdout running at the same settings, see [section 8](#8-holdout).
**Code:** `farhanishmam/slmPersona`, branch `pipeline/matrix-fix-reruns`, run at commit `8127259ac6adf508f15e0848012b789a7ebd6d7f`.
**Instructions followed:** `docs/psii_runbook.md` on the branch head.

## Summary

PSII did not beat its shuffled control for any of the four Qwen3 models on the 200 development people, and it lowered accuracy by 3.5 to 8.8 points compared with no injection. All 8 PSII runs failed Jay's format gate. The 8B and 4B Zero runs also failed it, on one slider question that has nothing to do with injection.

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
- **Contrast intervals:** those folders have none, so they were computed with the team's `scripts/v6_tables.py` (paired bootstrap, 10,000 replicates, seed 42). The output, including task-level contrasts, is in `logs/dev200_contrasts/`, outside `results/`.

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

**Status: running, no results yet.** This section will be replaced with the holdout results when the runs finish.

The development report advised against running the holdout at these settings and suggested testing lower settings on the development cohort first. After reading the report, the campaign owner asked for the holdout to go ahead, so it is running with no setting changed. No lower-setting test has been run.

- **People:** the other 1,858 people in `holdout_pids.txt`.
- **Tag:** `holdout-mentor-psii-v1`, for the same four models and three conditions.
- **Placement:** the same RTX PRO 4000 cards as in section 1.
- **Commands:** runbook section 4, with logs in `logs/holdout/`.
- **Started:** 11:36 MST on 2026-11-06.
- **Projection:** the development speeds give about 126 GPU-hours. The slowest run, 8B Shuffled, should take about 19 hours.

**If the settings change later:** runbook rule 3 says not to look at holdout results when choosing settings. Any later change to `coef` or `noise_std` should be chosen on the development cohort only, without using these holdout numbers.
