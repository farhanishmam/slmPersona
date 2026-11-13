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
