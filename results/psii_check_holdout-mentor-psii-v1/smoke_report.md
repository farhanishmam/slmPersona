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
