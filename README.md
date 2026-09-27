# slmPersona

## Baselines (empty + full persona)

### Main results

| Model | Empty persona | Full-text persona (95% CI) | Full − Empty (95% CI) | Full human-relative (95% CI) |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 56.8780% | 59.2294% [58.9283, 59.5293] | **+2.3514 pp** [+2.1989, +2.5014] | 72.4681% [71.9916, 72.9417] |
| Qwen3-1.7B | 60.1969% | 63.2170% [62.9300, 63.5059] | **+3.0201 pp** [+2.7173, +3.3160] | 77.3470% [76.9235, 77.7746] |
| Qwen3-4B | 66.0499% | 64.0670% [63.7528, 64.3801] | **−1.9828 pp** [−2.1971, −1.7657] | 78.3871% [77.9426, 78.8446] |
| Qwen3-8B | 65.3613% | 66.2109% [65.9130, 66.5074] | **+0.8496 pp** [+0.5822, +1.1196] | 81.0101% [80.5618, 81.4607] |
| Human retest | — | 81.7317% [81.4206, 82.0320] | — | 100% |

Full-text persona conditioning improved aggregate accuracy for Qwen3-0.6B,
1.7B, and 8B, but reduced accuracy for Qwen3-4B. The participant-level paired
bootstrap 95% CI for the Full − Empty effect excluded zero for all four models.

### Largest task-level persona effects

| Model | Largest positive effect | Δ (95% CI) | Largest negative effect | Δ (95% CI) |
|---|---|---:|---|---:|
| Qwen3-0.6B | Sunk cost | **+28.423 pp** [+26.446, +30.367] | False consensus | **−7.895 pp** [−8.288, −7.496] |
| Qwen3-1.7B | WTA/WTP | **+39.018 pp** [+36.745, +41.248] | False consensus | **−9.985 pp** [−10.465, −9.493] |
| Qwen3-4B | Allais | **+10.155 pp** [+7.094, +13.217] | Less is more | **−30.644 pp** [−31.346, −29.938] |
| Qwen3-8B | Allais | **+19.388 pp** [+16.424, +22.255] | Dominator neglect | **−13.120 pp** [−15.890, −10.350] |

Persona effects were highly task- and model-dependent, including large
cross-model sign reversals. Task-level intervals are pointwise participant
bootstrap 95% CIs and are not corrected for multiple comparisons.

### Evaluation setup

| Item | Setting |
|---|---|
| Dataset | Twin-2K-500 |
| Participants | 2,058 |
| Evaluation tasks | 17 |
| Models | Qwen3-0.6B, 1.7B, 4B, 8B |
| Empty condition | Zero-shot with no persona text |
| Full-text condition | `wave1_3_persona_text` |
| Held-out target | Waves 1–3 answers to Wave-4 questions |
| Human benchmark | Wave-4 retest vs. Waves 1–3 answers |
| Random baseline | 59.1743% |
| Human accuracy | 81.7317% |
| Decoding | Temperature 0, thinking disabled |
| Aggregation | Equal mean across 17 tasks per participant |
| Bootstrap | Participant-level, 10,000 replicates, seed 42 |
| Scorer | `corrected_official_anchor_pooling_parser_v6` |

### Detailed results

- [Full-text bootstrap confidence intervals](results/final_analysis/full_text_persona_bootstrap_ci_v6.csv)
- [Paired Full − Empty bootstrap](results/final_analysis/full_minus_empty_paired_bootstrap.csv)
- [Task-level Full − Empty effects](results/final_analysis/task_level_full_vs_empty_long.csv)
- [Task-level paired bootstrap confidence intervals](results/final_analysis/task_level_paired_bootstrap_ci.csv)
