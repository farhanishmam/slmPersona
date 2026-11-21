# Personal LoRA results: Qwen3-4B and Qwen3-8B

Report date: **November 18, 2026**. Campaign: `lora-final-paper-holdout-n200-001`.

This report covers only the completed **4B and 8B** results: **400 personal adapters and 75,600 generated and graded responses**, evaluated on the same 200 participants. It is a focused extract of the completed study, not a new experiment or a change to the original analysis plan.

**Main finding:** 8B shows an own-adapter advantage over the registered stranger adapter, but no demonstrated improvement over the unadapted base. At 4B, own adapters reduce average benchmark performance relative to base, while the identity-matching effect remains uncertain.

## Study design

Each participant has one personal adapter per model, trained on permitted support responses. Benchmark question IDs were excluded from support training and validation. The evaluation cohort excludes the paper's development participants and all recorded LoRA tuning participants. It is a 200-person subset of the paper holdout, not the full 1,858-person holdout or the entire Twin2K dataset.

| Condition | Saved label | Meaning |
| --- | --- | --- |
| Base | `empty` | Unadapted model without a personal adapter or profile |
| Own adapter | `personal` | Model using the evaluated person's adapter |
| Stranger adapter | `shuffled` | Model using another person's adapter, scored against the evaluated person's answers |

The same frozen stranger assignment is used for both models. Each condition has 200 people × 63 requests = 12,600 responses, or 37,800 per model. A response may contain multiple scored fields.

Generation uses **greedy decoding with thinking disabled** and the frozen v6 per-question token budgets. The unchanged grader targets Wave 1–3 answers; Wave 4 supplies the human retest reference. Scores average fields within tasks, then give equal weight to each of 17 tasks and each participant. They are **composite scores on a 0–100 scale**, not simply percentages of the 63 responses that exactly match.

The registered primary contrast is **own − stranger**, measuring identity matching. The secondary contrast is **own − base**, measuring overall adaptation benefit. “Registered” means recorded in the project's frozen protocol before final results, not external registry registration.

## Frozen training settings

Recipes were selected using independent development participants before final benchmark scoring. Final-cohort support losses did not select settings or checkpoints.

| Setting | Qwen3-4B | Qwen3-8B |
| --- | --- | --- |
| Epochs | 3 | 3 |
| Learning rate | `4e-4` | `4e-4` |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 | 8 / 16 / 0.05 |
| Target modules | `q_proj`, `v_proj` | `q_proj`, `v_proj` |
| Batch size / gradient accumulation | 1 / 8 | 1 / 8 |
| Maximum sequence length | 8,192 | 8,192 |
| Precision | bf16 LoRA, not QLoRA | bf16 LoRA, not QLoRA |
| Training seed | 42 | 42 |
| Model revision | `1cfa9a7208912126459214e8b04321603b3df60c` | `b968826d9c46dd6066d109eabc6255188de91218` |

## Registered results

Higher scores are better. Differences are **percentage points (pp)**. The registered intervals use 10,000 paired participant-bootstrap replicates with seed 42 and no multiplicity adjustment.

| Model | Base | Own adapter | Stranger adapter |
| --- | --- | --- | --- |
| Qwen3-4B | 65.51 | 64.36 | 63.72 |
| Qwen3-8B | 65.23 | 64.67 | 62.97 |

| Model | Comparison | Role | Difference, pp | Pointwise 95% CI |
| --- | --- | --- | --- | --- |
| Qwen3-4B | Own − stranger | Primary: identity matching | +0.63 | [−0.47, +1.73] |
| Qwen3-4B | Own − base | Secondary: overall adaptation benefit | −1.15 | [−2.18, −0.11] |
| Qwen3-8B | Own − stranger | Primary: identity matching | +1.71 | [+0.63, +2.75] |
| Qwen3-8B | Own − base | Secondary: overall adaptation benefit | −0.55 | [−1.67, +0.59] |

### Qwen3-4B interpretation

Own adapters lower average benchmark performance by 1.15 pp relative to base. Own adapters score 0.63 pp above stranger adapters, but the interval crosses zero. The experiment does not establish an identity advantage at this model size, nor does it establish that no personal information was learned.

Training and evaluation completed successfully. The negative own-versus-base result is a measured performance outcome, not a failed run. Overfitting, objective mismatch and loss of useful base-model behavior remain possible explanations that these scores alone cannot distinguish.

### Qwen3-8B interpretation

Own adapters outperform stranger adapters by 1.71 pp, and the registered interval excludes zero. This supports identity-aligned behavioral information under the tested configuration. However, own adapters do not demonstrate an improvement over base; the own-minus-base interval includes both modest harm and modest benefit.

The observed ordering is **base 65.23 > own 64.67 > stranger 62.97**. Correct adapter matching avoids much of the loss associated with using the stranger adapter. It does not demonstrate a more accurate predictor than the unadapted model. An interval crossing zero does not establish equivalence to base.

## Adaptation decomposition — post hoc

The algebraic decomposition is **own − base = (own − stranger) + (stranger − base)**. Stranger − base describes the registered mismatched-adapter control; it is not a claim about every possible adapter or proof of a unique causal mechanism.

| Model | Own − stranger | Stranger − base [95% CI] | Own − base |
| --- | --- | --- | --- |
| Qwen3-4B | +0.63 | −1.79 [−2.85, −0.75] | −1.15 |
| Qwen3-8B | +1.71 | −2.26 [−3.35, −1.17] | −0.55 |

At both sizes, the stranger condition scores below base. The 8B identity advantage can coexist with no demonstrated own-versus-base improvement.

## Direct 8B versus 4B comparisons — post hoc

All comparisons pair the same participants. The identity-effect comparison uses the supplementary 100,000-draw bootstrap; the three condition-score comparisons use the saved 10,000-draw cross-model analysis.

| Comparison | 8B − 4B, pp | Pointwise 95% CI |
| --- | --- | --- |
| Identity effect: difference in own − stranger | +1.07 | [−0.12, +2.27] |
| Base score | −0.28 | [−0.77, +0.20] |
| Own-adapter score | +0.32 | [−0.84, +1.49] |
| Stranger-adapter score | −0.76 | [−1.83, +0.30] |

None of these intervals excludes zero. Therefore, the positive identity result at 8B and uncertain result at 4B do **not** establish that 8B's identity effect is larger than 4B's. The estimates do not establish equivalence either. Different inference hardware also limits a parameter-count-only interpretation.

## Participant-level findings — post hoc

| Measure | Qwen3-4B | Qwen3-8B |
| --- | --- | --- |
| Own beats stranger | 108/200 (54%) | 124/200 (62%) |
| Own loses to stranger | 92/200 (46%) | 76/200 (38%) |
| Own ties stranger | 0 | 0 |
| Median own − stranger | +0.95 pp | +1.19 pp |
| Standard deviation of own − stranger | 8.06 pp | 7.62 pp |
| 10%-per-tail trimmed mean, own − stranger | +0.55 pp | +1.77 pp |
| Own beats base | 96/200 (48%) | 97/200 (48.5%) |
| Own loses to base | 104/200 (52%) | 103/200 (51.5%) |

The 8B mean advantage is not explained solely by extreme participant outcomes: trimming both tails leaves a similar estimate. However, individual effects are heterogeneous, and own adapters improve on base for fewer than half the participants at either model size.

## Task-level identity effects — post hoc

These are descriptive own-minus-stranger task means in percentage points. All 17 tasks are retained.

| Task | Qwen3-4B | Qwen3-8B |
| --- | --- | --- |
| Absolute vs relative savings | −1.50 | +2.00 |
| Allais | +2.00 | +3.00 |
| Anchoring | +0.11 | −0.19 |
| Base rate | −1.55 | +0.10 |
| Conjunction | −1.10 | +1.17 |
| Dominator neglect | +3.00 | +9.00 |
| False consensus | +2.30 | +1.02 |
| Framing | +2.50 | −0.60 |
| Less is more | +0.99 | +1.18 |
| Myside bias | +0.30 | 0.00 |
| Omission bias | +2.00 | +4.50 |
| Outcome bias | +1.00 | +2.00 |
| Pricing | +1.69 | +2.15 |
| Probability matching | −0.05 | 0.00 |
| Risk-benefit nonseparability | +0.10 | +0.15 |
| Sunk cost | −1.13 | +1.52 |
| WTA/WTP | +0.11 | +2.00 |

At 4B, 12 of 17 task means are positive; at 8B, 13 are positive, two approximately zero and two negative. A positive task mean alone is not evidence of a statistically established task-specific effect.

Every individual 8B task's supplementary pointwise 95% interval includes zero. Nevertheless, all 17 leave-one-task-out overall 8B identity estimates remain positive, ranging from +1.25 to +1.85 pp, with pointwise intervals above zero. Removing the largest contributor, Dominator neglect, leaves **+1.25 pp [+0.28, +2.22]** in the 100,000-draw analysis. This supports robustness to omitting one task, not uniform identity recovery across all tasks.

The [full task table](../outputs/lora-cross-model-analysis-001/tables/task_effects.csv) contains the saved task-level intervals and all condition means. It also retains the wider campaign's results for provenance.

## Multiplicity sensitivity — post hoc

This document displays two models, but the original study tested four model sizes. The supplementary corrections retain the **original four-primary-comparison family**; narrowing the report does not justify recalculating a more favorable two-model correction.

| Model | Bonferroni 98.75% interval, 100,000 draws | Stored Holm-adjusted bootstrap-tail value |
| --- | --- | --- |
| Qwen3-4B | [−0.80, +2.06] | 0.5184 |
| Qwen3-8B | [+0.36, +3.05] | 0.0064 |

The 8B identity result remains positive in the Bonferroni sensitivity analysis. The Holm column is the existing approximate calculation based on ordinary bootstrap tail proportions, followed by Holm adjustment; it is not an exact randomization test. Both analyses were added after the final results were observed. Neither replaces the registered intervals or accounts for all exploratory analyses, alternative training seeds or alternative stranger assignments.

## Population and human references — post hoc

For these same 200 people, the population lookup reference scores **75.17 [74.25, 76.06]**, and human retest scores **82.03 [81.07, 83.00]**.

| Model | Condition | Score | Difference from lookup [95% CI] |
| --- | --- | --- | --- |
| Qwen3-4B | Base | 65.51 | −9.66 [−10.82, −8.47] |
| Qwen3-4B | Own | 64.36 | −10.81 [−11.84, −9.74] |
| Qwen3-4B | Stranger | 63.72 | −11.45 [−12.53, −10.37] |
| Qwen3-8B | Base | 65.23 | −9.94 [−11.09, −8.76] |
| Qwen3-8B | Own | 64.67 | −10.50 [−11.63, −9.32] |
| Qwen3-8B | Stranger | 62.97 | −12.20 [−13.39, −11.01] |

The lookup uses binary modes and numeric/ordinal medians derived from 1,108 other participants' benchmark answers, conditional on question metadata when sufficient examples exist. That information budget differs from LoRA's permitted support training, so this is a contextual reference, not an equal-supervision comparison. It is not a mathematical performance floor, and human retest is not a mathematical ceiling.

The human-retest gap is 17.67 pp for 4B own adapters and 17.36 pp for 8B own adapters. Identity matching and overall predictive quality should therefore be reported separately.

## Hardware and data integrity

4B used the A100 40GB setup. For 8B, 155 adapters were trained on A100 40GB and 45 on A100 80GB; all three 8B generation conditions used A100 80GB. The recorded migration preserved the frozen scientific settings. Hardware assignment was not randomized.

The stranger permutation uses each adapter once in each adapter condition, so own and stranger share the same marginal training-hardware mixture. This does not establish hardware equivalence or rule out interactions. The supplementary 40GB-own/40GB-stranger subgroup contains 118 participants and gives **+1.13 pp [−0.23, +2.47]** for identity matching. It is distinct from the group of all 155 people whose own adapters were trained on 40GB, which includes donors trained on either GPU.

Each condition contains the same 200 participants, identical human reference scores and 18,792 scored fields. Saved metadata reports no duplicate replies or replies outside the registered question set. Invalid question objects and missing output fields are:

| Model | Base | Own adapter | Stranger adapter |
| --- | --- | --- | --- |
| Qwen3-4B | 0 | 0 | 1 |
| Qwen3-8B | 0 | 2 | 2 |

The 4B invalid record is an empty slider reply in the stranger condition. The 8B records are comma-formatted anchoring estimates rejected by the frozen parser. Original zero-credit handling was retained.

For the 196 people with no missing fields in either 8B adapter condition, the descriptive identity mean is +1.68 pp. A conservative bound on the absolute overall change from correcting all four recorded missing fields is 0.12 pp. These recorded failures cannot explain the observed 1.71 pp difference. This check does not bound undetected valid-but-wrong answers, and no parser correction was applied.

The previous supplementary audit verified 39 exported scoring-file hashes and reproduced the original contrasts exactly. This focused report uses the saved analyses; it does not rerun training, generation or grading.

## Research interpretation and limitations

The 8B result supports identity-aligned behavioral information in the adapted weights under this protocol. It does not demonstrate unique-person identification, complete identity reconstruction, prospective future-wave prediction, or controllable adapter composition. The result can reflect personal or subgroup traits without recovering a whole identity.

The independent support-loss diagnostic has no completed results in the reviewed local artifacts. It was designed after an earlier benchmark result and includes a 0.01 training-loss reproduction tolerance. It is a post hoc diagnostic of support learning and transfer, not an original registered benchmark endpoint. Its absence does not erase the observed 8B behavioral contrast.

Important limits and deviations are:

- **Cohort:** 200 held-out people rather than the entire paper holdout. The independent statistical unit is the participant, not each generated response.
- **Supervision:** personal-response LoRA extends the original zero-shot Twin2K design. Benchmark question IDs are excluded, but that alone does not prove the absence of semantically related support questions.
- **Recipe:** findings apply to the selected rank, modules, learning rate, epochs and model revisions. Development selection does not establish globally optimal hyperparameters.
- **Replication:** one training seed and one stranger assignment. Participant bootstrap intervals do not measure variation across retraining or stranger maps. Donor reuse links rows, which the ordinary participant bootstrap does not explicitly model.
- **Analysis:** the own-minus-stranger and own-minus-base contrasts are registered; direct size comparisons, decomposition, task/participant diagnostics, multiplicity adjustment and baseline comparisons are post hoc. Confidence intervals crossing zero are not equivalence tests.
- **Hardware:** mixed 8B training hardware and different inference hardware across sizes are disclosed, not assumed interchangeable.
- **Scoring:** the team's unchanged v6 per-question composite grader and Wave 1–3 targets are used. Human retest is an empirical reference.

Relative to the Toubia/Twin-2K protocol, the principal deviations are supervised personal adaptation, the restricted cohort, matched regenerated controls, the frozen v6 elicitation/scoring implementation, one training seed, and the documented hardware migration.

Suggested manuscript wording:

> On a frozen 200-participant cohort, Qwen3-8B personal LoRA showed an own-versus-stranger advantage of 1.71 percentage points (95% participant-bootstrap CI: 0.63–2.75), while the corresponding 4B estimate was uncertain (0.63; −0.47–1.73). Own-adapter performance fell below base at 4B (−1.15; −2.18 to −0.11), and no overall improvement over base was demonstrated at 8B (−0.55; −1.67–0.59). A direct exploratory comparison did not establish a difference between the two identity effects. These results distinguish identity-sensitive behavior in adapted weights from improved overall behavioral prediction.

Useful follow-ups are support-loss diagnostics, additional fixed stranger assignments, and confirmation across new training seeds and an independent evaluation cohort. Any new hyperparameter selection should use development data rather than these observed final outcomes.

## Source files

- [Final campaign summary](../outputs/lora-final-analysis-20261115/final_summary.json)
- [Frozen campaign protocol](../outputs/lora-final-analysis-20261115/final_protocol.json)
- [Participant-level supplementary analysis](../outputs/lora-final-analysis-20261115/participant_secondary_analysis.json)
- [Supplementary analysis script](../outputs/lora-final-analysis-20261115/participant_secondary_analysis.py)
- [Cross-model analysis summary](../outputs/lora-cross-model-analysis-001/summary.json)
- [Cross-model post hoc plan](../outputs/lora-cross-model-analysis-001/protocol.json)
- [Full condition scores](../outputs/lora-cross-model-analysis-001/tables/condition_scores.csv)
- [Full task effects](../outputs/lora-cross-model-analysis-001/tables/task_effects.csv)
- [Population reference protocol](../outputs/population-baseline-001/protocol.json)
- [Hardware migration documentation](LORA_A10080_MIGRATION.md)
- [Full campaign report](LORA_RESULTS_COMPREHENSIVE.md)

Source artifacts retain the complete campaign for provenance; this report presents only 4B and 8B. Original experiment files and the full report remain unchanged.
