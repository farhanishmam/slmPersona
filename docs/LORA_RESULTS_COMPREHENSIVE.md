# Personal LoRA: consolidated results for Qwen3 0.6B, 1.7B, 4B and 8B

Report date: **November 16, 2026**. Final campaign: `lora-final-paper-holdout-n200-001`.
Campaign completed **November 15, 2026 at 12:18 AM America/New_York** (05:18 UTC).

This report consolidates the completed four-model LoRA experiment, the participant-level supplementary analysis, and the saved cross-model analysis. It covers **800 personal adapters and 151,200 generated and graded responses**. Earlier reports and original experiment artifacts are preserved.

The main result is a modest identity-matching advantage at 8B: the correct person's adapter outperforms the registered stranger adapter by **1.71 percentage points**. This does **not** establish improved prediction over the unadapted base. At 0.6B, own and stranger adapters both improve performance by similar amounts. At 1.7B and 4B, the selected LoRA recipes reduce average benchmark performance relative to base.

All scores below are composite benchmark scores on a 0–100 scale. Differences are **percentage points (pp)**. Confidence intervals are pointwise 95% intervals unless explicitly labeled otherwise. A confidence interval crossing zero does not establish absence of an effect or equivalence.

## 1. Study design and scope

- **Participants:** the same frozen 200 people across all four models. This is a subset of the paper's 1,858-person holdout, not the entire Twin2K dataset.
- **Selection:** Jay's 200 development participants and all 84 recorded LoRA tuning participants were excluded. Their union contains 278 people, leaving 1,780 eligible participants. The campaign selected 200 reproducibly by the frozen hash-ranking rule.
- **Development:** 20 independent participants × four model sizes × three candidate settings = 240 development fits. Recipes were selected by mean development validation loss before final benchmark scoring.
- **Final training:** one personal adapter per participant per model, using permitted support responses. Benchmark question IDs were excluded from support training and validation. Final-person support losses did not select hyperparameters or checkpoints.
- **Generation:** greedy decoding, thinking disabled, frozen v6 per-question token budgets. There are 63 requests per participant, 12,600 per condition, and 37,800 per model. A response can contain multiple scored fields.
- **Scoring:** unchanged v6 grader. Fields are averaged within tasks, 17 tasks are equally weighted within each person, and people are equally weighted. This mixes exact-agreement and normalized-distance scoring; it is not the fraction of 63 responses that exactly match.
- **Targets:** Wave 1–3 answers are the target behavior. Wave 4 answers supply the human retest benchmark. The experiment does not demonstrate prospective prediction of a future wave.
- **Inference:** the participant is the resampling unit, so the main sample size is 200, not 151,200. One training seed and one frozen stranger derangement were used throughout.

“Registered” here means recorded in the project's frozen campaign protocol before final results. It does not imply registration in an external registry.

| Condition | Saved name | Meaning |
| --- | --- | --- |
| Base | `empty` | Unadapted model without a personal adapter or profile |
| Own adapter | `personal` | The evaluated person's adapter |
| Stranger adapter | `shuffled` | A different person's adapter, still scored against the evaluated person's targets |

**Primary contrast:** own − stranger, testing correct-person matching.  
**Secondary contrast:** own − base, testing overall adaptation benefit.

These are distinct questions. An identity advantage can coexist with no improvement over base.

## 2. Frozen training settings

| Model | Epochs | Learning rate |
| --- | --- | --- |
| 0.6B | 3 | 2e-4 |
| 1.7B | 3 | 4e-4 |
| 4B | 3 | 4e-4 |
| 8B | 3 | 4e-4 |

| Setting | Value |
| --- | --- |
| Method | bf16 personal LoRA; not quantized QLoRA |
| Rank / alpha / dropout | 8 / 16 / 0.05 |
| Target modules | `q_proj`, `v_proj` |
| Batch size / gradient accumulation | 1 / 8 |
| Maximum sequence length | 8,192 tokens |
| Training seed | 42 |
| Precision | bfloat16 |
| Generation | greedy, no thinking, frozen v6 per-question token budgets |

| Model | Frozen model revision |
| --- | --- |
| 0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` |
| 1.7B | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| 4B | `1cfa9a7208912126459214e8b04321603b3df60c` |
| 8B | `b968826d9c46dd6066d109eabc6255188de91218` |

The learning-rate difference and the 8B hardware migration limit causal claims about model size. These are comparisons of the selected configurations, not a controlled parameter-count-only experiment.

## 3. Registered benchmark results

| Model | Base | Own | Stranger | Own − stranger [95% CI] | Own − base [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 0.6B | 57.17 | 60.62 | 60.47 | +0.15 [−0.47, +0.76] | +3.45 [+2.79, +4.10] |
| 1.7B | 61.42 | 59.99 | 59.09 | +0.90 [−0.09, +1.89] | −1.44 [−2.52, −0.37] |
| 4B | 65.51 | 64.36 | 63.72 | +0.63 [−0.47, +1.73] | −1.15 [−2.18, −0.11] |
| 8B | 65.23 | 64.67 | 62.97 | +1.71 [+0.63, +2.75] | −0.55 [−1.67, +0.59] |

The original intervals use **10,000 paired participant-bootstrap replicates, seed 42, without multiplicity adjustment**. All 12 means and eight reported comparisons were reproduced from the saved participant tables.

![Registered paired comparisons](../outputs/lora-final-analysis-20261115/lora_contrasts.png)

[Download the figure as PDF](../outputs/lora-final-analysis-20261115/lora_contrasts.pdf).

## 4. Interpretation by model

### Qwen3-0.6B

Own adapters improve on base by 3.45 pp, but stranger adapters improve by 3.29 pp. The own-versus-stranger difference is small and uncertain. This pattern is compatible with broadly transferable adaptation, response conventions, or population-level calibration; it does not identify the mechanism. Improvement over base alone is insufficient evidence of identity recovery.

The saved task analysis attributes much of the adaptation gain to Sunk cost: its base score is about 32.3 and both adapter conditions score about 70. Removing that task reduces the stranger-minus-base mean from 3.29 to about 1.12 pp. This is a post hoc diagnostic, not a reason to change the benchmark.

### Qwen3-1.7B

Own adapters reduce the score by 1.44 pp relative to base. Own − stranger is +0.90 pp, with an interval crossing zero. Training completed successfully; the result is a downstream performance decrease, not an execution failure. Overfitting, objective mismatch and loss of useful base behavior remain hypotheses rather than established explanations.

### Qwen3-4B

Own adapters reduce the score by 1.15 pp relative to base. The identity estimate is +0.63 pp and remains uncertain. The 4B base has the highest observed score among the 12 model-condition combinations, 65.51; that descriptive ranking is not itself proof of superiority over every alternative.

### Qwen3-8B

Own − stranger is +1.71 pp, with the original interval entirely above zero. This supports identity-aligned behavioral information under the tested recipe. Own − base is −0.55 pp [−1.67, +0.59], so neither overall improvement nor equivalence to base is established.

The ordering is **base 65.23 > own 64.67 > stranger 62.97**. Correct matching avoids much of the loss associated with the stranger adapter; it does not demonstrate a better predictor than base. The same-cohort human retest score is 82.03, about 17.36 points above 8B own-adapter performance.

## 5. Decomposition of adaptation effects — post hoc

The identity is algebraic: **own − base = (own − stranger) + (stranger − base)**. Stranger − base is the observed effect of the registered mismatched-adapter control. Calling it a “generic” component is shorthand; it does not establish what every possible adapter would do or isolate a unique causal mechanism.

| Model | Own − stranger | Stranger − base [95% CI] | Own − base |
| --- | --- | --- | --- |
| 0.6B | +0.15 | +3.29 [+2.70, +3.91] | +3.45 |
| 1.7B | +0.90 | −2.33 [−3.46, −1.19] | −1.44 |
| 4B | +0.63 | −1.79 [−2.85, −0.75] | −1.15 |
| 8B | +1.71 | −2.26 [−3.35, −1.17] | −0.55 |

## 6. Multiplicity sensitivity analyses — post hoc

The registered results remain the unadjusted intervals above. Two saved supplementary approaches address the four primary model comparisons.

| Model | 98.75% Bonferroni interval, 100,000 draws | Stored Holm-adjusted bootstrap-tail value |
| --- | --- | --- |
| 0.6B | [−0.64, +0.95] | 0.6256 |
| 1.7B | [−0.36, +2.16] | 0.2226 |
| 4B | [−0.80, +2.06] | 0.5184 |
| 8B | [+0.36, +3.05] | 0.0064 |

The 8B identity interval remains positive under the Bonferroni sensitivity check: **[+0.36, +3.05] pp**. The stored Holm calculation uses 10,000 ordinary bootstrap replicates and twice the smaller proportion of draws on either side of zero, followed by Holm adjustment. Its 8B value is 0.0064. Treat this as the recorded approximate sensitivity calculation, not an exact randomization test or a newly registered analysis.

Neither method accounts for every exploratory contrast in this report, training-seed variation, or uncertainty from choosing a different stranger map. More bootstrap draws improve Monte Carlo precision; they do not add participants or training replications.

## 7. Participant-level behavior — post hoc

| Model | Own beats stranger | Own ties stranger | Own loses to stranger | Own beats base |
| --- | --- | --- | --- | --- |
| 0.6B | 106 | 0 | 94 | 154 |
| 1.7B | 109 | 0 | 91 | 81 |
| 4B | 108 | 0 | 92 | 96 |
| 8B | 124 | 0 | 76 | 97 |

For 8B, 124/200 participants (62%) score better with their own adapter than with the registered stranger adapter. The median identity advantage is 1.19 pp, the participant-difference standard deviation is 7.62 pp, and the symmetric 10%-per-tail trimmed mean is 1.77 pp. The average effect is therefore not explained solely by extreme tails, but individual outcomes remain heterogeneous. Only 97/200 people improve with own adapters relative to base.

Across the six model pairs, the stored Pearson correlations of participant effects span the following ranges:

| Measure | Range of Pearson r across model pairs |
| --- | --- |
| Own − stranger | 0.21 to 0.42 |
| Own − base | 0.09 to 0.43 |
| Stranger − base | 0.14 to 0.50 |
| Base score | 0.14 to 0.85 |

These correlations are descriptive. Shared recipients, base scores and donor assignments can contribute to cross-model consistency. They do not establish a stable individual personalization trait, and shared donor-map effects need not cancel in model-size differences.

## 8. Task-level identity effects — post hoc

The table reports own − stranger in task-score percentage points. It uses all 17 tasks, without selecting tasks to improve the headline result. The final column is the supplementary 8B 100,000-draw pointwise interval.

| Task | 0.6B | 1.7B | 4B | 8B | 8B 95% CI |
| --- | --- | --- | --- | --- | --- |
| Absolute vs relative savings | −2.50 | −5.50 | −1.50 | +2.00 | [−3.50, +7.50] |
| Allais | +0.00 | +4.50 | +2.00 | +3.00 | [−4.00, +10.00] |
| Anchoring | +0.39 | +0.58 | +0.11 | −0.19 | [−2.39, +2.00] |
| Base rate | −0.15 | +1.52 | −1.55 | +0.10 | [−2.17, +2.38] |
| Conjunction | −0.90 | +2.13 | −1.10 | +1.17 | [−0.77, +3.13] |
| Dominator neglect | +0.00 | +1.00 | +3.00 | +9.00 | [−0.50, +18.50] |
| False consensus | +1.95 | +0.52 | +2.30 | +1.02 | [−1.26, +3.30] |
| Framing | +0.20 | +1.40 | +2.50 | −0.60 | [−3.30, +2.10] |
| Less is more | +0.06 | +0.23 | +0.99 | +1.18 | [−0.46, +2.82] |
| Myside bias | +2.10 | +0.80 | +0.30 | +0.00 | [−0.30, +0.30] |
| Omission bias | +0.83 | +2.33 | +2.00 | +4.50 | [−1.83, +10.83] |
| Outcome bias | +0.08 | −0.08 | +1.00 | +2.00 | [−1.67, +5.83] |
| Pricing | +1.46 | +0.79 | +1.69 | +2.15 | [−0.76, +5.09] |
| Probability matching | +0.15 | +0.30 | −0.05 | +0.00 | [+0.00, +0.00] |
| Risk-benefit nonseparability | +0.04 | +1.04 | +0.10 | +0.15 | [−1.00, +1.30] |
| Sunk cost | +0.00 | −0.05 | −1.13 | +1.52 | [−0.93, +3.95] |
| WTA/WTP | −1.11 | +3.72 | +0.11 | +2.00 | [−0.56, +4.61] |

At 8B, 13 task means are positive, two are approximately zero, and two are negative. Every individual 8B task interval includes zero; no task-specific effect is established by these pointwise intervals. The largest contributors are Dominator neglect (+9.00 task pp, contributing +0.53 overall pp), Omission bias (+4.50; +0.26 overall pp), and Allais (+3.00; +0.18 overall pp).

All 17 supplementary leave-one-task-out identity means remain positive, ranging from +1.25 to +1.85 pp. All of their 100,000-draw pointwise intervals remain above zero. Removing Dominator neglect gives **+1.25 pp [+0.28, +2.22]**. This supports robustness to dropping one task; it does not establish uniform identity recovery across tasks or remove task-selection uncertainty.

All condition means and all three task contrasts, with the saved 10,000-draw intervals, are available in the [full task table](../outputs/lora-cross-model-analysis-001/tables/task_effects.csv). Small differences between 10,000- and 100,000-draw interval endpoints are Monte Carlo differences, not different model outputs.

## 9. Cross-model comparisons — post hoc

These are paired comparisons on the same people. The following direct identity-effect differences use the supplementary 100,000-draw analysis.

| Comparison of own − stranger effects | Difference, pp | 95% CI |
| --- | --- | --- |
| 8B − 0.6B | +1.55 | [+0.46, +2.66] |
| 8B − 1.7B | +0.81 | [−0.45, +2.07] |
| 8B − 4B | +1.07 | [−0.12, +2.27] |

The evidence supports a difference between the tested 8B and 0.6B configurations at this exploratory interval level. It does not establish that 8B exceeds 1.7B or 4B. Significance for one model and an interval crossing zero for another do not, by themselves, establish a model difference.

| Quantity | 8B − 0.6B [95% CI] | Slope per 10× parameters [95% CI] | Equal-weight four-model mean [95% CI] |
| --- | --- | --- | --- |
| Own − stranger | +1.55 [+0.45, +2.65] | +1.15 [+0.20, +2.11] | +0.85 [+0.19, +1.51] |
| Stranger − base | −5.55 [−6.73, −4.39] | −4.55 [−5.57, −3.55] | −0.77 [−1.47, −0.08] |
| Own − base | −4.00 [−5.20, −2.79] | −3.40 [−4.40, −2.39] | +0.08 [−0.58, +0.73] |
| Base score | +8.05 [+6.80, +9.31] | +7.72 [+6.50, +8.93] | 62.33 [61.62, 63.06] |

This trend table comes from the separate saved 10,000-draw cross-model analysis. The last cell of the base-score row is an average score on the 0–100 scale; other means are differences in percentage points. Its slope is OLS on log10 nominal model size. The positive identity slope is exploratory and does not establish a scaling law: there are only four configurations, the pattern is not monotonic, 0.6B uses a different learning rate, and 8B uses different inference hardware.

The unadapted base increases from 0.6B to 1.7B by 4.25 pp [3.48, 5.02], and from 1.7B to 4B by 4.09 pp [2.96, 5.23]. The 8B − 4B base difference is −0.28 pp [−0.77, +0.20], which does not establish either superiority or equivalence.

## 10. Population lookup and human retest references — post hoc

The same-cohort population lookup reference scores **75.17 [74.25, 76.06]**. Human retest scores **82.03 [81.07, 83.00]**. Human retest is an empirical reference, not a mathematical ceiling; the lookup score is not a mathematical floor.

The lookup uses benchmark responses from 1,108 other training participants. It uses modes for binary answers and medians for numeric/ordinal answers, with question-specific matching and a fallback. It is therefore not accurately described as “most common answer” for every field. It has benchmark-response supervision that the LoRA support-training design withheld, so it is a useful reference with a different information budget, not an equal-supervision competitor.

| Model | Condition | Score | Difference from lookup [95% CI] | Score / human retest |
| --- | --- | --- | --- | --- |
| 0.6B | Base | 57.17 | −18.00 [−19.45, −16.52] | 69.7% |
| 0.6B | Own | 60.62 | −14.55 [−16.01, −13.08] | 73.9% |
| 0.6B | Stranger | 60.47 | −14.70 [−16.10, −13.29] | 73.7% |
| 1.7B | Base | 61.42 | −13.75 [−15.14, −12.35] | 74.9% |
| 1.7B | Own | 59.99 | −15.18 [−16.50, −13.86] | 73.1% |
| 1.7B | Stranger | 59.09 | −16.08 [−17.33, −14.80] | 72.0% |
| 4B | Base | 65.51 | −9.66 [−10.82, −8.47] | 79.9% |
| 4B | Own | 64.36 | −10.81 [−11.84, −9.74] | 78.5% |
| 4B | Stranger | 63.72 | −11.45 [−12.53, −10.37] | 77.7% |
| 8B | Base | 65.23 | −9.94 [−11.09, −8.76] | 79.5% |
| 8B | Own | 64.67 | −10.50 [−11.63, −9.32] | 78.8% |
| 8B | Stranger | 62.97 | −12.20 [−13.39, −11.01] | 76.8% |

All 12 observed LoRA/base configurations score below this lookup reference, with the saved paired intervals below zero. A strong population-level predictor can score well without identifying a person. This reinforces the need to report absolute prediction quality and own-versus-stranger identity effects separately.

## 11. Coverage, parsing and artifact checks

- All 12 conditions contain exactly the same 200 participant IDs and identical per-person human reference scores.
- Each participant contributes all 17 tasks. There are 18,792 scored fields per condition. The 19,192 expected output fields include 400 anchor-comparison fields that the frozen scoring protocol does not score; these are not 400 lost responses.
- Saved metadata reports no duplicate replies or replies outside the registered participant-question set.
- The supplementary audit verified 39 exported scoring-file contents against their completion-record hashes and exactly reproduced the eight registered contrasts and intervals. It did not independently re-read and regrade all raw generated responses.
- This report compilation changes no training settings, generated responses, parser, grader, or original result files.

| Model | Invalid question objects: base / own / stranger | Missing output fields: base / own / stranger |
| --- | --- | --- |
| 0.6B | 0 / 0 / 0 | 0 / 0 / 0 |
| 1.7B | 0 / 1 / 1 | 0 / 1 / 1 |
| 4B | 0 / 0 / 1 | 0 / 0 / 1 |
| 8B | 0 / 2 / 2 | 0 / 2 / 2 |

The saved invalid-record analysis identifies truncated anchoring estimates at 1.7B, one empty slider reply in the 4B stranger condition, and two comma-formatted anchoring estimates in each 8B adapter condition. Frozen parsing and zero-credit handling were retained.

Among the 196 people without missing fields in either 8B adapter condition, the descriptive identity mean is +1.68 pp. A conservative upper bound on the absolute change from correcting all four recorded missing fields is 0.12 overall pp, much smaller than the observed 1.71 pp. This does not bound undetected valid-but-wrong answers, and no corrections were applied to the primary scores.

## 12. Hardware migration and sensitivity — post hoc

The first 155 8B adapters were trained on A100 40GB and the final 45 on A100 80GB. All three 8B generation conditions ran on A100 80GB. The migration preserved the frozen scientific settings and recorded provenance.

Because the stranger assignment is a permutation, each adapter is used once in the own condition and once in the stranger condition. Thus both contain the same 155/45 marginal mixture of training hardware. This does not rule out hardware interactions or subgroup differences.

Grouping by the evaluated person's adapter-training hardware gives the following saved 10,000-draw estimates:

| Own-adapter training group | n | Own − stranger [95% CI] | Own − base [95% CI] |
| --- | --- | --- | --- |
| A100 40GB | 155 | +1.58 [+0.36, +2.79] | −0.46 [−1.78, +0.83] |
| A100 80GB | 45 | +2.13 [−0.11, +4.30] | −0.88 [−3.16, +1.38] |

The between-group identity difference is +0.55 pp [−1.99, +3.03]. The absence of a detected difference is not evidence of hardware equivalence.

| Own adapter trained on | Stranger adapter trained on | n | Own − stranger mean, pp |
| --- | --- | --- | --- |
| 40GB | 40GB | 118 | +1.13 |
| 40GB | 80GB | 37 | +3.03 |
| 80GB | 40GB | 37 | +1.84 |
| 80GB | 80GB | 8 | +3.48 |

For the 118 people in the 40GB/40GB subgroup, the supplementary 100,000-draw interval is +1.13 pp [−0.23, +2.47]. Hardware assignment followed the interruption and participant order, not randomization. These two subgroup analyses answer different questions and cannot identify a causal hardware effect.

## 13. Relation to the paper and weight-space programming

The paper's attribution question distinguishes correct-person information from information belonging to someone else. This supervised LoRA extension tests that question through changes to weights. The 8B result supports identity-aligned behavioral information under the frozen setup, while the own-versus-base result remains inconclusive.

It does not demonstrate unique-person identification, complete identity reconstruction, prospective future-wave prediction, or controllable adapter composition. An effect can reflect personal or subgroup traits without recovering a whole identity. Comparisons with the paper's text, reasoning or hidden-state methods require matched cohorts and supervision regimes before claiming one method is superior.

Suggested manuscript wording:

> In a supervised extension evaluated on a frozen 200-participant cohort, personal LoRA at 8B produced an own-versus-stranger advantage of 1.71 percentage points (95% participant-bootstrap CI: 0.63–2.75). This identity-matching advantage did not yield a demonstrated improvement over the unadapted base (−0.55 points; 95% CI: −1.67–0.59). Smaller-model identity effects remained uncertain, while 0.6B exhibited an adaptation benefit largely shared by stranger adapters. These findings distinguish identity-sensitive behavior in adapted weights from improved overall behavioral prediction.

The independent support-loss diagnostic is not yet an available result in the reviewed local artifacts. Its implementation was added after the 0.6B benchmark result was observed, and its design includes a 0.01 training-loss reproduction tolerance. It is a post hoc diagnostic, not an original preregistered benchmark endpoint. Its absence leaves uncertainty about support-loss learning and transfer mechanisms; it does not erase the observed 8B behavioral contrast.

[Original paper supplied by the user](</Users/ashwinajai/Downloads/md_acja (1).pdf>).

## 14. Limitations and deviations

1. **Population scope:** a 200-person subset, not the full 1,858-person paper holdout or all 2,058 dataset participants.
2. **Supervision:** personal support-response LoRA extends the original zero-shot study. Training excludes benchmark question IDs, but that exclusion alone does not prove absence of semantically related support questions.
3. **Recipe scope:** three candidate development settings on 20 people do not establish optimal hyperparameters. Findings apply to the selected rank, modules, learning rates, epochs and model revisions.
4. **One seed and one donor map:** participant resampling does not represent variability across training seeds or stranger assignments. Reusing participants as donors links rows, and the ordinary participant bootstrap does not explicitly model this dependence.
5. **Statistical scope:** original intervals are pointwise. Multiplicity, trend, subgroup, task and baseline checks are post hoc. The four model sizes are correlated measurements on the same people, not four independent cohorts. Confidence bounds are not absolute limits on possible effects. No equivalence margin was registered for the benchmark contrasts.
6. **Hardware:** mixed 40GB/80GB training within 8B and different inference hardware across sizes are disclosed, not assumed equivalent.
7. **Scoring scope:** frozen v6 per-question composite scoring and Wave 1–3 targets are used. Parser failures retain their original treatment. High composite agreement alone is insufficient evidence of identity specificity.
8. **Reference information:** the population lookup has access to other participants' benchmark answers, unlike the LoRA support setup. Human retest is an empirical comparison rather than a hard ceiling.

Relative to the Toubia/Twin-2K protocol, the principal deviations are supervised personal adaptation, the restricted evaluation cohort, matched regenerated base/own/stranger controls, one training seed, the team's frozen v6 elicitation/scoring implementation, and the recorded hardware migration. Relative to the frozen final campaign analysis, all analyses beyond the eight per-model contrasts are supplementary and post hoc.

## 15. Recommended follow-up work

1. Preserve and report all four models and both registered contrasts. Do not retune against these observed final results.
2. Complete and validate the support-loss diagnostic to investigate support learning versus benchmark transfer.
3. Generate and score additional frozen stranger assignments using the existing adapters, labeling the work as post hoc.
4. Confirm the 8B result with additional training seeds and an independent evaluation cohort under a frozen follow-up design.
5. If pursuing weight-space programming, define adapter scaling, composition or trait-control tests separately, with development-only selection and matched own/stranger/base controls.

No new model training, generation, or regrading was performed to compile this Markdown report.

## 16. Source files and reproducibility

### Final campaign and protocol

- [Final campaign summary](../outputs/lora-final-analysis-20261115/final_summary.json)
- [Frozen final protocol](../outputs/lora-final-analysis-20261115/final_protocol.json)
- [Frozen participant IDs](../outputs/lora-final-analysis-20261115/pids.json)
- [Hardware migration record](../outputs/lora-final-analysis-20261115/migration.json)
- [Protocol documentation](LORA.md#registered-200-person-final-evaluation-2026-11-10)
- [Migration documentation](LORA_A10080_MIGRATION.md)
- [Final summary on Drive](https://drive.google.com/file/d/1_lI-fmHoS2kPUcf5P0CCgZW-ezJvI2zy/view)

### Participant-level supplementary analysis

- [Analysis JSON](../outputs/lora-final-analysis-20261115/participant_secondary_analysis.json)
- [Analysis script](../outputs/lora-final-analysis-20261115/participant_secondary_analysis.py)
- [Exported score tables and source Drive IDs](../outputs/lora-final-analysis-20261115/source_tables.json)
- [Completion markers and 8B participant-task scores](../outputs/lora-final-analysis-20261115/additional_sources.json)
- [Figure PNG](../outputs/lora-final-analysis-20261115/lora_contrasts.png) and [PDF](../outputs/lora-final-analysis-20261115/lora_contrasts.pdf)

### Separate cross-model analysis

- [Analysis summary](../outputs/lora-cross-model-analysis-001/summary.json)
- [Post hoc analysis plan](../outputs/lora-cross-model-analysis-001/protocol.json)
- [Input manifest](../outputs/lora-cross-model-analysis-001/inputs_manifest.json)
- [Condition scores and baseline comparisons](../outputs/lora-cross-model-analysis-001/tables/condition_scores.csv)
- [All three contrasts](../outputs/lora-cross-model-analysis-001/tables/contrasts.csv)
- [Full task results](../outputs/lora-cross-model-analysis-001/tables/task_effects.csv)
- [Participant correlations](../outputs/lora-cross-model-analysis-001/tables/person_correlations.csv)
- [Analysis script](../scripts/lora_cross_model_analysis.py)
- [Population reference protocol](../outputs/population-baseline-001/protocol.json)

The two analysis scripts document their bootstrap methods and include checks against the original results. Running them writes into their recorded analysis folders; use an isolated copy when reproducing so the saved evidence remains preserved. This report reads those existing results and does not rerun either analysis.

Earlier reports are retained: [first two models](LORA_RESULTS_0.6B_1.7B.md) and [earlier cross-model report](LORA_RESULTS_ALL_MODELS.md). Where wording differs, this consolidation distinguishes observed identity effects from unperformed support-loss diagnostics, treats the lookup and human retest as references rather than hard bounds, and labels both supplementary statistical workflows.
