# Personal LoRA results across Qwen3 0.6B, 1.7B, 4B and 8B

Report date: November 15, 2026. Campaign: `lora-final-paper-holdout-n200-001`
(200 people × 4 models × 3 conditions; 151,200 generated replies). Analysis:
`lora-cross-model-analysis-001`.

This report supersedes [LORA_RESULTS_0.6B_1.7B.md](LORA_RESULTS_0.6B_1.7B.md),
which covered the first two models.

## Bottom line

- **The registered identity test is positive only at 8B.** Own minus stranger
  adapter is above zero at all four sizes, but its 95% interval excludes zero
  only at 8B: +1.71 points [+0.63, +2.75]. That result also survives a Holm
  correction across the four sizes (adjusted p = 0.006), which was not part of
  the registered plan.
- **From 1.7B up, the own adapter never beats the unadapted model.** Own adapter
  minus base is −1.44 at 1.7B, −1.15 at 4B and −0.55 at 8B (8B CI −1.67 to
  +0.59). The 8B identity effect therefore means a stranger's adapter hurts more
  (−2.26) than the person's own adapter (−0.55). It does not mean the own
  adapter helps.
- **Only 0.6B benefits from adapters, and little of the gain is specific to the
  person.** The own adapter adds +3.45 points, and a stranger's adapter adds
  almost as much (+3.29). Most of that gain comes from one task, Sunk cost.
- **Comparing sizes (post hoc):**
  - 8B minus 0.6B identity effect: +1.55 points [+0.45, +2.65].
  - Slope: +1.15 points per tenfold increase in parameters [+0.20, +2.11].
  - Average across the four sizes: +0.85 [+0.19, +1.51].

  The pattern is not monotonic: 1.7B (+0.90) is above 4B (+0.63). Model size is
  also confounded with learning rate (0.6B used half the rate of the others) and,
  for 8B, with GPU type.
- **The unadapted model improves with size, then levels off:** 57.2 → 61.4 →
  65.5 → 65.2. 8B minus 4B is −0.28 [−0.77, +0.20].
- **Every condition at every size scores below the most-common-answer baseline
  (75.2).** The gap ranges from 9.7 to 18.0 points, all paired intervals exclude
  zero, and human retest is 82.0. The best condition, 4B base, reaches 80% of
  human retest.
- **Open question:** whether the adapters learned anything person-specific
  cannot yet be assessed. The registered support-loss check has no saved
  results.

## What is registered and what is post hoc

The protocol was frozen on November 10, 2026, before any final result
(`final_protocol.json`; its hash is unchanged in the 8B migration record). It
fixed:

- the primary contrast: own minus stranger adapter, for each model;
- the secondary contrast: own adapter minus base, for each model;
- reporting all four sizes;
- pointwise 95% participant-bootstrap intervals with no multiplicity correction.

No interpretation addendum was found in the repository or on Drive. That means
no decision rule, equivalence margin or loss-check threshold was ever set.

| Model | Result first seen (UTC) |
|---|---|
| Qwen3-0.6B | 2026-11-12 05:28 |
| Qwen3-1.7B | 2026-11-12 16:44 |
| Qwen3-4B | 2026-11-13 19:30 |
| Qwen3-8B | 2026-11-15 05:18 |

The eight per-model contrasts in section 1 are registered. Everything else here
is post hoc: the decomposition, the size comparisons, the per-task and
per-person analyses, the baseline comparisons and the Holm adjustment. Those
analyses were listed in
[`protocol.json`](../outputs/lora-cross-model-analysis-001/protocol.json) before
their intervals were computed. By then, every model's condition means, and
therefore every per-model contrast estimate, had already been seen.

## 1. Registered results

| Model | Base (no adapter) | Own adapter | Stranger adapter | Own − stranger (primary) | Own − base (secondary) | Holm p, primary |
|---|---:|---:|---:|---|---|---:|
| Qwen3-0.6B | 57.17 | 60.62 | 60.47 | +0.15 [−0.47, +0.76] | +3.45 [+2.79, +4.10] | 0.63 |
| Qwen3-1.7B | 61.42 | 59.99 | 59.09 | +0.90 [−0.09, +1.89] | −1.44 [−2.52, −0.37] | 0.22 |
| Qwen3-4B | 65.51 | 64.36 | 63.72 | +0.63 [−0.47, +1.73] | −1.15 [−2.18, −0.11] | 0.52 |
| Qwen3-8B | 65.23 | 64.67 | 62.97 | **+1.71 [+0.63, +2.75]** | −0.55 [−1.67, +0.59] | 0.006 |

Scores use the frozen v6 grader on a 0–100 scale: equal weight for the 17 tasks
within a person, then equal weight for people. The same 200 people and the same
stranger assignment are used throughout. Intervals are paired participant
bootstraps (10,000 replicates, seed 42).

All 12 condition means and all 8 contrasts, intervals included, were recomputed
from the per-participant grader files and match the saved `comparison.json`
files exactly. The Holm column is a sensitivity analysis using two-sided
bootstrap p-values.

No equivalence margin was registered, so none is applied. The upper interval
bounds give the largest identity effects the data allow: 0.8 points at 0.6B,
1.9 at 1.7B, 1.7 at 4B and 2.8 at 8B.

## 2. Where the adapter effect comes from

Own adapter minus base can be split into two parts: own minus stranger (the part
specific to the person) plus stranger minus base (what any adapter does).

![Paired differences by model size](../outputs/lora-cross-model-analysis-001/figures/fig2_contrasts_by_size.png)

| Model | Identity: own − stranger | Generic: stranger − base | Total: own − base |
|---|---|---|---|
| Qwen3-0.6B | +0.15 [−0.47, +0.76] | **+3.29 [+2.70, +3.91]** | +3.45 [+2.79, +4.10] |
| Qwen3-1.7B | +0.90 [−0.09, +1.89] | −2.33 [−3.46, −1.19] | −1.44 [−2.52, −0.37] |
| Qwen3-4B | +0.63 [−0.47, +1.73] | −1.79 [−2.85, −0.75] | −1.15 [−2.18, −0.11] |
| Qwen3-8B | +1.71 [+0.63, +2.75] | −2.26 [−3.35, −1.17] | −0.55 [−1.67, +0.59] |

**At 0.6B, adapters help, but generically.** The 0.6B base model scores 32.3 on
Sunk cost, and any adapter, own or stranger, raises that to about 70. Without
Sunk cost, the generic gain falls from +3.29 to +1.12.

**From 1.7B up, any adapter costs points, and the person's own adapter costs
fewer.** The registered identity contrast is positive because the stranger
adapter is the worse of two harms. This is the same pattern as the
from-scratch model in
[SCRATCH_BEHAVIOR_FOLLOWUPS.md](SCRATCH_BEHAVIOR_FOLLOWUPS.md): the correct
history beats a wrong one but does not beat having no history at all.

Together, these mean the 8B result supports this claim: own adapters carry
information that makes their predictions less wrong than a stranger's
adapter's. It does not support the claim that personal adapters improve
prediction.

## 3. Comparing model sizes (post hoc)

![Benchmark score by model size and condition](../outputs/lora-cross-model-analysis-001/figures/fig1_scores_by_size.png)

Three statistics were chosen for each quantity before their intervals were
computed. Every per-model point estimate was already known by then.

- the paired 8B − 0.6B difference. These are the two ends of the size range,
  not the pair with the largest gap;
- the OLS slope of the four model means on log10(nominal parameters), in points
  per tenfold increase;
- the equal-weight mean across the four sizes.

| Quantity | 0.6B | 1.7B | 4B | 8B | 8B − 0.6B | Slope per 10× parameters | Mean of four |
|---|---:|---:|---:|---:|---|---|---|
| Identity (own − stranger) | +0.15 | +0.90 | +0.63 | +1.71 | +1.55 [+0.45, +2.65] | +1.15 [+0.20, +2.11] | +0.85 [+0.19, +1.51] |
| Generic (stranger − base) | +3.29 | −2.33 | −1.79 | −2.26 | −5.55 [−6.73, −4.39] | −4.55 [−5.57, −3.55] | −0.77 [−1.47, −0.08] |
| Total (own − base) | +3.45 | −1.44 | −1.15 | −0.55 | −4.00 [−5.20, −2.79] | −3.40 [−4.40, −2.39] | +0.08 [−0.58, +0.73] |
| Base score | 57.17 | 61.42 | 65.51 | 65.23 | +8.05 [+6.80, +9.31] | +7.72 [+6.50, +8.93] | — |

Base score, step by step: 1.7B − 0.6B is +4.25 [+3.48, +5.02]; 4B − 1.7B is
+4.09 [+2.96, +5.23]; and 8B − 4B is −0.28 [−0.77, +0.20].

**How to read the identity trend.** The identity effect is larger at 8B than at
0.6B, and the slope interval excludes zero. Averaged over all four sizes, own
adapters beat strangers' by 0.85 points. But five things limit this:

1. The values are not monotonic: 1.7B is above 4B.
2. It rests on only four sizes.
3. The registered recipe confounds size with learning rate: 0.6B used `2e-4`,
   the others `4e-4`. The generic effect flips sign exactly at that boundary, so
   size and learning rate cannot be separated here.
4. 8B generation ran on the A100 80GB; the other sizes ran on the 40GB GPU.
5. There is one training seed and one stranger map, shared by all four sizes.

On that last point: in the from-scratch sweep, the choice of stranger map alone
moved own − stranger by about 0.4 points (SD). The joint bootstrap here covers
sampling of people, not that choice. Because all sizes share the map, its luck
largely cancels in size *differences*, but it carries over in full to the
four-size average.

## 4. Task-level view (post hoc)

![Identity effect by task and model size](../outputs/lora-cross-model-analysis-001/figures/fig3_task_identity_heatmap.png)

| Model | Tasks with positive own − stranger | Largest task | Overall without that task |
|---|---:|---|---:|
| Qwen3-0.6B | 11 of 17 | Myside bias (+2.10) | +0.03 |
| Qwen3-1.7B | 14 of 17 | Allais (+4.50) | +0.67 |
| Qwen3-4B | 12 of 17 | Dominator neglect (+3.00) | +0.49 |
| Qwen3-8B | 13 of 17 | Dominator neglect (+9.00) | +1.25 |

**The 8B effect is broad, not driven by one task.** Dropping its largest task
still leaves +1.25. That task, Dominator neglect, has one scored field, so +9.0
points is a net of about 18 people.

**The tasks that show identity effects differ by size.** Correlations of the
17 per-task effects between sizes run from −0.09 to +0.52.

**At 8B, the largest identity effects sit where adapters move answers most, in
either direction.**

- On Dominator neglect, both adapters fall below the base model's 63.5: the
  stranger adapter scores 42.0 and the own adapter 51.0. Omission bias shows the
  same pattern.
- On Allais, both adapters improve on base: +22.5 points for the stranger
  adapter and +25.5 for the own adapter.

**The base condition gives essentially one answer to everyone.** It has no
profile and uses greedy decoding, so everyone shown the same question version
gets the same answer. That is why some task means are identical across sizes;
Absolute vs relative savings is 52.5 at every size.

The base model is therefore a population-level predictor, the same kind as the
lookup baseline below:

- On Probability matching, the 1.7B, 4B and 8B base models match the lookup
  baseline exactly for all 200 people, so they gave the population's most
  common answer to everyone.
- On tasks such as Absolute vs relative savings, the shared answer is not the
  most common one, and the base model scores lower: 52.5 against the lookup's
  66.5.

Full per-task results for all three contrasts and condition means, with
intervals, are in
[`tables/task_effects.csv`](../outputs/lora-cross-model-analysis-001/tables/task_effects.csv).

| Task | 0.6B | 1.7B | 4B | 8B |
|---|---:|---:|---:|---:|
| Dominator neglect* | 0.00 | +1.00 | +3.00 | +9.00 |
| Omission bias* | +0.83 | +2.33 | +2.00 | +4.50 |
| Allais | 0.00 | +4.50 | +2.00 | +3.00 |
| Pricing | +1.46 | +0.79 | +1.69 | +2.15 |
| WTA/WTP | −1.11 | +3.72 | +0.11 | +2.00 |
| Absolute vs relative savings | −2.50 | −5.50 | −1.50 | +2.00 |
| Outcome bias* | +0.08 | −0.08 | +1.00 | +2.00 |
| Sunk cost | 0.00 | −0.05 | −1.13 | +1.52 |
| Less is more | +0.06 | +0.23 | +0.99 | +1.18 |
| Conjunction | −0.90 | +2.13 | −1.10 | +1.17 |
| False consensus | +1.95 | +0.52 | +2.30 | +1.02 |
| Risk-benefit nonseparability | +0.04 | +1.04 | +0.10 | +0.15 |
| Base rate | −0.15 | +1.52 | −1.55 | +0.10 |
| Probability matching | +0.15 | +0.30 | −0.05 | 0.00 |
| Myside bias | +2.10 | +0.80 | +0.30 | −0.00 |
| Anchoring | +0.39 | +0.58 | +0.11 | −0.19 |
| Framing | +0.20 | +1.40 | +2.50 | −0.60 |

This table shows own minus stranger adapter, in points. An asterisk marks tasks
with one scored field per person, where one person moves the task mean by up to
0.5 points.

## 5. Floor and ceiling, paired (post hoc)

The most-common-answer baseline comes from
[`population-baseline-001`](SCRATCH_BEHAVIOR_FOLLOWUPS.md#2-population-baseline).
It predicts the training population's most common answer to each question and
was scored on these same 200 people, so the comparisons below are paired. This
replaces the means-only comparison in the follow-ups doc.

| Model | Condition | Score | Minus lookup baseline | Share of human retest |
|---|---|---:|---|---:|
| Qwen3-0.6B | Base | 57.17 | −18.00 [−19.45, −16.52] | 0.70 |
| | Own adapter | 60.62 | −14.55 [−16.01, −13.08] | 0.74 |
| | Stranger adapter | 60.47 | −14.70 [−16.10, −13.29] | 0.74 |
| Qwen3-1.7B | Base | 61.42 | −13.75 [−15.14, −12.35] | 0.75 |
| | Own adapter | 59.99 | −15.18 [−16.50, −13.86] | 0.73 |
| | Stranger adapter | 59.09 | −16.08 [−17.33, −14.80] | 0.72 |
| Qwen3-4B | Base | 65.51 | −9.66 [−10.82, −8.47] | 0.80 |
| | Own adapter | 64.36 | −10.81 [−11.84, −9.74] | 0.78 |
| | Stranger adapter | 63.72 | −11.45 [−12.53, −10.37] | 0.78 |
| Qwen3-8B | Base | 65.23 | −9.94 [−11.09, −8.76] | 0.80 |
| | Own adapter | 64.67 | −10.50 [−11.63, −9.32] | 0.79 |
| | Stranger adapter | 62.97 | −12.20 [−13.39, −11.01] | 0.77 |

Reference points:

- Lookup baseline: 75.17 [74.25, 76.06].
- Human retest: 82.03 [81.07, 83.00].

The lookup baseline was built from other people's answers to the benchmark
questions, which the LoRA design deliberately withheld. It is a reference floor,
not a fair competitor. Even so, the gap shows that the unadapted models'
one-answer-for-everyone predictions are well below the population's most common
answer, and that adapters do not close that gap.

## 6. Do the same people benefit across sizes? (post hoc)

| Per-person measure | Pearson r across sizes (six pairs) |
|---|---|
| Own adapter − base | 0.09 to 0.43 |
| Stranger adapter − base | 0.14 to 0.50 |
| Own − stranger adapter | 0.21 to 0.42 |
| Base score | 0.70 for 0.6B–1.7B and 0.85 for 4B–8B; 0.14 to 0.37 for pairs across the two groups |

Pair-by-pair values and intervals are in
[`tables/person_correlations.csv`](../outputs/lora-cross-model-analysis-001/tables/person_correlations.csv).

These correlations don't show a stable personal benefit. Own adapter − base
correlates across sizes no more than stranger adapter − base does (0.09–0.43 vs
0.14–0.50). Both contrasts subtract the same base score, and base scores
correlate strongly within each model family.

So what is consistent across sizes is who *any* adapter helps or hurts. The
most likely candidates are people whose answers differ from the base model's
shared answer. It is not who benefits from their own data.

The own − stranger correlations can't separate identity from pairing either. All sizes use the same stranger map,
so a recipient matched with an unusually unhelpful donor has a high own −
stranger at every size even with no identity signal. The own − stranger
correlations are therefore not evidence of a stable person-specific effect.

The base-score correlations group the models into two families (0.6B with
1.7B, and 4B with 8B), which matches their near-identical task means.

## 7. Integrity checks and disclosures

- **Data source and reproduction.** Per-participant grader outputs for all 12
  runs were downloaded read-only from the campaign's Drive folder, then hashed
  and recorded in
  [`inputs_manifest.json`](../outputs/lora-cross-model-analysis-001/inputs_manifest.json).
  The 8B migration record independently lists the same comparison hashes for
  0.6B, 1.7B and 4B. All registered values reproduce exactly.
- **Coverage.** Every run has the same 200 people, identical per-person human
  retest scores, and 18,792 scored fields.
- **Invalid replies.** At most 2 of 12,600 requests per run are invalid. Each is
  scored zero:
  - 1.7B own and stranger adapter: one truncated anchoring estimate each;
  - 4B stranger adapter: one empty slider reply;
  - 8B own and stranger adapter: two anchoring estimates each, written with a
    thousands separator (`1,000`), which the frozen parser rejects.

  The parser was not changed. CLAUDE.md requires re-running the tests and
  re-grading from `raw.jsonl` for any parser change.
- **8B hardware.** 155 of the 8B adapters were trained on the A100 40GB and 45
  on the A100 80GB; all 8B generation ran on the 80GB GPU. Own − stranger is
  +2.13 [−0.11, +4.30] for the 45 and +1.58 [+0.36, +2.79] for the 155, a
  difference of +0.55 [−1.99, +3.03]. No difference is detectable, but power is
  low; this is a disclosure, not evidence of equivalence.
- **Learning rate.** The selected recipes differ by size: `2e-4` for 0.6B and
  `4e-4` for the others, each chosen by development loss before final scoring.
- **Support-loss positive control.** The script exists
  (`scripts/lora_loss_check.py`) but has no saved results. Without it, a null or
  small identity effect cannot be attributed to adapters failing to learn the
  person rather than to learned information not transferring to the benchmark.

## What would strengthen these conclusions

1. **Run the registered loss check,** at least for 8B and 0.6B, before
   describing what the adapters learned.
2. **Re-score 8B with two or three more stranger maps.** The adapters already
   exist, so this needs only generation and grading. It would show how much of
   +1.71 depends on the single map. Label it post hoc.
3. **Report the identity effect and the own − base contrast together** in the
   paper, with the lookup baseline and human retest as floor and ceiling.

## Deviations

**From the registered campaign protocol:**

- Every analysis beyond the eight per-model contrasts is post hoc (listed in the
  analysis `protocol.json`).
- Holm adjustment is a sensitivity check; the registered plan has none.
- The lookup baseline is a post hoc predictor from a separate analysis.
- 8B training and generation partly moved from the A100 40GB to the A100 80GB,
  with no change to any scientific setting.

**From the Toubia et al. Twin-2K-500 protocol:**

- Supervised personal-LoRA extension of the zero-shot digital-twin design.
- A registered 200-person subset, not the full 1,858-person holdout.
- Regenerated matched controls (base, own, stranger).
- One training seed.
- Scored with the team's frozen v6 per-question grader.
- Intervals are pointwise participant bootstraps, not multiplicity-adjusted
  except where labelled.

## Reproduce

```bash
python scripts/lora_cross_model_analysis.py
```

The script first checks that every registered mean and contrast matches the
saved `comparison.json` files, and stops if not. It then writes `summary.json`,
`tables/` and `figures/` under `outputs/lora-cross-model-analysis-001/`.

It reads:

- the downloaded inputs under `inputs/`;
- the lookup baseline from `outputs/population-baseline-001/`.

It needs `numpy`, `pandas` and `matplotlib`, and was run with the anaconda
environment.

## Artifacts

- [Analysis plan](../outputs/lora-cross-model-analysis-001/protocol.json) ·
  [summary](../outputs/lora-cross-model-analysis-001/summary.json) ·
  [input manifest](../outputs/lora-cross-model-analysis-001/inputs_manifest.json)
- Tables:
  [condition scores](../outputs/lora-cross-model-analysis-001/tables/condition_scores.csv),
  [contrasts](../outputs/lora-cross-model-analysis-001/tables/contrasts.csv),
  [task effects](../outputs/lora-cross-model-analysis-001/tables/task_effects.csv),
  [person correlations](../outputs/lora-cross-model-analysis-001/tables/person_correlations.csv)
- [Analysis script](../scripts/lora_cross_model_analysis.py)
