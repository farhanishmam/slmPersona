# From-scratch baseline follow-ups: seed sweep and population baseline

Run: November 14, 2026 (23:32–23:35 UTC), local CPU, no Colab compute units.
Parent study: [`scratch-behavior-independent-001`](SCRATCH_BEHAVIOR_RESULTS.md).

**Both analyses are post hoc and exploratory.** They were designed after the
parent test result and the LoRA 0.6B/1.7B results had been seen. Each wrote its
design choices to `protocol.json` before anything was scored. Neither touches
the parent's test cohort. The frozen scratch run and the LoRA campaign folder
were only read and hash-checked.

## Bottom line

- **Own beats stranger in every seed, but by an amount that moves.** On the
  validation cohort, own − stranger was positive in all 10 training seeds:
  mean +1.43 points, range +0.75 to +2.33 with the registered stranger map.
  Changing the seed or the stranger map shifts it by about 0.4 points (SD)
  each.
- **Own history adds nothing over no history.** Own − empty averaged −0.13
  points (range −0.38 to +0.22; seed-averaged 95% CI −0.58 to +0.32). The
  setup favours the own condition (see the bias note below), so this is an
  upper bound.
- **The primary contrast therefore measures harm from a wrong history.**
  Stranger − empty averaged −1.19 points across the five stranger maps.
- **On validation, seed 42 (the seed behind the parent's test result) was the
  most favourable of the ten on own − empty.** Whether that ranking carries
  over to the test cohort is unknown.
- **A most-common-answer baseline scores 75.2 on the LoRA final cohort.** The
  LoRA conditions on the same 200 people score 57.2–61.4, 14–18 points lower.
  Human retest on this cohort is 82.0.
- **The trained network does not beat that baseline.** On validation, its
  no-history condition scores 0.13 points below the lookup (95% CI −0.23 to
  −0.03). With the person's own history it is level (−0.26, CI −0.72 to
  +0.19).

## 1. Seed and stranger-map sweep

**What ran.** The selected width-128 recipe was refit under 10 seeds (42, 1–9).
Every other setting, the training participants, and the early-stopping rule
were unchanged. Each fit was scored on the parent's 200 validation participants
under the strict, unchanged v6 grader in these conditions:

- own history;
- empty history;
- five stranger maps: the registered validation derangement plus four new
  random cycle derangements.

That is 70 scored runs.

**Reproduction check.** Before any other seed ran, seed 42 had to reproduce the
frozen development fit. It did: identical training-data hashes, best epoch 9,
validation loss 0.752601, identical weights, and a byte-identical checkpoint
file.

**Bias to keep in mind.** The registered recipe stops training at the epoch
with the lowest own-history loss on these same 200 validation participants.
That favours the own condition. Own-condition levels, and every "own minus"
contrast below, are optimistic.

| Seed | Best epoch | Own | Empty | Stranger (registered map) | Own − stranger | Own − empty | Stranger − empty |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 9 | 74.94 | 74.72 | 73.79 | +1.16 [+0.54, +1.79] | **+0.22** [−0.20, +0.65] | −0.94 |
| 1 | 11 | 74.33 | 74.71 | 73.13 | +1.19 [+0.44, +1.95] | −0.38 [−0.97, +0.18] | −1.57 |
| 2 | 11 | 74.77 | 74.72 | 72.89 | +1.88 [+1.02, +2.75] | +0.05 [−0.63, +0.76] | −1.83 |
| 3 | 10 | 74.40 | 74.77 | 73.30 | +1.10 [+0.38, +1.79] | −0.37 [−0.93, +0.17] | −1.47 |
| 4 | 13 | 74.86 | 74.92 | 72.53 | +2.33 [+1.46, +3.21] | −0.06 [−0.79, +0.68] | −2.39 |
| 5 | 10 | 74.54 | 74.76 | 73.19 | +1.35 [+0.59, +2.10] | −0.22 [−0.82, +0.36] | −1.57 |
| 6 | 14 | 74.52 | 74.91 | 73.00 | +1.53 [+0.71, +2.33] | −0.38 [−1.01, +0.22] | −1.91 |
| 7 | 13 | 74.62 | 74.84 | 72.65 | +1.98 [+1.14, +2.81] | −0.22 [−0.91, +0.49] | −2.19 |
| 8 | 9 | 74.79 | 74.66 | 73.79 | +1.00 [+0.44, +1.58] | +0.13 [−0.33, +0.59] | −0.87 |
| 9 | 10 | 74.86 | 74.97 | 74.11 | +0.75 [+0.25, +1.24] | −0.12 [−0.54, +0.30] | −0.86 |

Scores are on the v6 0–100 scale. Brackets are paired participant-bootstrap
95% intervals (10,000 replicates, seed 42). Human retest on this cohort is
82.03.

| Across the 10 seeds | Mean | SD | Range |
|---|---:|---:|---|
| Own − stranger, registered map | +1.43 | 0.50 | +0.75 to +2.33 |
| Own − stranger, averaged over 5 maps | +1.06 | 0.40 | +0.63 to +1.91 |
| Own − empty | −0.13 | 0.22 | −0.38 to +0.22 |
| Stranger − empty, averaged over 5 maps | −1.19 | 0.43 | −1.97 to −0.65 |
| Empty-history score | 74.80 | 0.11 | 74.66 to 74.97 |

| Seed-averaged per-person contrast | Difference | 95% CI |
|---|---:|---|
| Own − stranger, registered map | +1.43 | [+0.87, +1.97] |
| Own − stranger, 5-map average | +1.06 | [+0.64, +1.47] |
| Own − empty | −0.13 | [−0.58, +0.32] |
| Stranger − empty, 5-map average | −1.19 | [−1.52, −0.87] |

**Where the variation comes from.** The own − stranger contrast varies about as
much with the stranger map as with the training seed:

- **Across seeds** (averaging over the five maps): SD 0.40.
- **Across maps** (averaging over the ten seeds): SD 0.42. The map averages are
  registered +1.43, map1 +1.45, map2 +0.54, map3 +1.20 and map4 +0.68.

The parent's test interval holds the seed and the map fixed, so it covers
neither source of variation.

**Interpretation.** The sign of own − stranger is robust: positive in all 50
seed-by-map runs. The history therefore carries recipient-specific information
the network uses. But that use is only worth about what it costs. With the
correct history, the network does no better than with none. With a wrong
history, it does reliably worse.

## 2. Population baseline

**What ran.** A lookup table was fitted on the parent's 1,108 training
participants. For each question it predicts the most common answer: the mode
for binary fields, the lower median for ordinal fields, and the median for
numeric and anchoring fields, since those are scored by distance.

The registered variant uses the statistic for the recipient's exact question
text when at least 10 training participants saw that text, and otherwise the
statistic for the question overall. In practice the two variants match:

- Outside Pricing, everyone sees the same text for a given question.
- Each Pricing slot has about 400 distinct product-and-price texts, and the
  largest such group holds only 7–11 training participants, so Pricing almost
  always used the question-level statistic.

The baseline uses no support history. From the people being scored it uses
only their answer-free question text.

| Cohort (n = 200) | Lookup baseline | 95% CI | Human retest | Baseline − human |
|---|---:|---|---:|---|
| LoRA final cohort | **75.17** | [74.25, 76.06] | 82.03 | −6.86 [−7.97, −5.79] |
| Scratch validation cohort | 74.93 | [73.98, 75.87] | 82.03 | −7.10 [−8.18, −6.04] |

The two human-retest means agree to two decimals by coincidence: they are
82.031 and 82.027, from disjoint cohorts.

### LoRA conditions on the same 200 people

The table compares means only. Per-person LoRA scores are on Drive and were not
used, so there are no paired intervals. The gap is far larger than any interval
reported for these cohorts.

| Model | Base | Own adapter | Stranger adapter |
|---|---:|---:|---:|
| Qwen3-0.6B | 57.17 (−18.0) | 60.62 (−14.5) | 60.47 (−14.7) |
| Qwen3-1.7B | 61.42 (−13.7) | 59.99 (−15.2) | 59.09 (−16.1) |

Parentheses give each condition's score minus the lookup baseline's 75.17.

This is not evidence that LoRA "failed". The baseline is built from other
people's answers to the benchmark questions, which the LoRA design deliberately
withheld. What it shows is the size of the floor that population knowledge
alone provides: every LLM condition sits 14–18 points below it.

The gap is not mainly unparseable replies, at least for Qwen3-0.6B base. Its
saved score audit records 0 unconvertible fields out of 18,792. Two parts were
not checked:

- The other LoRA conditions have no local audit.
- Replies that parse but fall outside a question's legal range also score
  zero; these are not counted separately.

A paper
reporting LLM twin scores on this benchmark should report this floor next to
the human-retest ceiling. This comparison is post hoc. It is not an input to
any decision rule for the pending Qwen3-4B and Qwen3-8B confirmatory results.

### Network vs lookup on the validation cohort

| Network condition − lookup baseline | Seed 42 | Mean of 10 seeds |
|---|---|---|
| Empty history | −0.21 [−0.34, −0.07] | −0.13 [−0.23, −0.03] |
| Own history | +0.02 [−0.43, +0.47] | −0.26 [−0.72, +0.19] |

With no history, the network does slightly worse than the lookup table. With
the person's own history, it only draws level with the lookup.

### Per task, LoRA final cohort

| Task | Lookup | Human retest |
|---|---:|---:|
| Absolute vs relative savings | 66.50 | 81.00 |
| Allais | 64.50 | 78.00 |
| Anchoring | 77.75 | 85.17 |
| Base rate | 81.78 | 82.35 |
| Conjunction | 81.87 | 81.90 |
| Dominator neglect | 63.50 | 73.00 |
| False consensus | 78.50 | 86.52 |
| Framing | 81.60 | 80.40 |
| Less is more | 74.61 | 83.04 |
| Myside bias | 78.30 | 83.90 |
| Omission bias | 71.00 | 79.00 |
| Outcome bias | 84.92 | 86.75 |
| Pricing | 57.05 | 83.12 |
| Probability matching | 75.45 | 75.80 |
| Risk-benefit nonseparability | 81.46 | 86.16 |
| Sunk cost | 78.33 | 79.20 |
| WTA/WTP | 80.78 | 89.22 |

The baseline comes within about a point of retest on Base rate, Conjunction,
Probability matching and Sunk cost, and exceeds it on Framing. The gaps that leave room for
personal information are mainly Pricing, Absolute vs relative savings, Allais,
Dominator neglect and Less is more.

## What this means for the parent result

The headline "+1.01, own beats stranger" is reproducible in sign, but its size
depends on the seed and the stranger map. It should not be described as a
benefit from the person's history. Across seeds, own history did not beat
empty history, and neither beat a per-question lookup table: empty history
fell slightly below it, and own history was level with it.

The defensible claim is that the network is sensitive to whose history it
receives. This architecture and recipe do not turn that history into better
predictions than the population mode.

## Deviations

**From the parent protocol:**

- Post hoc analyses designed after the parent test result and the LoRA
  0.6B/1.7B results were seen.
- Scored on the validation cohort, which also drives early stopping, so own
  contrasts are optimistic.
- Four extra stranger maps and nine extra seeds that were not registered.
- The population baseline is a new predictor, not part of the registered study.

**From the Toubia et al. Twin-2K-500 protocol:**

- No LLM digital twins and no persona prompts.
- The predictors are a supervised network and a lookup table, trained on other
  participants' Wave 1–3 benchmark answers.
- Evaluated on 200-person subsets, not the full cohort.
- Scored with the team's frozen v6 per-question grader, which uses full-cohort
  anchoring cutpoints.
- Intervals are participant-bootstrap only and are not adjusted for
  multiplicity.

## Reproduce

```bash
python -u scripts/behavior_followups.py seed-sweep --output outputs/scratch-behavior-seed-sweep-001
python -u scripts/behavior_followups.py population-baseline --output outputs/population-baseline-001 \
  --sweep outputs/scratch-behavior-seed-sweep-001
```

Use the parent's environment (`/opt/anaconda3/bin/python`, torch 2.10.0). The
script refuses to run if the registered source files or frozen artifacts have
changed. An existing output directory is reused only if its protocol is
identical. The sweep took 147 seconds and the baseline 12 seconds.

## Artifacts

- [Follow-up script](../scripts/behavior_followups.py)
- Seed sweep:
  [protocol](../outputs/scratch-behavior-seed-sweep-001/protocol.json),
  [seed-42 reproduction check](../outputs/scratch-behavior-seed-sweep-001/seed42_gate.json),
  [summary](../outputs/scratch-behavior-seed-sweep-001/summary.json),
  [file hashes](../outputs/scratch-behavior-seed-sweep-001/run_manifest.json)
- Population baseline:
  [protocol](../outputs/population-baseline-001/protocol.json),
  [summary](../outputs/population-baseline-001/summary.json),
  [lookup coverage](../outputs/population-baseline-001/lookup_coverage.json),
  [file hashes](../outputs/population-baseline-001/run_manifest.json)

Per-run predictions are under each output's `runs/` folder, and grader outputs
are under `results/<run>/scoring_v6/`.
