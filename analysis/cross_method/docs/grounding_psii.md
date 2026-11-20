# Results: rich self-report grounding and PSII (Jamie)

**Methods:** rich self-report grounding (system level) and PSII, parametric social identity injection (model level).
**Models:** Qwen3-0.6B, 1.7B, 4B, 8B.
**Scorer:** Jay's frozen `corrected_official_anchor_pooling_parser_v6`. The participant score is the mean of 17 task means. A reply that the parser cannot read gets zero credit. The 95% CIs come from a participant bootstrap (10,000 replicates, seed 42). Contrasts are paired by participant.
**Human retest:** 81.73% on all 2,058 people, 81.82% on the 1,858 holdout people.
**Source of every number:** `notebooks/final_analysis/grounding_psii_paper_results.ipynb` on branch `pipeline/matrix-fix-reruns`. It writes `results/paper_summary/grounding_psii_v1/`.

## Main result

Neither method makes the model predict individual people better than a prompt without that person's information.

- **Grounding** is above Jay's Empty baseline only at 0.6B (+3.6 pp). It is below Empty at 1.7B (−0.7), 4B (−0.7) and 8B (−2.4).
- **PSII** does not beat its own shuffled control at any size on the 1,858 holdout people. Every Correct − Shuffled interval includes zero. Injection costs 2.7 to 9.4 pp compared with the same prompt and no injection (Zero). Every Correct − Zero interval excludes zero.

## Cross-method accuracy (%)

Empty and Full text are Jay's matched A100 baselines (N=2,058). Grounding is N=2,058. PSII is the holdout (N=1,858). Only cohort means of Empty and Full are public, so grounding − Empty and grounding − Full are **unpaired point differences**, without CIs.

| Model | Empty | Full text | Grounding [95% CI] | PSII Correct | PSII Shuffled | PSII Zero (demographic prompt) | Grounding − Empty | Grounding − Full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 56.88 | 59.23 | 60.51 [60.19, 60.82] | 53.97 | 54.14 | 56.82 | +3.63 | +1.28 |
| Qwen3-1.7B | 60.20 | 63.19 | 59.48 [59.17, 59.79] | 57.55 | 57.69 | 60.30 | −0.72 | −3.71 |
| Qwen3-4B | 66.04 | 64.06 | 65.35 [65.04, 65.66] | 56.26 | 56.92 | 65.59 | −0.69 | +1.30 |
| Qwen3-8B | 65.36 | 66.18 | 62.95 [62.63, 63.27] | 54.65 | 54.66 | 64.07 | −2.42 | −3.24 |

Figure A plots this table.

## Rich self-report grounding

**What it does.** The model first writes 4 expert reflections (psychologist, behavioral economist, political scientist, demographer) about each person from that person's wave 1–3 persona summary. For each survey item, a router picks the most relevant expert. The model then answers the item with chain-of-thought, using that reflection and the summary.

**Runs.** One campaign, `colab-a100-v2`: Colab A100-SXM4-40GB, code `f424cee`, vLLM 0.27.1, fp16, temperature 0. All 4 sizes are complete: 2,058 people and 193,464 scored fields each, with no duplicate replies.

| Model | Accuracy [95% CI] | Human-relative [95% CI] | Zero-credit fields | People with ≥1 zero-credit field |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 60.51 [60.19, 60.82] | 74.03 [73.57, 74.49] | 309 | 145 |
| Qwen3-1.7B | 59.48 [59.17, 59.79] | 72.77 [72.32, 73.23] | 419 | 351 |
| Qwen3-4B | 65.35 [65.04, 65.66] | 79.96 [79.52, 80.41] | 0 | 0 |
| Qwen3-8B | 62.95 [62.63, 63.27] | 77.02 [76.57, 77.48] | 15 | 14 |

**Same-environment control (0.6B only).** On the same A100, the persona-summary zero-shot prompt scores 58.55%. Grounding − zero-shot = **+1.96 pp [+1.62, +2.30]**, paired, N=2,058. Grounding gains most on dominator neglect (+26.0 pp) and omission bias (+21.1). It loses most on risk-benefit nonseparability (−31.4) and conjunction (−9.8). Summary baselines for 1.7B and 4B were not rerun on the A100. The September runs (A10G) give 61.99 and 68.01.

**8B Summary baseline (run 2026-11-19).** The 8B Summary prompt had never run. It ran in the same per-field harness as the other Summary numbers (`--elicitation per_column`, same prompts and code `f424cee`), on a Colab RTX PRO 6000 Blackwell because no A100 was free. Run `qwen3-8b_persona_summary_zero_shot_percol-colab-a100-v2`: **62.47% [62.18, 62.78]**, N=2,058, 0 zero-credit fields, about 40 minutes and 8 compute units. Paired over all 2,058 people, 8B grounding − Summary = **+0.47 pp [+0.06, +0.88]**. This is provisional, because the two runs used different GPUs (A100 vs RTX PRO 6000). Largest task effects: probability matching +31.1, outcome bias −17.4. Tables: `results/colab-a100-v2/final_analysis_8b_grounded_vs_summary_percol/` (made with `scripts/v6_tables.py --allow-mixed-env`).

**Reproducibility across GPUs.** The September SageMaker runs of the same condition (L4, L40S, A10G) scored 60.31, 59.65 and 65.23 for 0.6B, 1.7B and 4B. The A100 runs differ by less than 0.2 pp.

**Why 8B is below 4B.** The 8B and 4B intervals do not overlap (62.95 vs 65.35). A local rescore of the raw replies shows that about 1.5 of the 2.4 pp gap comes from reply format:

1. 953 8B replies contain Markdown `**` (726 on omission bias, for example `Response: 1**`). The v6 multiple-choice parser reads them as option 0. Without `**`, 8B scores 63.47%. 4B has no such replies.
2. 533 8B replies hit the 512-token cap (281 on outcome bias, 235 on WTA/WTP). 4B has 9. If those fields scored like finished replies, 8B would score about 64.5% (estimate).
3. The rest is real choice behavior. On probability matching, 8B copies the population answer mix instead of the majority answer (accuracy .652 vs .756 for 4B). Jay's Empty 8B (65.36) is also below Empty 4B (66.04).

## PSII

**What it does.** PSII adds a vector for each of 14 wave-1 demographic attributes to the residual stream at 3 layer tiers (50/64/79% depth), with coefficient 2.0 and Gaussian noise σ=0.3. All 3 conditions get the same prompt with the demographic profile:

| Name | Condition | Injected vectors |
|---|---|---|
| Correct | `psii_demographic` | the person's own |
| Shuffled | `psii_demographic_shuffled` | a donor's (seed-42 derangement) |
| Zero | `demographic_zero_shot` | none |

Correct − Shuffled is the main contrast. It asks: do the person's own vectors help more than another person's? Correct − Zero is the second contrast. It asks: does injection help at all?

**Runs.** Farhan ran all 24 runs on the Utah cluster (RTX PRO 4000 Blackwell 24 GB, code `8127259`, transformers backend). The development cohort is 200 people (seed 42). The holdout is the other 1,858 people. Settings were frozen before the holdout and did not change. The full report is `docs/psii_findings.md`.

| Model | Correct | Shuffled | Zero | Correct − Shuffled [95% CI] | Correct − Zero [95% CI] |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 53.97 | 54.14 | 56.82 | −0.17 [−0.49, +0.16] | −2.85 [−3.14, −2.55] |
| Qwen3-1.7B | 57.55 | 57.69 | 60.30 | −0.13 [−0.46, +0.22] | −2.75 [−3.12, −2.37] |
| Qwen3-4B | 56.26 | 56.92 | 65.59 | −0.66 [−1.35, +0.03] | −9.33 [−9.87, −8.79] |
| Qwen3-8B | 54.65 | 54.66 | 64.07 | −0.01 [−0.77, +0.76] | −9.42 [−10.06, −8.80] |

Holdout, N=1,858, pp. Figure B shows both cohorts. The development cohort (N=200) gave the same answer with wider intervals. For 8B, 4B, 1.7B and 0.6B, Correct − Shuffled was +0.84, +0.93, −0.47, −0.17 (all include 0). Correct − Zero was −7.85, −8.77, −3.76, −3.48 (all exclude 0).

**Pooled N=2,058 (used in the paper's Table 1 and Figure 3a).** PSII settings were fixed before both cohorts, so the two cohorts pool without selection. The participant mean is a plain mean, so the pooled value is (200 × development + 1,858 × holdout) / 2,058. Correct: 53.86, 57.52, 56.36, 54.81. Shuffled: 54.03, 57.68, 56.86, 54.74. Zero: 56.77, 60.37, 65.63, 64.08 (0.6B, 1.7B, 4B, 8B). Correct − Zero: −2.91, −2.85, −9.28, −9.27. Correct − Shuffled: −0.17, −0.16, −0.51, +0.07. The pooled values have no bootstrap CIs. Quote the holdout CIs above.

**Why injection hurts.** The injection is large compared with the hidden state. At the deepest tier the median injection/hidden-norm ratio is 0.33 (0.6B), 0.37 (1.7B), 0.57 (4B) and 0.59 (8B). For comparison, Jay's 8B steering passed his format gate at a ratio of about 0.12 and failed at 0.23. In the 4B and 8B PSII runs, 8–11% of replies are cut off. The scorer finds no matching option in 19,238 (4B) and 31,709 (8B) choice fields, against 519 and 77 in the Zero runs. All 8 PSII runs fail the format gate. 1.7B Zero and 0.6B Zero pass it. 8B Zero and 4B Zero fail it only on the slider question QID290, which has nothing to do with injection.

**What we did not test.** We did not tune the coefficient or the noise on the development cohort. Any later setting change must be chosen on the development cohort only, not on these holdout numbers.

## Task level (descriptive)

Figure C shows two task × model heatmaps:

- Grounding − human retest. Two tasks are far below humans at every size: pricing (−34 to −41 pp) and absolute vs relative savings (−26 to −28 pp).
- PSII Correct − Zero, holdout. The largest losses are on outcome bias (8B −28), less is more (4B −25, 8B −22) and false consensus (0.6B −23).

These are descriptive only. Do not present a single task as a confirmed effect.

## Context

- Giving every person the most common human answer for each field scores 74.39% under v6 (74.34% on held-out halves). This is above every model and condition in this file and in Jay's results. The script for this baseline is not in the repo yet.
- Grounding and PSII use the persona information in different ways, but neither shows a person-specific signal. In the September runs, grounding gave a more human-like spread of answers than zero-shot. With a weak individual signal, that spread moves answers away from the most common answer, and the metric punishes this.

## Deviations from the Toubia et al. protocol

1. **Scoring:** v6 gives zero credit to unreadable replies. Toubia et al. drop them. Anchoring uses pooled wave 1–3 deciles.
2. **Persona source:** grounding uses `persona_summary` (wave 1–3 trait scores). We do not use `persona_text`, because it contains the wave-4 answers to the evaluated questions.
3. **Elicitation:** grounding asks one scored column per call with chain-of-thought and a 512-token cap. Jay's Empty and Full ask one question per call without chain-of-thought (64-token cap for multiple choice). So grounding − Empty mixes the persona effect with the elicitation effect.
4. **PSII settings:** coef 2.0 and σ=0.3 come from the PSII paper (Qwen2.5-7B). We did not calibrate them for Qwen3. PSII runs on the transformers backend, because vLLM has no forward hooks.
5. **Environments:** grounding ran on a Colab A100 (vLLM), PSII on RTX PRO 4000 cards (transformers), Jay's baselines on an A100 (vLLM). Cohorts also differ (2,058 vs 1,858). Compare across methods with care.

## Figures and captions

| File | Caption |
|---|---|
| `figA_accuracy_by_method.pdf` | Twin-2K accuracy by persona method and Qwen3 size. Empty and Full text are matched A100 prompting baselines (N=2,058). Grounding is rich self-report grounding (N=2,058, error bars = 95% participant-bootstrap CI). PSII Correct injects the person's own demographic vectors, and Demographic prompt (PSII Zero) uses the same prompt with no injection (holdout N=1,858). The dotted line is human wave-4 test–retest accuracy (81.73%). |
| `figB_psii_contrasts.pdf` | PSII paired contrasts with 95% participant-bootstrap CIs, development (N=200) and holdout (N=1,858). Left: Correct − Shuffled (own vs another person's vectors). Every interval includes 0. Right: Correct − Zero (injection vs the same demographic prompt without injection). Every interval excludes 0. |
| `figC_task_heatmaps.pdf` | Task-level results (descriptive). Left: grounding accuracy minus human retest accuracy per task, N=2,058. Right: PSII Correct − Zero per task, holdout N=1,858. Values are percentage points. |

## Notebooks and files

- `notebooks/colab/twin2k_persona_enrichment_a100.ipynb`: grounding generation and scoring on the Colab A100 (campaign `colab-a100-v2`).
- `notebooks/colab/twin2k_psii_a100.ipynb`: PSII smoke test on the Colab A100. The full PSII runs followed `docs/psii_runbook.md`.
- `notebooks/final_analysis/grounding_psii_paper_results.ipynb`: all tables and figures above (CPU, reads committed summaries only).
- `results/colab-a100-v2/<run_id>/scoring_v6/`: grounding metadata and task summaries.
- `results/final_analysis_{dev200,holdout}-mentor-psii-v1/`: PSII tables.
- `results/paper_summary/grounding_psii_v1/`: exported tables, figures (PNG, PDF) and `paper_key_numbers.json`.

Per-person files and person IDs are not in the repo.
