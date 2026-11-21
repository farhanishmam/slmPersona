# LoRA paper figures (2026-11-20)

Made by [`scripts/make_lora_paper_figures.py`](../../scripts/make_lora_paper_figures.py). The figures use the draft's style: Okabe-Ito colours, with bluish green (#009E73) for the weights channel. Each figure is saved as a PDF with embedded TrueType fonts and as a 300 dpi PNG.

The script reads every LoRA value from saved outputs and checks the values against `docs/LORA_RESULTS_ALL_MODELS.md` and the loss-check summaries before it draws anything. Nothing was re-run.

## Paper integration

- [`results_with_lora.tex`](results_with_lora.tex) replaces the Results **and Attribution to the Pipeline block** pasted on November 20. It inserts LoRA after RQ3 and before RQ4, preserves existing labels and unrelated author comments, and narrows nearby blanket identity claims to the tested steering interventions. [`results_with_lora.patch`](results_with_lora.patch) shows the exact changes.
- Upload `fig_lora_identity.pdf` into the manuscript's `figures/` directory. The replacement source uses that path, consistent with the other figures in the pasted source.
- Add [`appendix_lora_results.tex`](appendix_lora_results.tex) after the manuscript's existing appendices. It contains full numerical tables, settings, diagnostic scope, hardware caveats, and protocol deviations. Its `app:lora` label resolves references in the main section. It requires `booktabs`, already used by the supplied source.
- [`section_5_4.tex`](section_5_4.tex) contains only the new subsection, for selective insertion instead of replacing the supplied block. Set `\lorafiguredir` to `figures` when using it in that project. Do not insert both versions.
- Figure, subsection, and appendix numbering are automatic. Existing population references retain `sec:rq4` and `fig:population`; its subsection becomes 5.5. Do not hard-code the new figure number.
- [`lora_section_preview.pdf`](lora_section_preview.pdf) is a standalone reading preview of the new section and appendix, not a compilation of the full AAAI manuscript. The original manuscript's other figure assets and preamble are not included locally.
- The abstract, introduction, Section 7, and conclusion were not part of the supplied block. When integrating, qualify their broad "unused" claims and acknowledge the positive 8B LoRA identity contrast without claiming an improvement over base.

Revised figure estimates and intervals are unchanged. Saved-data checks pass; only labels, captions, and manuscript prose were revised. Originals are backed up under `/private/tmp/lora-figures-before-review-20261120`.

| Figure | Width | Suggested place |
|---|---|---|
| `fig_lora_identity` | 7.0 in | Main text, weights-channel result |
| `fig_lora_scores` | 3.33 in | Appendix, population-reference context |
| `fig3a_with_weights` | 3.45 in | Descriptive cross-channel overview; not a channel ranking |
| `fig_lora_tasks` | 3.33 in | Appendix, next to Table 6 |
| `fig_lora_loss_details` | 7.0 in | Appendix, loss check |

## What is registered

- **Registered** (`final_protocol.json`, frozen 2026-11-10), for each model:
  - own − stranger adapter (primary);
  - own adapter − no adapter (secondary);
  - pointwise 95% intervals, with no multiplicity correction.
- **Loss check:** a post hoc addition after the 0.6B benchmark result was seen. Its design and reading rule were fixed before any loss outcome was computed; it was not part of the original registered benchmark protocol.
- **Post hoc:** everything else, including:
  - stranger's adapter − no adapter;
  - task rows;
  - the lookup population reference;
  - every comparison across sizes.
- **Lines between sizes:** none are drawn, because the trend across sizes was not registered.
- **§ marks 0.6B,** which trained at learning rate 2e-4. The other sizes used 4e-4, so size and learning rate are confounded.

## Draft captions

**fig_lora_identity.** Personal LoRA adapters on 200 held-out people.
- **(a)** Teacher-forced answer-token loss on held-out Waves 1–3 support questions that neither adapter trained on; no benchmark questions are used. Positive values indicate lower loss with the person's own adapter.
  - Filled points average clean answer-example–donor pairs within each person, then average across the 200 people. They pool 10 strangers (the benchmark's registered donor plus nine seeded extras), and their intervals exclude zero at every size. This contrast was fixed before any loss-check outcome was computed.
  - Hollow points use only the registered donor on its clean questions. Their intervals exclude zero only at 4B. The pooled and single-donor checks therefore use different comparison sets.
- **(b)** On the benchmark, own minus stranger adapter is positive at every size. Its interval excludes zero only at 8B: +1.71 [+0.63, +2.75].
- **(c)** Own minus no-adapter estimates are negative at 1.7B, 4B and 8B: −1.44, −1.15 and −0.55 points. The intervals exclude zero at 1.7B and 4B; the 8B interval [−1.67, +0.59] includes zero. Stranger minus no-adapter estimates are negative at all three sizes and their intervals exclude zero. At 0.6B, both adapters raise accuracy by about the same amount (+3.45 and +3.29). Own adapter − no adapter is registered; stranger's adapter − no adapter is post hoc.

Bars are pointwise 95% paired participant-bootstrap intervals (10,000 replicates), without multiplicity correction. The loss check is a post hoc addition after the 0.6B benchmark result was seen; its design and reading rule were fixed before any loss outcome was computed. Loss and benchmark panels measure different outcomes on different questions, and the benchmark uses one frozen donor per person. Intervals condition on the saved adapters and donor assignments. § 0.6B used learning rate 2×10⁻⁴; the other sizes used 4×10⁻⁴.

**fig_lora_scores.** Accuracy of the 200-person LoRA cohort with no adapter, the person's own adapter, and a stranger's adapter. Every condition scores 9.7 to 18.0 points below a post hoc lookup population reference (75.17). For each item, the lookup predicts the median answer, or the most common answer for binary items, among 1,108 other participants who saw the same version of the question. When fewer than 10 of them saw that version, it uses the item-level statistic instead. The lookup uses these other participants' benchmark answers, which LoRA training withheld: it has a different supervision budget and is a population reference, not a matched competitor. It is scored on the same 200 people. Human retest on these people is 82.03 and is shown as a reference rather than a strict ceiling. The gap between references is not a decomposition of person-specific information. Bars are pointwise 95% participant-bootstrap intervals for the model scores; dashed lines show reference point estimates. § 0.6B used learning rate 2×10⁻⁴; the other sizes used 4×10⁻⁴.

**fig3a_with_weights.** Descriptive overview of persona effects in accuracy points, with the weights channel added. Rows above the gap are transcribed from the draft. The adapter rows are the registered LoRA contrasts on 200 held-out people. Cohorts, supervision, contrasts and evaluation protocols differ across channels: the vector rows use all 2,058 people and selected injection strengths, the reasoning rows remain provisional, and LoRA is a supervised extension. These unmatched comparisons do not establish a ranking of channels. Cells show point estimates, not uncertainty intervals.

**fig_lora_tasks.** Own minus stranger adapter by task, in points (n = 200), sorted by the observed 8B effect. Post hoc and descriptive; cells show point estimates only. All 17 taskwise 8B pointwise 95% intervals include zero, including the largest estimate, Denominator neglect: +9.0 [−0.5, +18.5]. Intervals are available in `../lora-cross-model-analysis-001/tables/task_effects.csv`. An asterisk marks the ten tasks with one scored field per person, where one person moves the task mean by up to 0.5 points. Omitting the largest observed task leaves an aggregate point estimate of +1.25; this descriptive calculation does not establish the significance of that reduced-task effect. § 0.6B used learning rate 2×10⁻⁴; the other sizes used 4×10⁻⁴.

**fig_lora_loss_details.**
- **(a)** Loss on each person's 25 held-out Waves 1–3 questions.
  - The own-adapter loss is the validation loss recorded at training time. The check reproduced it within 10⁻⁶ for all 200 people at every size.
  - The no-adapter loss is derived as the mean own-adapter loss plus the mean gap between no adapter and own adapter.
  - The 1.7B base model starts from a much higher loss than the other sizes.
- **(b)** On clean answer-example–donor pairs, base − own loss equals (base − stranger loss) + (stranger − own loss). Each segment is the corresponding mean difference divided by the mean base − own loss reduction; 95–99% is the base − stranger term. The darker segment is the own-adapter advantage relative to the pooled strangers. These ratios are an arithmetic decomposition of loss reduction, not a causal attribution or a proportion of learned personality. The ratio uses mean differences across participants, not a mean of participant-level ratios. The 1.7B ratio is small partly because its no-adapter loss is high, so comparisons across sizes require caution.
- **(c)** Participant-average win rate: within each person, the fraction of clean answer-example–donor pairs for which own-adapter loss is lower, counting ties as half a win; these rates are then averaged equally over 200 people. There are 10,542 pairs per size (39–69 per person), not 10,542 unique questions or independent participants. Bars are pointwise 95% participant-bootstrap intervals (10,000 replicates). The dashed line is a 50% reference.

§ 0.6B used learning rate 2×10⁻⁴; the other sizes used 4×10⁻⁴.

## Do not mix these numbers

- **Population references.** The lookup reference (75.17) and the human retest (82.03) are for this 200-person cohort. The paper's floor (75.53), retest (81.73) and random baseline (59.17) are for all 2,058 people and use a different statistic. Never draw the LoRA scores against those values. The lookup also uses benchmark-answer supervision withheld from LoRA training.
- **Fig. 3a transcription.** The existing rows of `fig3a_with_weights` were copied from `md_acja (2).pdf`. If the draft's Fig. 3a changes, update the `rows` list in the script.
- **Task asterisks.** `fig_lora_tasks` marks every task with `n_fields == 1` (ten tasks). The `single_field` column in `task_effects.csv`, and the asterisks in `LORA_RESULTS_ALL_MODELS.md`, cover only three of those ten.
- **Per-person loss records.** These are on Drive (`people/<pid>.json`) and are not downloaded. So no figure links each person's loss gap to their benchmark gap.
