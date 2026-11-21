# Results index

This index points to the results and figures in this branch. Each study has a write-up under `docs/`. Its files are under `outputs/<study>/`.

## Personal LoRA, final 200-person campaign (Qwen3 0.6B, 1.7B, 4B, 8B)

![Personal LoRA: loss check, own vs stranger adapter, adapter vs no adapter](outputs/lora-paper-figures-20261120/fig_lora_identity.png)

| Size | Own − stranger adapter (pp) | Own adapter − no adapter (pp) | Stranger − own loss (nats/token) |
|---|---|---|---|
| 0.6B | +0.15 [−0.47, +0.76] | +3.45 [+2.79, +4.10] | +0.015 [+0.005, +0.023] |
| 1.7B | +0.90 [−0.09, +1.89] | −1.44 [−2.52, −0.37] | +0.041 [+0.026, +0.055] |
| 4B | +0.63 [−0.47, +1.73] | −1.15 [−2.18, −0.11] | +0.072 [+0.056, +0.089] |
| 8B | **+1.71 [+0.63, +2.75]** | −0.55 [−1.67, +0.59] | +0.056 [+0.041, +0.072] |

- **Registered contrasts:** the first two columns, for each model. The loss check was added after the 0.6B benchmark result was seen.
- **Intervals:** 95% paired participant-bootstrap intervals (10,000 resamples).
- **Reference points:** every condition scores below the lookup floor (75.17), and human retest on these 200 people is 82.03.

| What | Where |
|---|---|
| Full write-up | [docs/LORA_RESULTS_ALL_MODELS.md](docs/LORA_RESULTS_ALL_MODELS.md); consolidated version: [docs/LORA_RESULTS_COMPREHENSIVE.md](docs/LORA_RESULTS_COMPREHENSIVE.md) |
| Protocol and commands | [docs/LORA.md](docs/LORA.md); 80GB migration: [docs/LORA_A10080_MIGRATION.md](docs/LORA_A10080_MIGRATION.md) |
| Paper figures (PDF and PNG), LaTeX section and appendix, preview | [outputs/lora-paper-figures-20261120/](outputs/lora-paper-figures-20261120/); figure script: [scripts/make_lora_paper_figures.py](scripts/make_lora_paper_figures.py) |
| Score, contrast, task and correlation tables | [outputs/lora-cross-model-analysis-001/tables/](outputs/lora-cross-model-analysis-001/tables/) |
| Per-participant grader outputs (12 runs) | [outputs/lora-cross-model-analysis-001/inputs/](outputs/lora-cross-model-analysis-001/inputs/) |
| Quick-look figures | [outputs/lora-cross-model-analysis-001/figures/](outputs/lora-cross-model-analysis-001/figures/) |
| Support-loss check (summary, per-person own loss, integrity check) | [outputs/lora-loss-check-06b-17b-20261119/](outputs/lora-loss-check-06b-17b-20261119/) and [outputs/lora-loss-check-4b-8b-20261118/](outputs/lora-loss-check-4b-8b-20261118/) |
| Frozen protocol, participant IDs, campaign summary | [outputs/lora-final-analysis-20261115/](outputs/lora-final-analysis-20261115/) |
| Cohort selection and timestamped monitoring | [outputs/lora-final-paper-holdout-n200-001/](outputs/lora-final-paper-holdout-n200-001/), [outputs/lora-cohort-reconciliation-20261110-001/](outputs/lora-cohort-reconciliation-20261110-001/) |

**Not in the repository:** the 800 trained adapters (several GB), raw generations, and per-person loss records (`people/<pid>.json`). They are in the `twin2k-lora` Google Drive folder. Ask the folder owner for access.

## Zero-shot, grounding and PSII (full 2,058-person cohort)

See [repair/README.md](repair/README.md) for the corrected full-cohort runs.

## From-scratch structured predictor

The write-ups are [docs/SCRATCH_BEHAVIOR.md](docs/SCRATCH_BEHAVIOR.md), [docs/SCRATCH_BEHAVIOR_RESULTS.md](docs/SCRATCH_BEHAVIOR_RESULTS.md) and [docs/SCRATCH_BEHAVIOR_FOLLOWUPS.md](docs/SCRATCH_BEHAVIOR_FOLLOWUPS.md). The run outputs are not committed, because they include model checkpoints and raw prediction dumps.
