# Paper evidence map

| Paper component | Source | Status |
|---|---|---|
| Full / Empty baselines | `methods/text_persona` | Matched A100 scoring notebooks imported; external outputs needed |
| Released GPT-4.1-mini / random / human benchmarks | [Notebook 24](../evaluation/notebooks/24_twin2k_gpt41mini_and_random_frozen_v6_rescore_cpu.ipynb) | Saved completed N=2,058 V6 field-level rescore; GPT raw text unavailable; exact random expectation primary; external exports needed |
| Grounding replication | `methods/grounding`; [Notebook 26](../methods/grounding/notebooks/26_twin2k_qwen3_summary_a100_v3_generation_and_scoring.ipynb) and [Notebook 27](../analysis/cross_method/notebooks/27_twin2k_qwen3_summary_a100_v3_paper_analysis_cpu.ipynb) | Four sizes imported; matched A100 per-field Summary baseline and paired Grounded − Summary saved at all four sizes; per-field run outputs imported; identity controls remain |
| Participant-vector identity contrasts | `methods/participant_vectors` | Four sizes imported; 0.6B sensitivity exception |
| PSII identity contrasts | `methods/psii` | Four sizes imported; format failures and environment differences |
| Population-prior floor / person skill | [`evaluation/population_prior`](../evaluation/population_prior/README.md) | Floor and variants recomputed with V6 (75.53); per-task comparison mixes campaigns; [v2](../evaluation/population_prior/results/population_prior_v2) uses the matched A100 Summary |
| Decodability and positive controls | Participant-vector diagnostics and amendments | Preserve model-specific scope and failed controls |
| Population estimation | [Notebook 25](../analysis/population_estimation/notebooks/25_twin2k_ppi_full_empty_a100_v6_cpu.ipynb) | Saved completed clean A100 Full/Empty analysis across four sizes; external exports needed; older truncated-text A9 kept separately |
| Heterogeneity | No implementation folder yet | Dedicated analysis pending |
| Pipeline audit | `archive/matrix_repair`, method diagnostics, evaluation tests | Evidence imported; unified audit/checklist pending |

Build final tables and figures only from explicitly selected run artifacts. A confidence interval containing zero supports no detected advantage, not automatic equivalence.

For heterogeneity, task-level method summaries alone do not establish preservation of between-person or subgroup variation. Define estimands, input run IDs, cohorts, and uncertainty before adding the implementation under `analysis/`.
