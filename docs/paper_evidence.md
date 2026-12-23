# Paper evidence map

| Paper component | Source | Status |
|---|---|---|
| Full / Empty baselines | [`methods/text_persona/results`](../methods/text_persona/results/README.md) | Matched A100 scored outputs imported (Table 1 text baselines) |
| Released GPT-4.1-mini / random / human benchmarks | [Notebook 24](../evaluation/notebooks/24_twin2k_gpt41mini_and_random_frozen_v6_rescore_cpu.ipynb) | Saved completed N=2,058 V6 field-level rescore; GPT raw text unavailable; exact random expectation primary; external exports needed |
| Grounding replication | `methods/grounding`; [Notebook 26](../methods/grounding/notebooks/26_twin2k_qwen3_summary_a100_v3_generation_and_scoring.ipynb) and [Notebook 27](../analysis/cross_method/notebooks/27_twin2k_qwen3_summary_a100_v3_paper_analysis_cpu.ipynb) | Four sizes imported; matched A100 per-field Summary baseline and paired Grounded − Summary saved at all four sizes; per-field run outputs imported; identity controls remain |
| Participant-vector identity contrasts | `methods/participant_vectors` | Four sizes imported; 0.6B sensitivity exception |
| PSII identity contrasts | `methods/psii` | Four sizes imported; format failures and environment differences |
| Population-prior floor / person skill | [`evaluation/population_prior`](../evaluation/population_prior/README.md) | Floor and variants recomputed with V6 (75.53); per-task comparison mixes campaigns; [v3](../evaluation/population_prior/results/population_prior_v3) uses A100 Empty, Full and Summary |
| Decodability and positive controls | Participant-vector diagnostics and amendments | Preserve model-specific scope and failed controls |
| Distributional fidelity score (DFS), appendix table | [Scoring script](../scripts/dfs.py) and [aggregate scores](../results/paper_summary/dfs_v1/dfs.csv) | The CSV includes all 15 scores. Recomputing the four PSII port scores requires participant-level predictions from the September `merged122` runs, which are unavailable in this repository. |
| Population estimation | [Notebook 25](../analysis/population_estimation/notebooks/25_twin2k_ppi_full_empty_a100_v6_cpu.ipynb) and [notebook 29](../analysis/population_estimation/notebooks/29_twin2k_gpt41mini_ppi_v6_cpu.ipynb) | [Five-model comparison](../analysis/population_estimation/results/gpt41mini_v6/ppi_summary.csv) with 95% item-bootstrap intervals. Only Qwen3 has matched Empty predictions. |
| Heterogeneity | No implementation folder yet | Dedicated analysis pending |
| Identity sensitivity / attribution ratio ρ | [`evaluation/identity_sensitivity`](../evaluation/identity_sensitivity/README.md) | Recomputed on all A100 runs with same-question strangers (V6); Empty ι = 0; GPT-4.1-mini ρ 0.042 (notebook 28) |
| Personal LoRA (own / stranger / no adapter, support-loss check) | [`methods/lora`](../methods/lora/README.md) | 200-person final campaign and loss checks imported from `lora-shared-personal`; per-participant grader outputs in `outputs/lora-cross-model-analysis-001` |
| Pipeline audit | `archive/matrix_repair`, method diagnostics, evaluation tests | Evidence imported; unified audit/checklist pending |

Build final tables and figures only from explicitly selected run artifacts. A confidence interval containing zero supports no detected advantage, not automatic equivalence.

For heterogeneity, task-level method summaries alone do not establish preservation of between-person or subgroup variation. Define estimands, input run IDs, cohorts, and uncertainty before adding the implementation under `analysis/`.
