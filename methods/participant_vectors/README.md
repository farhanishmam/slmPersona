# Participant-derived activation vectors

Extract a representation from each participant's clean Waves 1–3 persona, choose a layer without behavioral outcomes, and compare own (Correct), stranger (Shuffled), and exact-zero vectors on the same steering backend.

## Notebook sequence

| Model | Folder | Sequence |
|---|---|---|
| 0.6B | [qwen3_06b](notebooks/qwen3_06b) | 18 extraction → 19 diagnostic → 20 alpha development → amendment 21 strict holdout → 22 sensitivity scoring |
| 1.7B | [qwen3_17b](notebooks/qwen3_17b) | 08 extraction → amendments 09–11 controls → 12 alpha development → 13 holdout |
| 4B | [qwen3_4b](notebooks/qwen3_4b) | 14 extraction → 15 diagnostic → 16 alpha development → 17 holdout |
| 8B | [qwen3_8b](notebooks/qwen3_8b) | fixed-block validation → readout-split selection (blocks 15–30) → full extraction → original generation/scoring → 04 control → 05 alpha development → 06 holdout → 29 all-block reanalysis |

The [four-model synthesis](notebooks/analysis/23_twin2k_qwen3_vector_steering_final_paper_results_cpu.ipynb) reads externally stored scored artifacts. [Diagnostics](notebooks/diagnostics) include trait probes and response-change audits. [Protocol amendments](notebooks/protocol_amendments) remain beside the method because they are required to reproduce the experiment history, including the original 0.6B holdout run. Failed gates and controls remain explicitly labeled; proximity to the method does not turn them into successful results.

## Results and limitations

Selected paper-facing blocks / alphas are 12 / 1, 11 / 1, 8 / 4, and 17 / 4 for 0.6B through 8B.

Notebooks 18, 08 and 14 scanned every block for 0.6B, 1.7B and 4B, respectively. The [original 8B scan](notebooks/qwen3_8b/twin2k_readout_split_layer_selection_v2_rawmax_with_bootstrap_diagnostics_8b.ipynb) selected block 17 from blocks 15–30. [Notebook 29](notebooks/qwen3_8b/29_twin2k_qwen3_8b_exhaustive_layer_selection_and_vector_extraction_a100.ipynb) later confirmed block 17 in an outcome-blind scan of all 36 blocks. See the [scan results and vector checksums](results/README.md#8b-all-block-reanalysis-notebook-29).

The N=1,858 Correct−Shuffled intervals all include zero. 0.6B failed its strict quality gate; notebook 22 reports post-hoc missing-as-incorrect and complete-case sensitivities. The other three holdout analyses passed that gate. Pooled N=2,058 results include the alpha-development participants and are descriptive.

The 8B alpha=1 full-population experiment and alpha=4 holdout experiment were separate runs. Both used the original block-17 vectors. Raw generations, vectors, and exported scoring reports are referenced on Drive rather than committed here; the saved notebook outputs are not substitutes for those artifacts.
