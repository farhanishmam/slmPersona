# Participant-vector results

The [synthesis notebook](../notebooks/analysis/23_twin2k_qwen3_vector_steering_final_paper_results_cpu.ipynb) reads frozen Drive scoring reports and emits tables/figures there. Those external exports were not present as standalone files in the source branch and have not been reconstructed from rounded notebook displays.

Add verified aggregate exports with original run IDs and checksums here. Preserve separate alpha=1 and alpha=4 8B runs, development/holdout/pooled cohorts, and the 0.6B sensitivity exception.

## 8B all-block reanalysis (notebook 29)

[Notebook 29](../notebooks/qwen3_8b/29_twin2k_qwen3_8b_exhaustive_layer_selection_and_vector_extraction_a100.ipynb) completed on 2026-12-20. It reused the original 8B scan’s frozen N=200 cohort, eight neutral readouts and 35 complementary readout splits. The 10,000-permutation max-statistic test covered all 36 blocks. All passed the threshold (c95 = 0.0578).

Block 17 again had the highest differential identifiability (S = 0.9571), followed by blocks 18 (0.9559) and 15 (0.9557). Block 17 ranked first in 99.96% of participant bootstrap samples. This diagnostic did not affect selection.

Notebook 29 re-extracted vectors for all 2,058 participants. It ran no behavioral generation and selected no alpha. Its outputs stay on Drive under `twin2k-vector-qualification/artifacts/persona_vectors_model_specific/8B/exhaustive_all_blocks_v1/`, separate from the original block-17 outputs. The table lists checksums from the saved notebook output.

| Artifact | SHA-256 |
|---|---|
| Selection protocol | `1480a08fd114bfa0e6e235656b378d86ad06748dfa1da18a736794c86575f2be` |
| Extraction identity | `b89988a52fe7f7d0b687ea37ede98a9e3e036f86ca0982cd22ea10b5bfceb495` |
| Selection result (block 17) | `df6cd6e6051a776594764372f181f58ae10e0105317be6378d70cbb71f66e71f` |
| N=200 cohort payload | `6293536eef473faedf6155f42b002b55002626f63b8d119bd4c4ff552bf3bf86` |
| `qwen3_8b_block17_full_population_vectors_fp32.npz` | `81e4ccdbe0b0963067bfe91d265681d6feb39270453b2a7317b03bafe6284d0d` |
| `correct_shuffled_zero_participant_assignments.csv` | `67a3631ad34484eed9853b1b1c2d71a17fe527df26e3fbef514f4a3f3087a4aa` |
| `shuffled_vector_derangement_seed42.json` | `02ce0de74e5171e7626f576d4094eaba5b63c9a1800dd826c2f4c614cb751db5` |

The assignment and derangement checksums equal the original block-17 extraction's. The original vector file's checksum is `1e34d4879d1c8f27fb9558a69ab104cf7575440b7a17e10cb18e720f07f8870b`. Raw-norm median, minimum and maximum agree (2.40383 / 1.64311 / 7.14876), but the two vector files have not been compared element-wise. The behavioral 8B runs used the original file.
