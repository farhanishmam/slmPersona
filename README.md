# slmPersona (vector steering method)

## notebook sequence

1. twin2k_readout_split_layer_selection_v2_rawmax_with_bootstrap_diagnostics_8b.ipynb

- this notebook was used to find which layer was most suitable for injection

2. twin2k_qwen3_8b_block17_full_population_vector_extraction_a100.ipynb

- this notebook extracts the per-participant vectors from the entire 2058 person population

3. twin2k_qwen3_8b_block17_correct_shuffled_zero_generation_a100_v3.ipynb

- this notebook actually generates model responses after vector steering at the specified layer

4. twin2k_qwen3_8b_block17_condition_aware_rescorer_v6.ipynb

- this notebook scores the model responses with the standardized scorer used across all tests (including baselines)

5. twin2k_qwen3_8b_full_vector_comparison_rescorer_v6.ipynb

- this notebook compares results from vector steering with regenerated full-text results (i reran full-text on 8b because i am now using an a100)

## results
