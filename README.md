# slmPersona (vector steering method)

## notebook sequence

1. twin2k_readout_split_layer_selection_v2_rawmax_with_bootstrap_diagnostics_8b.ipynb

- this notebook was used to find which layer was most suitable for injection (ended up using layer 17)

<img width="839" alt="image" src="https://github.com/user-attachments/assets/96e4a252-e2d0-407c-a2bb-d0aef1f0440e" />
<img width="839" alt="image" src="https://github.com/user-attachments/assets/97c51d3d-0a3b-42b2-9c3b-4f7800e4e290" />


2. twin2k_qwen3_8b_block17_full_population_vector_extraction_a100.ipynb

- this notebook extracts the per-participant vectors from the entire 2058 person population

3. twin2k_qwen3_8b_block17_correct_shuffled_zero_generation_a100_v3.ipynb

- this notebook actually generates model responses after vector steering at the specified layer

4. twin2k_qwen3_8b_block17_condition_aware_rescorer_v6.ipynb

- this notebook scores the model responses with the standardized scorer used across all tests (including baselines)

5. twin2k_qwen3_8b_full_vector_comparison_rescorer_v6.ipynb

- this notebook compares results from vector steering with regenerated full-text results (i reran full-text on 8b because i am now using an a100)

## results
 
<img width="764" height="138" alt="Screenshot 2026-09-26 at 6 23 50 PM" src="https://github.com/user-attachments/assets/c1e343dd-f089-416d-a55a-c567fc8582b0" />

### PRESERVED PRIMARY: Correct - Shuffled
Estimate: +0.004412 percentage points

95% paired-bootstrap CI: [-0.121289, +0.131982] pp


### PRESERVED SECONDARY: Correct - Zero
Estimate: -0.562209 percentage points

95% paired-bootstrap CI: [-0.659288, -0.466669] pp


### FULL-TEXT EFFECT: Full - Zero
Estimate: +0.819273 percentage points

95% paired-bootstrap CI: [+0.555742, +1.085611] pp


### VECTOR VS FULL: Correct - Full
Estimate: -1.381482 percentage points

95% paired-bootstrap CI: [-1.655014, -1.109114] pp


Human Wave-4 retest benchmark: 81.731664%

Task-level results below are descriptive only.

<img width="1224" height="426" alt="Screenshot 2026-09-26 at 6 22 49 PM" src="https://github.com/user-attachments/assets/6e89ec35-a7d5-4e79-8bfe-db79f606627b" />
