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

## alpha selection

alpha = 4 had highest correct - shuffled value at n = 200
see notebooks/qwen3_8b_alphasweep/05_twin2k_qwen3_8b_participant_vector_alpha_sweep_n200_a100.ipynb

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }

</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>alpha</th>
      <th>quality_eligible</th>
      <th>correct_accuracy</th>
      <th>shuffled_accuracy</th>
      <th>zero_accuracy</th>
      <th>correct_minus_shuffled</th>
      <th>correct_minus_zero</th>
      <th>selected</th>
      <th>correct_percent</th>
      <th>shuffled_percent</th>
      <th>correct_minus_shuffled_pp</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.0</td>
      <td>True</td>
      <td>0.645703</td>
      <td>0.644380</td>
      <td>0.64839</td>
      <td>0.001323</td>
      <td>-0.002687</td>
      <td>False</td>
      <td>64.570299</td>
      <td>64.438010</td>
      <td>0.132289</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2.0</td>
      <td>True</td>
      <td>0.647675</td>
      <td>0.644017</td>
      <td>0.64839</td>
      <td>0.003657</td>
      <td>-0.000715</td>
      <td>False</td>
      <td>64.767480</td>
      <td>64.401747</td>
      <td>0.365734</td>
    </tr>
    <tr>
      <th>2</th>
      <td>4.0</td>
      <td>True</td>
      <td>0.646502</td>
      <td>0.641031</td>
      <td>0.64839</td>
      <td>0.005471</td>
      <td>-0.001888</td>
      <td>True</td>
      <td>64.650186</td>
      <td>64.103136</td>
      <td>0.547051</td>
    </tr>
    <tr>
      <th>3</th>
      <td>8.0</td>
      <td>False</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>0.64839</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>False</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>

## alpha = 1 vs. alpha = 4

<style type="text/css">
</style>
<table id="T_e8859" class="dataframe">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_e8859_level0_col0" class="col_heading level0 col0" >condition</th>
      <th id="T_e8859_level0_col1" class="col_heading level0 col1" >participants</th>
      <th id="T_e8859_level0_col2" class="col_heading level0 col2" >accuracy_percent</th>
      <th id="T_e8859_level0_col3" class="col_heading level0 col3" >difference_vs_matched_zero_pp</th>
      <th id="T_e8859_level0_col4" class="col_heading level0 col4" >role</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_e8859_level0_row0" class="row_heading level0 row0" >0</th>
      <td id="T_e8859_row0_col0" class="data row0 col0" >Empty / Zero</td>
      <td id="T_e8859_row0_col1" class="data row0 col1" >2058</td>
      <td id="T_e8859_row0_col2" class="data row0 col2" >65.3621</td>
      <td id="T_e8859_row0_col3" class="data row0 col3" >+0.0000</td>
      <td id="T_e8859_row0_col4" class="data row0 col4" >Canonical no-persona/no-vector baseline</td>
    </tr>
    <tr>
      <th id="T_e8859_level0_row1" class="row_heading level0 row1" >1</th>
      <td id="T_e8859_row1_col0" class="data row1 col0" >Full text</td>
      <td id="T_e8859_row1_col1" class="data row1 col1" >2058</td>
      <td id="T_e8859_row1_col2" class="data row1 col2" >66.1814</td>
      <td id="T_e8859_row1_col3" class="data row1 col3" >+0.8193</td>
      <td id="T_e8859_row1_col4" class="data row1 col4" >Full Waves 1–3 persona prompt</td>
    </tr>
    <tr>
      <th id="T_e8859_level0_row2" class="row_heading level0 row2" >2</th>
      <td id="T_e8859_row2_col0" class="data row2 col0" >Correct vector α=1</td>
      <td id="T_e8859_row2_col1" class="data row2 col1" >2058</td>
      <td id="T_e8859_row2_col2" class="data row2 col2" >64.7999</td>
      <td id="T_e8859_row2_col3" class="data row2 col3" >-0.5622</td>
      <td id="T_e8859_row2_col4" class="data row2 col4" >Original prespecified participant vector</td>
    </tr>
    <tr>
      <th id="T_e8859_level0_row3" class="row_heading level0 row3" >3</th>
      <td id="T_e8859_row3_col0" class="data row3 col0" >Shuffled vector α=1</td>
      <td id="T_e8859_row3_col1" class="data row3 col1" >2058</td>
      <td id="T_e8859_row3_col2" class="data row3 col2" >64.7955</td>
      <td id="T_e8859_row3_col3" class="data row3 col3" >-0.5666</td>
      <td id="T_e8859_row3_col4" class="data row3 col4" >Original shuffled-donor control</td>
    </tr>
    <tr>
      <th id="T_e8859_level0_row4" class="row_heading level0 row4" >4</th>
      <td id="T_e8859_row4_col0" class="data row4 col0" >Correct vector α=4</td>
      <td id="T_e8859_row4_col1" class="data row4 col1" >2058</td>
      <td id="T_e8859_row4_col2" class="data row4 col2" >64.4471</td>
      <td id="T_e8859_row4_col3" class="data row4 col3" >-0.9156</td>
      <td id="T_e8859_row4_col4" class="data row4 col4" >Pooled post-selection participant vector</td>
    </tr>
    <tr>
      <th id="T_e8859_level0_row5" class="row_heading level0 row5" >5</th>
      <td id="T_e8859_row5_col0" class="data row5 col0" >Shuffled vector α=4</td>
      <td id="T_e8859_row5_col1" class="data row5 col1" >2058</td>
      <td id="T_e8859_row5_col2" class="data row5 col2" >64.3866</td>
      <td id="T_e8859_row5_col3" class="data row5 col3" >-0.9761</td>
      <td id="T_e8859_row5_col4" class="data row5 col4" >Pooled post-selection shuffled control</td>
    </tr>
    <tr>
      <th id="T_e8859_level0_row6" class="row_heading level0 row6" >6</th>
      <td id="T_e8859_row6_col0" class="data row6 col0" >Human retest</td>
      <td id="T_e8859_row6_col1" class="data row6 col1" >2058</td>
      <td id="T_e8859_row6_col2" class="data row6 col2" >81.7317</td>
      <td id="T_e8859_row6_col3" class="data row6 col3" >—</td>
      <td id="T_e8859_row6_col4" class="data row6 col4" >Wave-4 human test–retest benchmark</td>
    </tr>
  </tbody>
</table>
