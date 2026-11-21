# Matched A100 baseline results

Scored outputs of the A100 text campaign, from the campaign Drive folder (`MyDrive/twin2k-baselines/outputs/`), as produced by the [four-model scoring notebooks](../notebooks/scoring):

- [full_text_a100/scoring_v6/](full_text_a100/scoring_v6/): Full (Wave 1-3 transcript) at 0.6B, 1.7B, 4B and 8B, with the paired Full - Empty tables
- [empty_text_a100/scoring_v6/](empty_text_a100/scoring_v6/): Empty at the same sizes

Each field-score CSV is stored gzipped (`*all_field_scores.csv.gz`); `experiments/import_manifest.csv` records the SHA-256 of the uncompressed original. The other files are byte-for-byte, with compatibility links at the Drive layout's `results/` paths. Generation ran on A100-SXM4 GPUs (40GB; 1.7B Empty on 80GB), per the generation notebooks' saved outputs; the 8B Full generation notebook was not supplied with outputs.

| Size | Empty | Full | Full - Empty (95% CI) |
|---|---:|---:|---:|
| 0.6B | 56.88 [56.56, 57.19] | 59.23 [58.93, 59.53] | +2.35 [+2.20, +2.50] |
| 1.7B | 60.20 [59.91, 60.49] | 63.19 [62.90, 63.48] | +2.99 [+2.69, +3.29] |
| 4B | 66.04 [65.75, 66.33] | 64.06 [63.74, 64.37] | -1.98 [-2.19, -1.76] |
| 8B | 65.36 [65.06, 65.66] | 66.18 [65.88, 66.48] | +0.82 [+0.55, +1.09] |

These are the paper's Table 1 text baselines. The earlier L40S campaign remains under `archive/text_persona/pre_a100_results/`.
