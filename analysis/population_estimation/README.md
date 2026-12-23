# Population estimation: A9 / PPI

## Released GPT-4.1-mini predictions

[Notebook 29](notebooks/29_twin2k_gpt41mini_ppi_v6_cpu.ipynb) uses notebook 25's estimator on the released GPT-4.1-mini predictions. With 100 labels, the effective sample size is **107.33** (95% item-bootstrap CI 105.77–109.05). No matched Empty run is available to isolate the persona's contribution.

Run on a CPU in Colab or set `TWIN2K_OUTPUTS` to the local equivalent of `MyDrive/twin2k-baselines/outputs/`. The only input is [notebook 28](../../evaluation/identity_sensitivity/notebooks/28_twin2k_gpt41mini_identity_sensitivity_rho_cpu.ipynb)'s `gpt41mini_identity_sensitivity_v1/inputs/gpt41mini_v6/gpt41mini_all_field_scores.csv.gz`. The notebook verifies the hash and 71.7123% V6 accuracy before estimating the 118 non-anchoring items.

The [five-model comparison](results/gpt41mini_v6/ppi_summary.csv) embeds Full results from [notebook 25](results/full_empty_a100_v6/ppi_summary.csv). Source row order differs, so the same seed selects different labeled respondents across models. Reordering GPT rows to match Qwen3-8B Full gave 1.0714× versus 1.0733× in the saved run. See the [per-item estimates](results/gpt41mini_v6/per_item.csv) and [run report](results/gpt41mini_v6/ppi_report.json) for details.

## Clean A100 Full / Empty analysis: notebook 25

Start with [notebook 25](notebooks/25_twin2k_ppi_full_empty_a100_v6_cpu.ipynb) for population estimation using the current clean Waves 1–3 Full-text and matched Empty A100 field scores. This CPU-only notebook performs no inference or rescoring. It reads eight existing V6 field-score CSVs, validates their individual accuracies against the matched baselines, and checks identical Full/Empty truths for all 193,464 participant-field keys per model.

Its saved completed report uses N=2,058, 118 scalar items (excluding anchoring), 100 labeled respondents, and 50 splits per item (seed 0), with `ppi-python==0.2.3`. ESS is the squared ratio of human-only to PPI interval widths using 90% intervals. The separate summary uncertainty uses 2,000 item-bootstrap resamples (seed 0), yielding 95% intervals; the Full−Empty contrast pairs items.

| Model | Full ESS gain | Empty ESS gain | Full − Empty ESS gain |
|---|---:|---:|---:|
| Qwen3-0.6B | 1.001392× | 1.000000× | +0.001392 |
| Qwen3-1.7B | 1.002640× | 1.000000× | +0.002640 |
| Qwen3-4B | 1.006402× | 1.001629× | +0.004773 |
| Qwen3-8B | 1.010300× | 1.002474× | +0.007825 |

These values are transcribed from the saved notebook output; the integration did not rerun the analysis. All four saved paired item-bootstrap intervals for Full−Empty exclude zero, but gains are small in magnitude. PPI bias is approximately 2.65% across sizes, close to the humans-only estimate. Avoid describing the gains as exactly zero or conflating these item-level contrasts with participant-level identity swaps.

PPI drops missing truths or unreadable numeric predictions per item; it does not retain V6's zero-credit handling for those predictions in the population estimator. All 118 candidate items were used in every saved analysis. The report records input hashes, truth checks, individual-accuracy checks, and successful PDF font/plot-data checks.

The notebook's A9 source hash (`6277f0e0499647752b6853fdaa8fbfd9013f1aebeafc55eb9c9b6757a5b88f8b`) matches [the retained A9 notebook](notebooks/A9_rectification.ipynb). Its estimator behavior is preserved while the input campaign changes. Inputs remain external under `/content/drive/MyDrive/twin2k-baselines/outputs/`. The notebook's aggregate exports (`population_estimation/full_empty_a100_v6/` on Drive) are imported byte-for-byte in [results/full_empty_a100_v6/](results/full_empty_a100_v6/): summary, Full−Empty contrast, per-item and per-task tables, acceptance and font checks, timings, the report JSON and figures. They contain no person-level rows. The historical A9 files are documented below.

### Paper figure 5

[scripts/plot_fig5.py](scripts/plot_fig5.py) draws the paper's Fig. 5 from the imported `per_task/` tables and `ppi_summary.csv`, without re-estimating anything. Its default (Full, Qwen3-8B) writes `results/full_empty_a100_v6/fig5_paper_full_8b.pdf`, the figure used in the paper; `--condition` and `--model` select other panels. It needs only matplotlib.

## Historical truncated-text campaign

[The original A9 notebook](notebooks/A9_rectification.ipynb) and [original result documentation](results/README.md) remain available for provenance. Source: `origin/a9-rectification`, commit `a0989b9`. Do not mix their estimates with the clean A100 Full/Empty campaign above.

### Integration from main

PR #3 merged this work into `main` at `9f2b9c6`. On 2026-11-18, all ten notebook/result/support files added by that PR were checked byte-for-byte against the files already imported here from `a0989b9`; every file matched. No second result copy or replacement campaign was needed. The import manifest retains the original source commit and hashes.

| Original PR location | Canonical location here |
|---|---|
| `A9_rectification.ipynb` | [notebooks/A9_rectification.ipynb](notebooks/A9_rectification.ipynb) |
| `results/a9_rectification/` | [results/](results/) — summary CSV/JSON, four per-item tables, figure, original report, and requirements |

The legacy `results/a9_rectification/` paths remain compatibility links. The PR's raw-field-score exclusions were already covered; its `persona_generations*.json` exclusion was added during reconciliation. Original scientific inputs and comparison limitations below remain unchanged.

The four-model analysis uses N=2,058 and 118 scalar items, with `persona_text_8k_truncated` inputs. These are not the matched A100 full-transcript baseline runs. Model-size ESS gains range from about 1.001× to 1.021×; keep the human-only comparator, pilot size, repeated splits, and item-bootstrap uncertainty attached to those estimates.

Input field-score CSVs are external. Confirm their clean persona source, scorer, and run provenance before treating this as evidence about the final methods. The earlier single-input [template](<../../archive/population_analysis/A9_(Template).ipynb>) is archived separately.
