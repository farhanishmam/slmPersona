# Expert-reflection grounding

The model generates four expert reflections from a participant's Waves 1–3 summary, routes each survey item to an expert, then predicts using that reflection and reasoning.

## Execution

Start with [the A100 notebook](notebooks/twin2k_persona_enrichment_a100.ipynb). Method code lives in [src](src) and templates in [prompts](prompts). The shared harness calls these through `src.reflect` and `src.route`.

From the repository root, the existing CLI remains:

```sh
python -m src.run --condition rich_self_report_grounding_summary --backend vllm
python -m src.score_v6 --run-id YOUR_RUN_ID
```

The commands require the prepared dataset, dependencies, and suitable GPU described by the notebook. Run IDs and caches must be preserved.

## Results and limitations

[A100 campaign metadata and task summaries](results/colab-a100-v2) cover all four sizes at N=2,058. The [imported cross-method report](../../analysis/cross_method/docs/grounding_psii.md) describes the results and reply-format audit.

Grounding uses per-column reasoning prompts and a summary persona; Full/Empty use direct per-question prompts. Grounding minus Empty therefore combines several changes.

The matched Summary baseline is [notebook 26](notebooks/26_twin2k_qwen3_summary_a100_v3_generation_and_scoring.ipynb) (campaign `summary-a100-v3`). It reran Summary zero-shot at all four sizes on the A100-SXM4-40GB with the grounded runs' commit (`f424cee`) and package lock, in both per-field (`percol-a100-v3`) and per-question (`perq-a100-v3`; 0.6B reuses `qwen3-0.6b_persona_summary_zero_shot_colab-a100-v2`) formats. Its saved acceptance audit passed for every run: 2,058 people, 193,464 fields, matching provenance. `v6_tables.py` paired each grounded run with its per-field Summary run without `--allow-mixed-env`. The 0.6B per-field run has 13,710 invalid generation records; the other per-field runs have none. Per-field Summary accuracy is 55.43, 62.08, 67.84 and 62.48 for 0.6B, 1.7B, 4B and 8B, within 0.17 points of the September/RTX values. Grounded minus per-field Summary, paired by participant (10,000 replicates), is +5.08 [+4.59, +5.56], −2.60 [−2.95, −2.26], −2.49 [−2.81, −2.16] and +0.47 [+0.05, +0.88]; see [notebook 27](../../analysis/cross_method/notebooks/27_twin2k_qwen3_summary_a100_v3_paper_analysis_cpu.ipynb). The per-field runs' `scoring_v6` outputs and the `v6_tables` pairing are in [results/summary-a100-v3](results/summary-a100-v3), with compatibility links at the Drive layout's `results/` paths; notebook 27's exports are in [analysis/cross_method/results/summary_a100_v3](../../analysis/cross_method/results/summary_a100_v3). Per-field Summary 95% intervals: 55.43 [55.12, 55.73], 62.08 [61.78, 62.38], 67.84 [67.54, 68.15], 62.48 [62.18, 62.79]. All 13,710 zero-credit fields at 0.6B but one come from one slider item (QID290, false-consensus estimates; 1,385 people). The per-question runs' outputs stay on Drive.

The earlier 8B Summary baseline (`qwen3-8b_persona_summary_zero_shot_percol-colab-a100-v2`, 62.47) ran on an RTX PRO 6000 despite its run tag and is superseded by `percol-a100-v3`. Own/stranger/no-person grounding controls are not a completed four-model experiment. Imported cohort means do not establish a person-specific advantage.
