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

Grounding uses per-column reasoning prompts and a summary persona; Full/Empty use direct per-question prompts. Grounding minus Empty therefore combines several changes. Summary zero-shot ran on the A100 for 0.6B only (per-question format). The 8B Summary baseline (`qwen3-8b_persona_summary_zero_shot_percol-colab-a100-v2`, per-column format, 62.47 [62.18, 62.78]) ran on an RTX PRO 6000 despite its run tag, so 8B grounded minus Summary (+0.47 [+0.06, +0.88], `final_analysis_8b_grounded_vs_summary_percol/`) crosses GPUs. Own/stranger/no-person grounding controls are not a completed four-model experiment. Imported cohort means do not establish a person-specific advantage.
