# Population estimation: A9 / PPI

Start with [the completed notebook](notebooks/A9_rectification.ipynb) and [original result documentation](results/README.md). Source: `origin/a9-rectification`, commit `a0989b9`.

The four-model analysis uses N=2,058 and 118 scalar items, with `persona_text_8k_truncated` inputs. These are not the matched A100 full-transcript baseline runs. Model-size ESS gains range from about 1.001× to 1.021×; keep the human-only comparator, pilot size, repeated splits, and item-bootstrap uncertainty attached to those estimates.

Input field-score CSVs are external. Confirm their clean persona source, scorer, and run provenance before treating this as evidence about the final methods. The earlier single-input [template](<../../archive/population_analysis/A9_(Template).ipynb>) is archived separately.
