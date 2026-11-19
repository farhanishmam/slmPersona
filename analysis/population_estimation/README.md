# Population estimation: A9 / PPI

Start with [the completed notebook](notebooks/A9_rectification.ipynb) and [original result documentation](results/README.md). Source: `origin/a9-rectification`, commit `a0989b9`.

## Integration from main

PR #3 merged this work into `main` at `9f2b9c6`. On 2026-11-18, all ten notebook/result/support files added by that PR were checked byte-for-byte against the files already imported here from `a0989b9`; every file matched. No second result copy or replacement campaign was needed. The import manifest retains the original source commit and hashes.

| Original PR location | Canonical location here |
|---|---|
| `A9_rectification.ipynb` | [notebooks/A9_rectification.ipynb](notebooks/A9_rectification.ipynb) |
| `results/a9_rectification/` | [results/](results/) — summary CSV/JSON, four per-item tables, figure, original report, and requirements |

The legacy `results/a9_rectification/` paths remain compatibility links. The PR's raw-field-score exclusions were already covered; its `persona_generations*.json` exclusion was added during reconciliation. Original scientific inputs and comparison limitations below remain unchanged.

The four-model analysis uses N=2,058 and 118 scalar items, with `persona_text_8k_truncated` inputs. These are not the matched A100 full-transcript baseline runs. Model-size ESS gains range from about 1.001× to 1.021×; keep the human-only comparator, pilot size, repeated splits, and item-bootstrap uncertainty attached to those estimates.

Input field-score CSVs are external. Confirm their clean persona source, scorer, and run provenance before treating this as evidence about the final methods. The earlier single-input [template](<../../archive/population_analysis/A9_(Template).ipynb>) is archived separately.
