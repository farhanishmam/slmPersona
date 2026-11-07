# A9 — Post-hoc Statistical Rectification (PPI)

Debiasing **population-level** Twin-2K-500 estimates from persona-conditioned Qwen3 predictions
using Prediction-Powered Inference (PPI/PPI++; Angelopoulos et al. 2023). Run by: Ali Endris.

Reproduce with [`A9_rectification.ipynb`](../../A9_rectification.ipynb) (repo root).

## What this is

For each survey item, PPI combines abundant but biased model predictions with a small human
**pilot** (n = 100) to produce a debiased population mean, and reports an **effective-sample-size
(ESS) gain** — how much extra precision the model's predictions buy beyond the pilot alone.
Run across four Qwen3 sizes (0.6B / 1.7B / 4B / 8B), all 2,058 participants, 118 scalar
(binary/ordinal/numeric) items; the 4 unbounded anchoring items are handled by the upstream
decile scorer and excluded here.

## Results

| Model | Indiv. acc | Naive bias (95% CI) | Rectified bias (95% CI) | ESS gain (95% CI) | mean \|ρ\| |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 57.4% | 45.7% [40.8, 51.8] | 2.66% [2.55, 2.78] | 1.001× [1.001, 1.002] | 0.028 |
| Qwen3-1.7B | 59.7% | 36.5% [32.0, 41.1] | 2.68% [2.56, 2.80] | 1.002× [1.002, 1.003] | 0.027 |
| Qwen3-4B  | 64.2% | 32.2% [28.8, 36.1] | 2.67% [2.55, 2.79] | 1.005× [1.003, 1.007] | 0.046 |
| Qwen3-8B  | 67.4% | 31.1% [27.1, 35.6] | 2.64% [2.53, 2.77] | 1.021× [1.017, 1.026] | 0.120 |

![ESS vs model size](ess_vs_modelsize.png)

**Findings.**
1. **Rectification fixes aggregate bias for free.** Naive (model-only) population bias of 31–46%
   collapses to a constant ~2.7% at every model size — and the worse the model, the more it corrects.
2. **No meaningful efficiency gain.** ESS gain stays ≈ 1.0; even the 8B's 1.02× is marginal, because
   the model–human per-item correlation (ρ ≈ 0.03–0.12) is far below what efficiency gains require.
3. **Individuation scales with size but not enough.** Individual accuracy (57→67%) and ρ rise
   monotonically with model size yet stay well below the 81.7% human test–retest ceiling.

In short: PPI reliably debiases population estimates but does **not** manufacture the individual-level
signal these SLMs lack — an empirical confirmation on Twin-2K-500 of the population-vs-individual
limitation noted by Krsteski et al. (arXiv:2510.11408).

## Files

| File | Description |
|---|---|
| `a9_rectification_table.csv` | Headline per-model table: bias/ESS with 95% bootstrap CIs, accuracy, ρ |
| `a9_rectification_summary.json` | Same, as JSON (incl. run parameters) |
| `per_item/<model>_per_item.csv` | Per-item naive/PPI/classical bias and ESS gain for each model |
| `ess_vs_modelsize.png` | 3-panel figure (bias, ESS, individuation vs size) |

## Method parameters

- Estimator: PPI++ with automatic power-tuning (`lam=None`), human-only CI as the classical baseline.
- Pilot size `n_pilot = 100`, averaged over `n_trials = 50` random pilot/unlabeled splits (seed 0).
- Confidence intervals: item-level bootstrap, `B = 2000` resamples.
- Constant-prediction guard: when a model's item prediction has zero variance, PPI degrades to the
  classical human-only estimate (ESS = 1) rather than dividing by zero.

## Caveats (important)

- **Context: `persona_text_8k_truncated`.** Personas were truncated to the front ~7,000 tokens
  (8,192-token model context), *not* the full ~35k-token persona used by the `baselines` branch.
  These individual-accuracy numbers are therefore a **lower bound** and are **not** directly
  comparable to the full-text persona baseline. The team was informed and accepted this as-is.
- **Scorer.** Predictions were scored with the shared 17-task Twin-2K scorer (the same field-scoring
  used for the empty-persona baseline; it reproduces the baseline's empty-8B figure of 65.36%).
- **Input data not committed.** The raw `all_field_scores_*.csv` files (~18 MB each) are git-ignored
  per repo convention; only the small derived tables above are tracked. Point the notebook's
  `DRIVE_DIR` at your copies to reproduce.
