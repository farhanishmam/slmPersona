# Identity sensitivity (ι) and attribution ratio (ρ)

[scripts/identity_sensitivity_v6.py](scripts/identity_sensitivity_v6.py) computes, for any scored run, how much accuracy depends on scoring a twin against its own person:

    ι(Y) = A_R(Y) − E[A_R(Y_stranger)]        ρ = ι(twin) / ι(human retest)

A is the frozen V6 cohort accuracy (field scores as `v6_core.score_field`, participant = mean of 17 task means). Results: [results/v1/](results/v1/).

## Why strangers must have seen the same question

Twin-2K-500 shows people different versions of a question: between-subject framing, anchors, conjunction and probability-matching variants (52 of 122 columns are answered by only some people; 1,957 distinct column sets) and person-specific Pricing prices. A plain shuffle pairs people across versions, so it loses accuracy even for a twin with no persona: on the A100 Empty runs a plain 5-seed shuffle gives ι = 0.46–1.45 points (ρ 0.03–0.09), although every Empty twin answers each question identically for everyone. The same artifact inflates the human retest's ι (15.35 points under the plain shuffle).

So each field is compared only with strangers who saw the identical question (same context and question object; the person's own answer is excluded from the match), and the stranger term is the exact expectation over all of them rather than a seeded draw. R keeps the fields with at least one such stranger (192,700 of 193,464; the 764 dropped are Pricing prices shown to one person) and is used for both terms. Accuracy is linear in field scores with fixed weights, so this is the expectation of a whole-person shuffle restricted to matching designs. Under this protocol every Empty run has ι = 0 exactly.

## Results (v1, all A100 runs, N = 2,058)

Human retest ι = 13.32 points.

| Size | Empty | Full | Summary (per-field) | Grounded |
|---|---:|---:|---:|---:|
| 0.6B | 0.000 | 0.005 | 0.005 | **0.009** |
| 1.7B | 0.000 | **0.007** | 0.016 | 0.017 |
| 4B | 0.000 | 0.016 | **0.031** | 0.065 |
| 8B | 0.000 | **0.012** | 0.012 | 0.085 |

Bold marks the best condition by accuracy at each size, the one Table 1 reports.

**GPT-4.1-mini** (released predictions, V6 rescore of notebook 24): ι = 0.564 points, ρ = **0.042**, on the same 192,700 fields (accuracy 71.71; human ι 13.3227, identical to v1). Computed by [notebook 28](notebooks/28_twin2k_gpt41mini_identity_sensitivity_rho_cpu.ipynb), which converts notebook 24's field scores and runs this script unchanged at `b625c1d`; its converted inputs and results (`gpt41mini_identity_sensitivity_v1`) are on Drive under `twin2k-baselines/outputs/`, with hashes in the notebook's saved report.

## Checks the script enforces

- Own-pair scores reproduce every run's saved field scores exactly, and 20,000 sampled stranger pairs per run match `v6_core.score_field`.
- Accuracy on all fields equals the run's participant summary; human accuracy equals the frozen 81.7317.

Inputs: the runs' `*all_field_scores.csv.gz` and `*participant_summary.csv`, plus `data/raw/wave_split` and the Wave 4 mapping (`scripts/data/fetch_data.py`, pinned revision) for field specs, anchor deciles and question versions. The August `scripts/analysis/twin_index.py` measure used the pre-V6 metric and a plain shuffle and is superseded.
