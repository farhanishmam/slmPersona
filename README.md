# slmPersona

Participant-specific vector steering for Qwen3-0.6B, 1.7B, 4B, and 8B on the Twin-2K benchmark.

The experiment compares three ways of supplying participant information:

- **Full text:** the participant's Waves 1–3 persona text is included in the prompt.
- **Correct vector:** a vector extracted from that participant's persona is injected into the model.
- **Shuffled vector:** a vector from another participant is injected as the identity control.

The no-information controls are **Empty**, the matched A100 empty-persona baseline, and **Zero**, the exact same steering path with a zero vector. All conditions use the frozen `corrected_official_anchor_pooling_parser_v6` scorer and equal-weight aggregation across 17 tasks.

## Main result

The primary causal contrast is **Correct vector − Shuffled vector** on the untouched N=1,858 confirmatory complement. None of the four model sizes established a reliable participant-matching advantage: every 95% participant-paired bootstrap interval includes zero.

| Model | Selected block | Alpha | Correct − Shuffled (pp) | 95% CI (pp) | Result role |
|---|---:|---:|---:|---:|---|
| Qwen3-0.6B | 12 | 1 | +0.129 | [-0.010, +0.262] | Post-hoc technical sensitivity |
| Qwen3-1.7B | 11 | 1 | -0.019 | [-0.233, +0.197] | Confirmatory |
| Qwen3-4B | 8 | 4 | -0.016 | [-0.162, +0.132] | Confirmatory |
| Qwen3-8B | 17 | 4 | +0.008 | [-0.229, +0.241] | Confirmatory |

The 0.6B strict confirmatory analysis failed its frozen zero-invalid-output quality gate because Correct and Shuffled each had one incomplete slider response, affecting different participants. Its displayed estimate scores missing fields as incorrect and must not be described as a successful preregistered confirmatory result. The paired N=1,856 complete-case sensitivity is nearly identical at +0.128 pp.

## Comparison with baselines

Full and Empty are matched A100 baselines over all 2,058 participants. Correct, Shuffled, and Zero are the pooled N=2,058 vector results after the N=200 development cohort was used to select alpha, so those vector accuracies and contrasts are **post-selection descriptive**. Accuracy and differences are percentage points.

| Model | Empty | Full text | Zero | Correct vector | Shuffled vector | Full − Empty | Correct − Zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 56.878% | 59.226% | 56.877% | 57.235% | 57.109% | +2.348 pp | +0.357 pp |
| Qwen3-1.7B | 60.197% | 63.190% | 60.199% | 61.246% | 61.275% | +2.993 pp | +1.047 pp |
| Qwen3-4B | 66.039% | 64.059% | 66.039% | 66.379% | 66.353% | -1.980 pp | +0.340 pp |
| Qwen3-8B | 65.361% | 66.181% | 65.363% | 64.447% | 64.387% | +0.820 pp | -0.916 pp |

The paired-bootstrap Full − Empty baseline effects were:

| Model | Full − Empty (pp) | 95% CI (pp) |
|---|---:|---:|
| Qwen3-0.6B | +2.348 | [+2.195, +2.498] |
| Qwen3-1.7B | +2.993 | [+2.689, +3.289] |
| Qwen3-4B | -1.980 | [-2.194, -1.762] |
| Qwen3-8B | +0.820 | [+0.555, +1.090] |

The common human Wave-4 test–retest benchmark is **81.732%**.

These results show that the vector intervention was not uniformly inert—Correct and Shuffled vectors can both move accuracy relative to Zero—but the matched participant vector did not reliably outperform a shuffled participant vector. Full-text prompting outperformed Empty at 0.6B, 1.7B, and 8B, while the 4B Full-text result was lower than Empty.

## Model-specific diagnostics

| Model | Selected block | Alpha | Semantic control | Strict holdout quality gate |
|---|---:|---:|---|---|
| Qwen3-0.6B | 12 | 1 | Failed | Failed |
| Qwen3-1.7B | 11 | 1 | Failed | Passed |
| Qwen3-4B | 8 | 4 | Passed | Passed |
| Qwen3-8B | 17 | 4 | Passed | Passed |

The semantic controls are diagnostic. Their failures at 0.6B and 1.7B do not turn the near-zero Correct − Shuffled estimates into evidence of equivalence; they limit how confidently the injected directions can be interpreted.

## Notebook organization

- [`notebooks/baselines/empty`](notebooks/baselines/empty): matched A100 Empty generation plus the historical runner and reusable V6 rescorer.
- [`notebooks/baselines/full`](notebooks/baselines/full): matched A100 Full-text generation.
- [`notebooks/baselines/scoring`](notebooks/baselines/scoring): four-model frozen-V6 baseline scoring and Full-versus-Empty comparison.
- [`notebooks/vector_steering/qwen3_06b`](notebooks/vector_steering/qwen3_06b): 0.6B layer selection, diagnostics, alpha selection, and rescue analysis.
- [`notebooks/vector_steering/qwen3_17b`](notebooks/vector_steering/qwen3_17b): 1.7B amended layer/vector pipeline and confirmatory analysis.
- [`notebooks/vector_steering/qwen3_4b`](notebooks/vector_steering/qwen3_4b): 4B layer selection, diagnostics, alpha selection, and confirmatory analysis.
- [`notebooks/vector_steering/qwen3_8b`](notebooks/vector_steering/qwen3_8b): 8B validation, layer selection, vector generation, alpha selection, and confirmatory analysis.
- [`notebooks/final_analysis/23_twin2k_qwen3_vector_steering_final_paper_results_cpu.ipynb`](notebooks/final_analysis/23_twin2k_qwen3_vector_steering_final_paper_results_cpu.ipynb): cross-model paper-facing synthesis used for the tables above.
- [`notebooks/protocol_amendments`](notebooks/protocol_amendments): interrupted runs, failed gates, and documented protocol amendments retained for provenance.
- [`notebooks/optional_diagnostics`](notebooks/optional_diagnostics): supporting analyses that are not part of the primary pipeline.
- [`notebooks/superseded`](notebooks/superseded): replaced or unsuccessful notebook versions.

## Reporting notes

- The primary causal comparison is the N=1,858 Correct − Shuffled holdout result.
- Pooled N=2,058 vector and task-level results are descriptive because N=200 contributed to alpha selection.
- The 0.6B result is a post-hoc technical sensitivity following failure of the strict quality gate.
- Task-level effects are exploratory/descriptive and should not be presented as confirmatory.
