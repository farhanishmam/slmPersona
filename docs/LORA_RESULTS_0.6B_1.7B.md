# Personal LoRA results: Qwen3-0.6B and Qwen3-1.7B

Report date: November 12, 2026  
Campaign: `lora-final-paper-holdout-n200-001`

Training, generation, and benchmark scoring are complete for both models. These are real evaluation results (`mock: false`), not smoke tests. This report covers the first two models of the planned four-model study; it does not include Qwen3-4B or Qwen3-8B results.

## Study design

The same 200 participants were evaluated for both models. They form a reproducibly selected subset of the paper's holdout, excluding Jay's original development participants and all recorded LoRA tuning participants. This is not the full 1,858-person paper holdout or the entire Twin-2K dataset.

Each model has 200 personal adapters, trained on each participant's permitted support responses. Benchmark question IDs are excluded from both support training and support validation. The three matched conditions are:

| Condition | Saved label | Meaning |
| --- | --- | --- |
| Base | `empty` | Unadapted model, without a personal adapter or profile. |
| Own adapter | `personal` | Model with the evaluated participant's adapter. |
| Stranger adapter | `shuffled` | Model with a different participant's adapter, scored against the evaluated participant's answers. |

The same frozen stranger assignment is used across models. Each condition contains 12,600 generated responses: 200 participants × 63 question requests. That is **37,800 responses per model**, or **75,600 across these two models**. A response can contain multiple scored fields.

Generation uses greedy decoding with thinking disabled. The frozen v6 grader compares outputs with participants' Wave 1–3 answers; Wave 4 responses provide the human retest benchmark. Scores combine exact agreement and normalized-distance scoring, with equal weight for each of 17 tasks within a participant and equal weight for participants. These percentages are composite benchmark scores, not simply the percentage of responses that exactly match.

## Benchmark scores

Higher is better. Scores are percentages, rounded to two decimal places.

| Model | Participants | Base | Own adapter | Stranger adapter |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 200 | 57.17 | 60.62 | 60.47 |
| Qwen3-1.7B | 200 | 61.42 | 59.99 | 59.09 |

## Paired comparisons

Differences are **percentage points (pp)**. Confidence intervals use 10,000 paired participant-bootstrap replicates with seed 42. They are pointwise 95% intervals, without adjustment for multiple comparisons.

| Model | Comparison | Role | Difference (pp) | 95% CI (pp) |
| --- | --- | --- | ---: | --- |
| Qwen3-0.6B | Own − stranger | Primary: identity-specific benefit | +0.15 | [−0.47, +0.76] |
| Qwen3-0.6B | Own − base | Secondary: overall adaptation benefit | +3.45 | [+2.79, +4.10] |
| Qwen3-1.7B | Own − stranger | Primary: identity-specific benefit | +0.90 | [−0.09, +1.89] |
| Qwen3-1.7B | Own − base | Secondary: overall adaptation benefit | −1.44 | [−2.52, −0.37] |

## Interpretation

**Qwen3-0.6B:** Own-adapter performance improves over base, but its advantage over a stranger adapter is small and its confidence interval includes zero. The improvement over base therefore does not establish recovery of identity-specific behavioral signal.

**Qwen3-1.7B:** The frozen LoRA recipe reduces benchmark performance relative to base. Own adapters have a positive point estimate relative to stranger adapters, but that interval also includes zero. Training and evaluation completed successfully; the negative own-versus-base result is a measured outcome, not a failed training run.

**Across these two models:** Neither primary comparison establishes a clear identity-specific benefit at the reported interval level. This does not prove that the adapters learned no information about participants, nor does it establish equivalence between own and stranger adapters. Separate intervals also do not establish that 1.7B has a stronger identity effect than 0.6B; that would require a direct paired comparison across models.

## Training settings and scope

Settings were selected using the completed development study before final benchmark scoring, then frozen:

| Setting | Qwen3-0.6B | Qwen3-1.7B |
| --- | --- | --- |
| Epochs | 3 | 3 |
| Learning rate | `2e-4` | `4e-4` |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 | 8 / 16 / 0.05 |
| Batch size / gradient accumulation | 1 / 8 | 1 / 8 |
| Maximum sequence length | 8,192 | 8,192 |
| Precision | bf16 LoRA | bf16 LoRA |
| Training seed | 42 | 42 |

This is a supervised personal-LoRA extension of the paper's attribution question: does using the correct person's information improve behavior over using someone else's? Results apply to this cohort, recipe, and benchmark. The study uses one training seed; participant-bootstrap intervals do not measure variation across training seeds. No held-out support-loss diagnostic or weight-space-programming result is included here.

## Source artifacts

The tables reproduce the saved comparison reports; confidence intervals were not recomputed for this document. Full-precision values are available in:

- [Qwen3-0.6B comparison JSON](../outputs/lora-final-paper-holdout-n200-001/monitoring/Qwen3-0.6B-comparison-20261112.json) — SHA-256: `beb6671f262dce58a0bbb888befdde578b806d9fc65e8b5607625c50226b7a01`.
- [Qwen3-1.7B comparison JSON](../outputs/lora-final-paper-holdout-n200-001/monitoring/Qwen3-1.7B-comparison-20261112.json) — SHA-256: `f099097f8cc47d33035a3c6f91657f2294a65ccdbb354bb3b104fcb1ae8758c9`.
- [LoRA protocol documentation](LORA.md#registered-200-person-final-evaluation-2026-11-10).
