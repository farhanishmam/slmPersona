# slmPersona

Does a digital twin predict someone's survey answers more accurately when it uses the right person's data? We test this on [Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500) with Qwen3 models from 0.6B to 8B. We compare persona prompts, expert reflections, activation steering, and personal LoRA adapters. We also evaluate the benchmark's released GPT-4.1-mini predictions.

## Interpreting participant-level outputs

> **All participant-level predictions and expert reflections are synthetic model outputs derived from the publicly available Twin-2K-500 dataset.** Generated interpretations may be inaccurate and should not be treated as verified characteristics, psychological assessments, or statements made by the original participants.

The field-level scoring tables use the dataset's participant IDs (`pid`) so researchers can reproduce paired comparisons. In these tables, `model_prediction` is the model's answer. The columns `wave13_truth` and `wave4_response` contain the participant's original and retest answers, respectively.

The [reflection cache](reflections/) and [pilot run logs](runs/) include generated text linked to participant IDs. Some scoring diagnostics also retain unparseable replies. We withhold personal LoRA adapter weights because they may memorize individual responses.

Twin-2K-500 was released by [Toubia et al. (2025)](https://arxiv.org/abs/2505.17479) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We map the survey responses to benchmark fields, pair them with model predictions, and compute scores. Please cite the dataset when reusing these results.

## Methods

Start with the [paper evidence map](docs/paper_evidence.md) to find the runs behind each result, or the [reproduction guide](docs/reproduction.md) to run the code.

| Method | Entry point | Imported evidence | Remaining comparison issues |
|---|---|---|---|
| Full / Empty text personas | [text_persona](methods/text_persona/README.md) | [Matched A100 participant-level scores](methods/text_persona/results/README.md) at all four sizes | Earlier campaigns used different settings |
| Expert-reflection grounding | [grounding](methods/grounding/README.md) | Grounded and matched per-field Summary scores at all four sizes | The [identity control](evaluation/identity_sensitivity/README.md) matches predictions by question and context. The stranger can vary by field. |
| Participant vectors | [participant_vectors](methods/participant_vectors/README.md) | Block selection, steering strength, holdout results and the [8B all-block scan](methods/participant_vectors/results/README.md#8b-all-block-reanalysis-notebook-29) | The 0.6B run failed the strict quality check. Pooled results include development participants. |
| Demographic injection | [psii](methods/psii/README.md) | Own, shuffled and zero-vector controls for the PSII port | The profile stays in the prompt. All eight injected development and holdout runs failed the format check. |
| Personal LoRA | [lora](methods/lora/README.md) | Own, stranger and no-adapter scores for 200 held-out participants, plus the support-loss check | Learning rates and hardware differ across sizes |

Check the [experiment registry](experiments/registry.csv) and [comparison rules](analysis/cross_method/README.md) before comparing runs. Cohorts, prompts, inference backends and hardware vary across campaigns.

## Repository map

```text
slmPersona/
├── methods/                         # Each method owns its implementation and evidence
│   ├── text_persona/                # Full / Empty prompting baselines
│   ├── grounding/                   # Expert reflections and reasoning
│   ├── participant_vectors/         # Persona-derived activation steering
│   │   └── notebooks/               # Model-size folders, diagnostics, and required amendments
│   ├── psii/                        # Demographic injection; includes method-owned scripts
│   └── lora/                        # Personal LoRA documentation and original code paths
├── evaluation/                      # Shared scoring contract across methods
│   ├── scoring/                     # Canonical V6 core and pipeline adapter
│   ├── notebooks/                   # Released GPT-4.1-mini / random benchmark replication (24)
│   ├── identity_sensitivity/        # Question-matched shuffles and attribution ratios
│   ├── population_prior/            # Population-prior floor scripts and V6 results
│   └── pending_metrics.md           # Person-skill specification
├── analysis/                        # Analyses that consume method results
│   ├── cross_method/                # Comparison notebook, report, tables, and figures
│   ├── paper_figures/               # Scripts for paper figures
│   └── population_estimation/       # Prediction-powered inference (PPI) for Qwen3 and GPT-4.1-mini
├── experiments/                     # Run registry, source hashes, and relocation manifests
│   ├── registry.csv                 # Imported / validated / comparison-ready status
│   ├── cohorts.md                   # Participant-set alignment requirements
│   └── environments.md              # Hardware/backend provenance requirements
├── scripts/                         # Command-line utilities documented in scripts/README.md
│   ├── data/                        # Fetch and audit benchmark inputs
│   ├── evaluation/                  # Scoring fixtures, validation, and V6 tables
│   ├── analysis/                    # Reports, exports, and diagnostics
│   ├── repair/                      # Historical matrix-question repair tools
│   ├── runtime/                     # Backend checks and colab/ campaign tools
│   └── repository/                  # Organization integrity audit
├── tests/                           # evaluation/, methods/, infrastructure/, and golden fixtures
├── docs/                            # Reproduction, paper evidence, and compatibility checklist
├── archive/                         # Historical campaigns and superseded implementations
├── src/                             # Shared execution harness plus legacy import links
├── prompts/                         # Shared templates plus links to grounding templates
├── container/                       # Shared deployment dependency specifications
├── config.yaml                      # Pipeline defaults for new runs
├── sagemaker_*.py                    # Shared deployment entry and submission code
└── results/, repair/, notebooks/     # Legacy compatibility paths
```

## Evaluation and results

- [Evaluation](evaluation/README.md) covers V6 scoring, regression tests and the released GPT-4.1-mini and random benchmarks.
- [Population prior](evaluation/population_prior/README.md) compares the item-median baseline with leave-one-out and retest variants.
- [Identity sensitivity](evaluation/identity_sensitivity/README.md) measures how accuracy changes when answers are reassigned among respondents who saw the same question and context.
- [Distributional fidelity](scripts/dfs.py) measures how closely simulated populations reproduce human response distributions across 104 binary and ordinal items. See the [scores reported in the appendix](results/paper_summary/dfs_v1/dfs.csv).
- [Population estimation](analysis/population_estimation/README.md) compares Qwen3 Full and Empty runs with released GPT-4.1-mini predictions. Only Qwen3 has matched Empty predictions.
- [Cross-method analysis](analysis/cross_method/README.md) documents grounding and PSII comparisons. The [archive](archive/README.md) preserves earlier campaigns and superseded notebooks.

## Compatibility and contributing

Run commands from the repository root. Existing notebooks and deployment scripts use compatibility links in `src/`, `scripts/`, `prompts/`, `results/`, `repair/` and `notebooks/colab/cli/`. Preserve these links until callers have migrated and tests and deployment packaging pass. See the [compatibility checklist](docs/compatibility.md), [script index](scripts/README.md) and [tests](tests/README.md).

[LoRA](methods/lora/README.md) provenance checks depend on the original paths and file hashes for code, notebooks, tests and outputs. The [experiment records](experiments/README.md) document run identities and source checksums. Preserve these when integrating results and keep new private data out of tracked files.
