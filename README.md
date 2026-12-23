# slmPersona

How much of a digital twin's behavior comes from its person? This repository compares text personas, expert-reflection grounding, participant-derived activation vectors, and demographic identity injection on Twin-2K-500, across Qwen3-0.6B, 1.7B, 4B, and 8B.

## Compatibility conflicts still need resolution

**The folder migration is complete, but execution-path migration is still in progress.** Canonical method files are separated; legacy commands, tests, deployment code, and frozen notebooks still use compatibility links. These links are temporary integration debt, not duplicate implementations.

- Flat `scripts/*.py` commands link to purpose-specific scripts or `methods/psii/scripts/`.
- Five `src/` modules link to method implementations and shared V6 scoring.
- Root `results/`, `repair/`, and grounding prompt paths link to relocated artifacts/assets.
- `notebooks/colab/cli/` links to `scripts/runtime/colab/` for historical notebook instructions.

Before retiring an alias, migrate its active callers and validate local execution, tests, and deployment packaging. Frozen scientific notebooks retain their original command strings and need a documented legacy execution route. Do not delete aliases simply because their targets have moved. See [the compatibility checklist](docs/compatibility.md).

Scientific comparison conflicts also remain: cohort identities, environments, elicitation differences, external artifacts, and failed quality gates. The [registry](experiments/registry.csv) marks imported evidence; folder placement does not certify comparison readiness.

## Methods

Each method owns its notebooks, implementation where applicable, controls, results, and limitations. Start with its README.

| Method | Entry point | Imported evidence | Remaining comparison issues |
|---|---|---|---|
| Full / Empty text personas | [text_persona](methods/text_persona/README.md) | Four-model matched A100 baseline scoring notebooks | Publish matching per-person outputs; keep older campaign tables separate |
| Expert-reflection grounding | [grounding](methods/grounding/README.md) | Four-model A100 generation, metadata and task summaries | Elicitation differs from direct-answer baselines; identity-swap controls incomplete |
| Participant vectors | [participant_vectors](methods/participant_vectors/README.md) | Four-model layer/alpha selection, holdout and synthesis notebooks | 0.6B strict gate failed; pooled results are descriptive; exported artifacts remain external |
| Demographic injection | [psii](methods/psii/README.md) | Four-model own/shuffled/zero development and holdout tables | Format failures; different GPU/backend and cohort from the other methods |
| Personal LoRA | [lora](methods/lora/README.md) | Four-model own/stranger/no-adapter campaign on 200 holdout people, support-loss check, per-participant grader outputs | 200-person cohort; Transformers+PEFT backend; size confounded with learning rate; code kept at original paths (hash-pinned) |

Imported means the work is available here. It does not mean every result is ready for every cross-method comparison. See the [experiment registry](experiments/registry.csv) and [comparison rules](analysis/cross_method/README.md).

## Repository map

```text
slmPersona/
├── methods/                         # Each method owns its implementation and evidence
│   ├── text_persona/                # Full / Empty prompting baselines
│   ├── grounding/                   # Expert reflections and reasoning
│   ├── participant_vectors/         # Persona-derived activation steering
│   │   └── notebooks/               # Model-size folders, diagnostics, and required amendments
│   ├── psii/                        # Demographic injection; includes method-owned scripts
│   └── lora/                        # Personal LoRA: method README; its code stays at original paths
├── evaluation/                      # Shared scoring contract across methods
│   ├── scoring/                     # Canonical V6 core and pipeline adapter
│   ├── notebooks/                   # Released GPT-4.1-mini / random benchmark replication (24)
│   ├── population_prior/            # Population-prior floor scripts and V6 results
│   └── pending_metrics.md           # Person-skill specification
├── analysis/                        # Analyses that consume method results
│   ├── cross_method/                # Comparison notebook, report, tables, and figures
│   └── population_estimation/       # Qwen3 Full/Empty (25), released GPT-4.1-mini (29) and historical A9 PPI
├── experiments/                     # Run registry, source hashes, and relocation manifests
│   ├── registry.csv                 # Imported / validated / comparison-ready status
│   ├── cohorts.md                   # Participant-set alignment requirements
│   └── environments.md              # Hardware/backend provenance requirements
├── scripts/                         # Shared command-line utilities; see scripts/README.md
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
├── config.yaml                      # Pipeline defaults; not every historical run's configuration
├── sagemaker_*.py                    # Shared deployment entry and submission code
└── results/, repair/, notebooks/     # Legacy compatibility paths; migrate callers before removal
```

The tree shows canonical ownership and the main compatibility surfaces, rather than every file. Original `runs/`, `reflections/`, and `routing/` paths also remain for existing runtime artifacts and caches; newly generated private data must remain outside tracked result summaries.

## LoRA integration

Personal LoRA was integrated from `lora-shared-personal`; see [methods/lora/README.md](methods/lora/README.md). Unlike the other methods, its code, tests, notebooks and outputs stay byte-for-byte at the branch's paths (`src/lora_*.py`, `scripts/lora_*.py`, `tests/test_lora_*.py`, `notebooks/colab/`, `docs/LORA*.md`, `outputs/lora-*/`), because its provenance checks pin repo-relative paths and file hashes. Adapters and raw generations stay external.

## Navigation

- [Evaluation](evaluation/README.md): canonical V6 scoring, regression tests, and notebook 24's released GPT-4.1-mini / random benchmark replication, and the population-prior floor; pending person-skill work.
- [Cross-method analysis](analysis/cross_method/README.md): imported grounding/PSII synthesis and explicit comparison limitations.
- [Population estimation](analysis/population_estimation/README.md) compares Qwen3 Full/Empty PPI (25) with released GPT-4.1-mini predictions (29) and documents the historical A9 campaign separately.
- [Paper evidence](docs/paper_evidence.md): completed evidence, pending analyses, and paper integration.
- [Experiments](experiments/README.md): source commits, file checksums, cohorts, environments, and acceptance status.
- [Archive](archive/README.md): original baseline campaigns, pilot results, amendments, repairs, and superseded notebooks.
- [Reproduction](docs/reproduction.md): execution compatibility and available checks.
- [Scripts by purpose](scripts/README.md): shared utilities, runtime tools, and links to method-owned PSII scripts.
- [Tests](tests/README.md): evaluation, method, and infrastructure checks.

## Integration policy

Merge methods independently. Preserve run identities and raw artifacts, resolve each method's scoring/cohort/environment issues, and explicitly select accepted runs for a comparison. A null or negative result can be comparison-ready; acceptance concerns technical readiness, not support for a hypothesis.

The root `src/`, `scripts/`, `tests/`, `prompts/`, `config.yaml`, and deployment files remain the shared execution harness. Method code and the V6 core have canonical locations in `methods/` and `evaluation/`; compatibility links preserve existing `python -m src.*` commands. The root `results/` paths are compatibility links, not independently maintained result copies. Existing `runs/`, reflection caches, and routing caches retain their original paths.
