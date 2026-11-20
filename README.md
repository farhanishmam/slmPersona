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

Imported means the work is available here. It does not mean every result is ready for every cross-method comparison. See the [experiment registry](experiments/registry.csv) and [comparison rules](analysis/cross_method/README.md).

## Repository map

```text
slmPersona/
├── methods/                         # Each method owns its implementation and evidence
│   ├── text_persona/                # Full / Empty prompting baselines
│   ├── grounding/                   # Expert reflections and reasoning
│   ├── participant_vectors/         # Persona-derived activation steering
│   │   └── notebooks/               # Model-size folders, diagnostics, and required amendments
│   └── psii/                        # Demographic injection; includes method-owned scripts
│                                    # Future LoRA work belongs in methods/lora/ (not created yet)
├── evaluation/                      # Shared scoring contract across methods
│   ├── scoring/                     # Canonical V6 core and pipeline adapter
│   ├── notebooks/                   # Released GPT-4.1-mini / random benchmark replication (24)
│   ├── population_prior/            # Population-prior floor scripts and V6 results
│   └── pending_metrics.md           # Person-skill specification
├── analysis/                        # Analyses that consume method results
│   ├── cross_method/                # Comparison notebook, report, tables, and figures
│   └── population_estimation/       # Clean A100 Full/Empty PPI (25) and historical A9 results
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

## Adding the forthcoming LoRA method

A contributor will integrate a LoRA-based method; its training and personalization design are not yet specified. Start with a self-contained `methods/lora/` folder in a dedicated branch/PR, following this layout only where files are needed:

```text
methods/lora/
├── README.md             # Method definition, execution sequence, controls, results, limitations
├── src/                  # Training, adapter loading, and inference implementation
├── scripts/              # Method-specific preparation, training, and evaluation entry points
├── configs/              # Recorded training/inference settings and dependency specifications
├── notebooks/            # Optional experiments and analysis notebooks
└── results/              # Small scored summaries with original run IDs and provenance
```

Recommended integration sequence:

1. **Document the actual method first.** Specify whether adapters are per-person or shared, what personal information they encode, how they are selected at inference, and the training objective. Record the base-model revision, LoRA settings, training data/splits, seeds, package versions, and GPU/backend. Keep held-out evaluation answers out of training and tuning.
2. **Import the method independently.** Keep its code, prompts if needed, configurations, and scripts inside `methods/lora/`; put tests in `tests/methods/lora/`. Preserve existing notebooks and raw generations. Store large adapter checkpoints and private training/raw-output artifacts externally, recording their locations and checksums rather than committing weights or participant data.
3. **Define identity controls appropriate to the design.** If adapters are per-person, compare own versus stranger adapters and an adapter-disabled condition while holding the prompt/backend fixed. If adapters are shared, document where identity enters and swap that input instead. Treat comparisons with Full / Empty as separate baseline comparisons; record any remaining personal information in each control.
4. **Use the shared V6 scorer.** Preserve raw replies, and add a tested adapter to `evaluation/scoring/` only if the output schema requires one. Avoid another independently maintained scoring core. Keep method-specific parsing logic explicit and validate it against shared fixtures.
5. **Register the runs before adding comparisons.** Add original run IDs, source commits, data/model/checkpoint hashes, cohort identity, environment, quality status, and artifact locations to `experiments/registry.csv` (extending its schema where needed). Start imported work as `imported`; resolve and document the checks required for each intended comparison before marking it ready. Keep development, holdout, pooled, and sensitivity results distinct.
6. **Integrate comparisons in a follow-up change.** Add accepted LoRA runs to `analysis/cross_method/`, update this method table and `docs/paper_evidence.md`, and record unresolved compatibility issues in `docs/compatibility.md`. Validate any shared dispatcher or deployment changes separately. A method can be merged while its results are still awaiting comparison alignment.

## Navigation

- [Evaluation](evaluation/README.md): canonical V6 scoring, regression tests, and notebook 24's released GPT-4.1-mini / random benchmark replication, and the population-prior floor; pending person-skill work.
- [Cross-method analysis](analysis/cross_method/README.md): imported grounding/PSII synthesis and explicit comparison limitations.
- [Population estimation](analysis/population_estimation/README.md): notebook 25's clean A100 Full/Empty PPI analysis, plus the separate historical truncated-text A9 campaign.
- [Paper evidence](docs/paper_evidence.md): completed evidence, pending analyses, and paper integration.
- [Experiments](experiments/README.md): source commits, file checksums, cohorts, environments, and acceptance status.
- [Archive](archive/README.md): original baseline campaigns, pilot results, amendments, repairs, and superseded notebooks.
- [Reproduction](docs/reproduction.md): execution compatibility and available checks.
- [Scripts by purpose](scripts/README.md): shared utilities, runtime tools, and links to method-owned PSII scripts.
- [Tests](tests/README.md): evaluation, method, and infrastructure checks.

## Integration policy

Merge methods independently. Preserve run identities and raw artifacts, resolve each method's scoring/cohort/environment issues, and explicitly select accepted runs for a comparison. A null or negative result can be comparison-ready; acceptance concerns technical readiness, not support for a hypothesis.

The root `src/`, `scripts/`, `tests/`, `prompts/`, `config.yaml`, and deployment files remain the shared execution harness. Method code and the V6 core have canonical locations in `methods/` and `evaluation/`; compatibility links preserve existing `python -m src.*` commands. The root `results/` paths are compatibility links, not independently maintained result copies. Existing `runs/`, reflection caches, and routing caches retain their original paths.
