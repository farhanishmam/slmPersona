# Shared and personal LoRA experiments

This branch adds two experiments to the existing frozen v6 evaluation. It does not contain trained adapters or new empirical results. Start with the small Colab smoke configuration before increasing the sample or training steps.

## Research questions and controls

| Condition | Adapter | Prompt information | Purpose |
|---|---|---|---|
| `empty` | None | No participant profile | Base-model control for personal adapters |
| `profile` | None | Bounded, non-evaluation persona profile | Matched control for the shared adapter |
| `shared` | One adapter trained on other participants | Same bounded profile as `profile` | Does learning across people improve use of persona context? |
| `personal` | Adapter trained on this participant | No profile | Does the person's training data improve held-out predictions? |
| `shuffled` | Another evaluation participant's adapter | No profile | Is a personal-adapter effect specific to identity? |

Primary contrasts are `shared − profile`, `personal − empty`, and `personal − shuffled`. All conditions are evaluated on exactly the same selected participants and questions, with the same base-model revision, backend, GPU, dtype, decoding, and scorer. The profile condition is a short, deterministically selected question/answer profile, **not** the published full-text-persona condition. Historical vLLM/L40S results are contextual references, not matched controls for these Transformers/Colab runs.

## What is trained

LoRA freezes the pretrained model and trains small low-rank weight updates. The starting configuration targets Qwen's `q_proj` and `v_proj` projections with rank 8, alpha 16, dropout 0.05. This is ordinary LoRA, not quantized QLoRA. Training loss applies to assistant-answer tokens only; prompt and padding tokens are masked.

The shared adapter trains on non-evaluation questions from the training-participant split. Each example receives a bounded profile from other non-evaluation questions for that participant; the target question is removed from its own context. Validation participants are separate from training and test participants.

Each personal adapter trains independently on that participant's non-evaluation questions. A question-group split holds out some of those questions for validation. Personal adaptation may therefore read the test participant's allowed persona data, but never their evaluation-question answers. This measures within-person adaptation; the shared adapter measures generalization to participants absent from its training.

## Leakage boundaries

- The only adaptation source is `wave_split`'s `wave1_3_persona_json`. Do not train on `full_persona`, the Wave-4 responses, or the v6 benchmark targets.
- Evaluation QuestionIDs are excluded globally from training, validation, and persona profiles.
- Participant splits are seeded before applying a pilot participant cap. Increasing a pilot cap cannot reshuffle the original train/validation/test identities.
- The manifest records split identities, source and output hashes, excluded questions, and deviations. Training verifies the bundle hashes before loading a model. Colab also records `data/raw/download_manifest.json` with the pinned repository, revision, and per-file SHA-256 values; existing downloads are verified before reuse.
- Use validation loss to choose hyperparameters. Inspect the frozen test scores only after fixing those choices. A four-person, two-step smoke run verifies plumbing; it is not an experiment result suitable for reporting.
- Overlength examples are reported and the training job fails if their fraction exceeds the configured tolerance. Prompts are not silently truncated. Evaluation likewise rejects requests that exceed its context limit.

## Evaluation protocol

`src/score_v6.py` uses the team's `corrected_official_anchor_pooling_parser_v6`. The target is the held-out Waves 1–3 answer field `wave4_Q_wave1_3_A`; `wave4_Q_wave4_A` is the human retest comparator. This deliberately preserves the repository's benchmark direction, even though other uses of Twin-2K may target Wave 4.

Binary/categorical fields use exact agreement; numeric/ordinal fields use normalized distance; anchoring estimates use pooled decile distances. Unparseable answers receive zero credit. Field means form task scores, each of 17 tasks has equal participant weight, and participants have equal cohort weight. Confidence intervals use 10,000 participant bootstrap replicates, seed 42. Condition contrasts are paired by participant. Anchor decile cut points remain the frozen benchmark's full-cohort pooled values.

A participant subset has its own human retest mean. Do not present the full-cohort 81.73% human score as that subset's measured benchmark. Missing generation records are an incomplete run, not missing observations to silently omit.

## Run on Colab

1. On your Mac, package the current source; no GitHub push is needed:

   ```bash
   python3 scripts/package_lora_colab.py --out /tmp/slmPersona-lora-colab.zip
   ```

2. Upload `notebooks/colab/twin2k_lora_shared_personal.ipynb` to Colab. Set a GPU runtime. The notebook initially uses Qwen3-0.6B, four evaluation participants, at most 512 shared training examples, 64 shared validation examples, and two optimizer steps per adapter.
3. Before running cell 2, open Colab’s Files sidebar (folder icon), click Upload, and select `slmPersona-lora-colab.zip`. Wait for the upload to finish, then run cell 2. If Colab renamed the file, set `LOCAL_SOURCE_ZIP` to its exact path. The cell reports each setup stage and reuses Drive’s saved `source.zip` when present. Continue setup and review the generated manifest. Code, data, bundles, adapters, checkpoints, and outputs are persisted under one Google Drive campaign directory. The exact source archive is hashed; replacing its code requires a new campaign.
4. Set `TRAIN_ENABLED=True` to execute the two training cells. The notebook validates the selected GPU before training. Follow the active Colab Resources panel for consumption; runtime availability and compute-unit rates are not fixed by this pipeline.
5. After fixing the configuration, set `EVAL_ENABLED=True` and execute evaluation. The five conditions are generated and scored together. Training and evaluation enable switches default to false so Run All does not begin model work unexpectedly. The separate `RESUME_TRAINING` and `RESUME_EVALUATION` switches also default to false. A connected GPU runtime may still consume units while idle; disconnect it when finished.

Do not replace the smoke configuration with a large sweep until one real GPU run has completed and its parser failures, source hashes, adapter identities, and output coverage have been inspected.

## Equivalent command-line workflow

Use a separate Python environment. `requirements-lora.txt` pins direct dependencies; it is not a complete transitive lock and is distinct from the older vLLM environment. The notebook builds an isolated Python 3.11 environment and checks the installed packages.

```bash
python -m pip install -r requirements-lora.txt

python -m src.lora_data \
  --wave-dir data/raw/wave_split/chunks \
  --out experiments/lora-smoke/bundle \
  --seed 42 --limit-test-participants 4 \
  --max-shared-train-examples 512 --max-shared-validation-examples 64
```

The notebook fetches all `wave_split` chunks and the mapping from dataset revision `f883165a3026fde855dfd448e0cd16443ab257b6`. All participants are needed for the frozen scorer's anchor thresholds, even when adapting only a small subset.

Resolve the base-model revision once, record the full commit SHA, and use it in every following command. Replace `MODEL_COMMIT_SHA` below with that SHA; a mutable name such as `main` is not accepted as an experimental revision.

```bash
python -m src.lora_train \
  --bundle experiments/lora-smoke/bundle --mode shared \
  --output experiments/lora-smoke/adapters \
  --model Qwen/Qwen3-0.6B --revision MODEL_COMMIT_SHA --dry-run

python -m src.lora_train \
  --bundle experiments/lora-smoke/bundle --mode shared \
  --output experiments/lora-smoke/adapters \
  --model Qwen/Qwen3-0.6B --revision MODEL_COMMIT_SHA --max-steps 2

python -m src.lora_train \
  --bundle experiments/lora-smoke/bundle --mode personal \
  --output experiments/lora-smoke/adapters \
  --model Qwen/Qwen3-0.6B --revision MODEL_COMMIT_SHA --max-steps 2

python -m src.lora_eval \
  --bundle experiments/lora-smoke/bundle \
  --adapters experiments/lora-smoke/adapters \
  --output experiments/lora-smoke/evaluation \
  --model Qwen/Qwen3-0.6B --revision MODEL_COMMIT_SHA \
  --wave-dir data/raw/wave_split/chunks \
  --mapping data/raw/LLM_simulation_results/wave4_formatted_to_catalog_mapping.json \
  --conditions empty profile shared personal shuffled --max-context 8192
```

Training writes `adapters/shared/adapter` and `adapters/personal/<pid>/adapter`, with configuration and completion metadata in each adapter's parent directory. Each personal adapter starts from the same frozen base; training is not continued from the prior person's adapter.

## Twenty-person development confirmation

The next personal-LoRA development stage uses 20 additional people across
Qwen3 0.6B, 1.7B, 4B and 8B. It compares three fixed settings:
3 epochs at `2e-4`, 5 epochs at `2e-4`,
and 3 epochs at `4e-4` (rank 8, seed 42). These are 240 training targets.
Selection uses mean per-person support-validation loss. This stage does not
generate or score the final identity benchmark. Development bundles omit
`eval/` artifacts, and `src.lora_eval` rejects them.

The 2026-11-09 plan uses a separate LoRA development cohort because the
paper's original ID file remains unavailable. The explicit
`--cohort-source independent_lora` mode ranks eligible original-validation
participants by SHA256 of `study + ':' + pid` and selects the first 20,
without consulting outcomes. Previously used personal-pilot and
shared-validation participants are excluded. The same frozen 20 are used
for all models and configurations. `cohort.json` records the selection and
all tuning participants who must be excluded from final LoRA evaluation.
The original dataset partitions remain unchanged. This cohort must be
reported as a separate LoRA split, not the paper's original cohort.

The standalone notebook is
`notebooks/colab/twin2k_lora_development_confirmation.ipynb`. It verifies a
packaged source snapshot, installs pinned dependencies, prepares the cohort,
checks tokenization, and starts a detached runner with progress saved to
Drive. Its ten-hour limit stops new jobs after the active fit finishes;
continuation validates and skips completed fits.

```bash
python -m src.lora_development \
  --drive-root /content/drive/MyDrive/twin2k-lora \
  --study lora-development-independent-001 \
  --cohort-source independent_lora \
  --prepare-only
```

The final evaluation cohort is not frozen by this development run. Before
benchmark generation, freeze the model settings and select evaluation
participants independently of outcomes, excluding every recorded tuning
participant. Development losses alone do not establish identity recovery.

### Original paper cohort provenance

A remote-branch audit on 2026-11-08 fetched and examined all five current
origin branches, plus local branches and relevant history:

| Remote branch | Audited commit | Cohort evidence |
| --- | --- | --- |
| `main` | `aa96989139b3f5c3b9553cd86bbde4c928333467` | Original vector-steering cohort consumers |
| `vector-steering` | `30c3198a7e2b845dddd1d4c3169db660b2ebbcbc` | Original development and holdout notebooks |
| `a9-rectification` | `a0989b9c4ef688989420c3384d0cecf65c6d3693` | Same vector-steering cohort consumers |
| `pipeline/matrix-fix-reruns` | `e00082ff57454651532308e51f9a1965c6d00ab9` | Separately sampled PSII development cohort |
| `farhan` | `de60c08c28e4e93ee9acb9cab4d2ddf5fe44ff65` | Separate PSII cohort and aggregate results |

The original cohort is referenced by
[`05_twin2k_qwen3_8b_participant_vector_alpha_sweep_n200_a100.ipynb`](https://github.com/farhanishmam/slmPersona/blob/30c3198a7e2b845dddd1d4c3169db660b2ebbcbc/notebooks/qwen3_8b_alphasweep/05_twin2k_qwen3_8b_participant_vector_alpha_sweep_n200_a100.ipynb)
and checked against a frozen checksum by
[`06_twin2k_qwen3_8b_alpha4_holdout1858_and_pooled2058_a100.ipynb`](https://github.com/farhanishmam/slmPersona/blob/30c3198a7e2b845dddd1d4c3169db660b2ebbcbc/notebooks/qwen3_8b_alphasweep/06_twin2k_qwen3_8b_alpha4_holdout1858_and_pooled2058_a100.ipynb).
Their recorded input is:

```text
/content/drive/MyDrive/twin2k-vector-qualification/artifacts/layer_selection/shared/layer_selection_cohort_n200_seed42.json
file SHA256: eb5ad48121dc86d321083f0f04472287acbc1baef857732fcb9b311971ae2631
internal payload SHA256: 6293536eef473faedf6155f42b002b55002626f63b8d119bd4c4ff552bf3bf86
```

The exact 200-member list and its original sampling recipe were not found in
the audited Git content or accessible connected Drive. The notebook constructs
the paper's 1,858-person holdout as the exact complement of that list. Seed 42
alone does not recover it. In particular,
[`src/psii.py`](https://github.com/farhanishmam/slmPersona/blob/de60c08c28e4e93ee9acb9cab4d2ddf5fe44ff65/src/psii.py#L192)
explicitly documents that its PSII cohort has different members from Jay's
Drive cohort. Do not describe that cohort or a new split as the original
paper cohort.

The default `--cohort-source paper` mode requires the original JSON and verifies its bytes,
membership, seed and dataset revision before preparing a campaign. The
`--paper-cohort` argument can point to an exact copy at another location.
It records prior personal and shared-validation tuning participants for
exclusion review, and leaves the final LoRA evaluation cohort unfrozen.
It never silently falls back to an independent cohort. Independent mode
requires a separate campaign name. Existing pilot outputs remain intact.

If the exact file becomes available, a separate paper-aligned campaign can
be prepared using the packaged source and pinned LoRA environment:

```bash
python -m src.lora_development \
  --drive-root /content/drive/MyDrive/twin2k-lora \
  --paper-cohort /path/to/layer_selection_cohort_n200_seed42.json \
  --prepare-only
```

Preflight checks the frozen data, cohort and environment, then tokenizes every
selected training and validation example with all four pinned tokenizers.
Removing `--prepare-only` runs the fixed development queue. Its progress and
per-target logs are saved in the campaign directory; partial targets require
explicit `--resume` and a complete compatible checkpoint.

## Registered 200-person final evaluation (2026-11-10)

Jay subsequently supplied the exact original development-cohort file; both
checksums above match. The completed independent LoRA development campaign has
240 fits: 20 people, four models, and three candidate settings. Final recipes
use three epochs, learning rate `2e-4` for Qwen3-0.6B and `4e-4` for Qwen3-1.7B,
4B and 8B, selected by mean participant validation loss before benchmark scoring.

The new evaluation cohort excludes Jay's 200 development participants and all
84 recorded LoRA tuning participants. Their union contains 278 people, leaving
1,780 eligible participants. Select 200 by sorting the eligible IDs on
`SHA256("lora-final-paper-holdout-n200-001:42:" + pid)` and taking the first 200.
The frozen cohort and original development inputs are stored separately from
source under the campaign's `inputs/` directory. This is a registered subset of
the paper holdout; it is not the full 1,858-person evaluation or the old LoRA
random test split.

`src.lora_final` verifies that selection, the completed development evidence,
the pinned dataset, source archive and environment before training 800 new
personal adapters. It permits personal-only evaluation across the old split
labels without creating shared-training artifacts. All benchmark question IDs
remain excluded from support training and validation. Final-person support
losses never select settings or checkpoints.

For each model, all 200 adapters must validate before matched `empty`,
`personal` and `shuffled` generation begins. The same seeded stranger
derangement is used for all four models. The unchanged v6 grader scores each
recipient against their own targets. The primary contrast is personal minus
shuffled; personal minus empty is secondary. Report all four models, pointwise
95% participant-bootstrap intervals (10,000 replicates, seed 42), and the lack
of multiplicity adjustment. No identity-recovery conclusion follows from the
development losses alone.

Build the immutable source archive with `scripts/package_lora_colab.py`, then
embed it and the frozen inputs using `scripts/build_lora_final_notebook.py`.
The resulting `notebooks/colab/twin2k_lora_final_n200.ipynb` runs on the matching
A100 40GB runtime. Each invocation has a ten-hour work budget, stopping between
fits or generation requests. The notebook supervises the actual worker and
saves progress in Drive. Runtime termination can still interrupt work;
inspect the saved state before explicitly resuming with the original archive.

## Disconnects and resumption

Choose a new campaign/output for a changed dataset, split, training configuration, or source snapshot. Completed adapters are validated against their recorded model, bundle, mode, participant, file hashes, training settings, and environment, then skipped on notebook reruns. They are not overwritten.

In Colab, set `TRAIN_ENABLED=True` and `RESUME_TRAINING=True` to continue incomplete targets. The notebook chooses the highest-numbered complete checkpoint separately for each target; the trainer still verifies all resume constraints. If resumption is disabled, an incomplete target stops with an actionable message.

For explicit command-line resumption, use `--resume-from-checkpoint <target>/checkpoints/checkpoint-N` together with the original training arguments. Personal resume requires `--pid <pid>` and handles one target at a time. Resume checks require the same recorded data, model revision, parameters, code, dependencies, and GPU environment. If there is no complete checkpoint, start that target in a fresh output root rather than mixing partial state. Colab can assign a different GPU after reconnecting, so resumption is conditional, not guaranteed.

In Colab, set `EVAL_ENABLED=True` and `RESUME_EVALUATION=True`. The equivalent command-line evaluation supports explicit `--resume` after an interruption and validates the run identity before reusing outputs. Reuse the original source archive, campaign, bundle, model SHA, and configuration. Do not regenerate the bundle merely because the runtime disconnected. A bundle directory without its final manifest is treated as an incomplete preparation: preserve it and choose a fresh campaign. A dataset file whose SHA-256 differs from its recorded pinned snapshot also stops rather than being overwritten.

## Deviations and limitations

This is a supervised-adaptation study, unlike the existing zero-shot baseline. Its bounded profile differs from the published full-persona prompt. Shared and personal training expose different information in different ways, so their direct difference is not a pure test of adapter architecture. The Transformers backend and Colab hardware also differ from historical baseline environments. Pilot caps and shortened training are logged exploratory choices. No claim of improvement should be made until matched, complete runs have been evaluated. Local CPU tests and small CPU training checks do not validate Colab GPU compatibility, memory limits, or compute-unit consumption; the actual GPU smoke run remains necessary.

## Local validation (2026-10-28)

- Full repository suite: 138 passed, five historical-fixture tests skipped because the separate v6 replay fixture was not downloaded.
- Real dataset preparation: all 2,058 participants split before selecting a four-person pilot; 512 shared training and 64 shared validation examples.
- Real Qwen3-0.6B tokenizer at revision `c1899de289a04d12100db370d81485cdf75e47ca`: all pilot examples fit 8,192 tokens, with zero overlength exclusions (largest shared example: 2,574 tokens).
- Tiny randomly initialized CPU model: actual shared and personal training, frozen-base checks, adapter save/reload, and independent-person reset passed. This is not training the production Qwen checkpoint.
- Five-condition mock generation on real held-out questions completed through v6. Explicit resume preserved all raw response files. Mock scores are not research results.
- Full-cohort human retest reproduced `0.8173166441179647` exactly. The frozen scorer was not modified.
- Notebook code syntax, source archive hashes, and installed dependency compatibility checked. A real Colab CUDA run is still required.

References: [Twin-2K dataset](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500), [LoRA paper](https://arxiv.org/abs/2106.09685), [PEFT quicktour](https://huggingface.co/docs/peft/v0.17.0/en/quicktour), [Qwen3 in Transformers 4.57.1](https://huggingface.co/docs/transformers/v4.57.1/en/model_doc/qwen3).
