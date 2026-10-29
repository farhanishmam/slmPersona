# Corrected pipeline and rerun results

This branch contains the current pipeline implementation and aggregate results
from the completed September 2026 repair campaign. The code was transferred from
`jamieYe0317/twin2k-slm` at `1a25cde` plus the local matrix-repair and durable-output
changes, onto Farhan's existing `twin2k-slm` branch at `1101b72`.

## What changed

Thirty of 122 scored items omitted their matrix row statement when a catalog
entry had row text but no `RowsID`. `src/data.py` now resolves numeric row
suffixes by row position. `src/prompts.py` rejects a matrix item with no row
statement before inference.

The runner can select only those items with `--item-ids-file`, isolate corrected
grounding routes with `--fresh-routing`, and require the original reflection
cache with `--require-cached-reflections --reflection-cache-dir`. The PSII path
uses demographic profiles and seeded hidden-state injection with the original
model-specific vectors. The entry point can verify their hashes from
`psii_vector_manifest.json` instead of regenerating them.

`src/durable.py` uploads each completed person's responses and cost record to
S3 before processing another person. It uses SHA-256 checksums and writes the
final completion marker only after the result snapshots. The runner handles
SIGTERM and an optional deadline by saving partial progress. The entry point
also saves outputs between models and stops on the budget-stop exit code.

`scripts/merge_matrix_repair.py` requires a complete replacement set and verifies
the prompt hashes of both retained and replaced responses. It creates a new
`_merged122` run and recomputes scores without overwriting the original run.
`scripts/collect_psii_continuation.py` additionally checks downloaded batch
digests and final snapshots. Partial results remain explicitly partial.

## Completed results

All rows cover 2,058 people. Each rerun generated 39,114 corrected responses;
each merged result has 193,464 response records. These are benchmark scores
on a 0–100 scale, not simple percent-correct accuracy. The authors' headline
protocol drops unparseable answers; the second score counts attempted but
unparseable answers as zero. The two protocols can rank methods differently.

| Model | Method | Original score | Corrected score | Corrected, failed answers = 0 |
|---|---|---:|---:|---:|
| 0.6B | Zero-shot | 56.48 | 56.36 | 56.21 |
| 0.6B | Grounding | 61.80 | 60.72 | 60.58 |
| 0.6B | PSII | 55.97 | 55.90 | 53.66 |
| 1.7B | Zero-shot | 62.03 | 61.99 | 61.99 |
| 1.7B | Grounding | 60.73 | 61.73 | 61.69 |
| 1.7B | PSII | 64.44 | 64.46 | 60.00 |
| 4B | Zero-shot | 68.46 | 68.01 | 68.01 |
| 4B | Grounding | 63.79 | 64.79 | 64.79 |
| 4B | PSII | 63.75 | 63.60 | 60.45 |
| 8B | PSII | 61.43 | 61.71 | 61.07 |

See [comparison.csv](comparison.csv) and
[psii_comparison.csv](psii_comparison.csv) for full-precision results and run IDs.
There are no completed corrected 8B zero-shot or grounding runs in this campaign.

## Using the updated pipeline

Start with the dataset preparation and grader-validation commands in the root
README. Build processed data with the corrected `src/data.py`; old processed
items can still contain the missing statements. The dataset remains local and
is obtained separately with `scripts/fetch_data.py`.

An example local test without GPU inference:

```bash
python -m pytest -q
python scripts/validate_grader.py
python -m src.run --condition persona_summary_zero_shot --backend mock \
  --personas all --limit-personas 2 --item-ids-file repair/item_ids.json \
  --run-id mock-matrix-repair-example
```

Use a fresh run ID for each real experiment. A targeted rerun uses the same
model, condition, generation settings, participants, and original caches as
the original run, adding `--item-ids-file repair/item_ids.json`. Grounding also
requires corrected routing and the exact original full-cohort reflections.
PSII requires the original vector files for an exact repair comparison.

After all replacement responses are available:

```bash
python scripts/merge_matrix_repair.py --original ORIGINAL_RUN_ID --repair CORRECTED_RUN_ID
```

Check the script's `--help` before use. Raw runs, original caches, and model
vectors are maintained separately from this source update. New account-specific
job requests, credentials, local paths, and execution logs are ignored by Git.

## AWS persistence and historical campaign utilities

Configure your own AWS credentials, role and bucket outside Git. Direct S3
persistence uses `DURABLE_RESULTS_S3_URI`; an optional absolute Unix deadline
uses `RUN_DEADLINE_EPOCH`. The runner leaves five minutes to save before that
deadline. Set an independent SageMaker `MaxRuntimeInSeconds` limit as well.
These controls cap a job's runtime, not an account-wide dollar balance.

The `prepare_matrix_repair.py`, `prepare_psii_continuation.py`,
`watch_matrix_repair.py`, and `collect_psii_continuation.py` scripts preserve the
completed campaign workflow. Their job names and run selections are historical.
The watcher can submit the grounding job; preparation and collection have
different roles. Do not run the historical watcher or submit a prepared request
as a fresh experiment without reviewing its job identifiers and runtime cap.
Preparation/collection also require the corresponding local plans, original
run artifacts, and caches, which are not included in this source update.

The diagnostics, detailed-export and twin-index scripts are included for
analysis. Their default run selections refer to historical experiments;
review those selections before applying them to corrected runs. Earlier
diagnostic findings are not newly computed results for the corrected campaign.

## Validation of this branch

Verified on 2026-09-15 with the existing local dataset: all 70 tests passed.
The independent grader reproduction gate passed: human retest 81.73, released
LLM predictions 71.71, and seeded random baseline 59.27. No paid inference or
AWS training job was launched to validate this source update.
