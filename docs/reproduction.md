# Reproduction after organization

## Start with a method

Read the selected method's README and notebook/runbook. Existing scientific notebooks were moved byte-for-byte; Drive paths, frozen hashes, dataset/model revisions, and generation settings were not rewritten.

Run pipeline commands from the repository root. `src/`, `scripts/`, `prompts/`, `tests/`, `config.yaml`, `requirements.txt`, `container/`, and SageMaker entry points are the shared execution layer. Compatibility links connect `src.psii`, `src.reflect`, `src.route`, `src.score_v6`, and `src.v6_core` to their canonical owners. Grounding templates remain available at `prompts/grounding/` through links.

Root `results/` and `repair/` contain compatibility links to relocated existing artifacts. New runs should get fresh run IDs and use an explicit method-owned result directory where the command supports `--results-dir`. Never overwrite an imported artifact to refresh it. Original `runs/`, `reflections/`, and `routing/` locations remain available to the shared harness.

CLI support for the Colab campaign lives under `scripts/runtime/colab/`; the former `notebooks/colab/cli/` location is retained as a compatibility link for imported notebook instructions. Historical README links and cloud paths inside frozen notebooks describe their original execution context. PSII scripts are owned by `methods/psii/scripts/`. See [compatibility migration](compatibility.md) for the unresolved callers and alias retirement criteria.

## Checks

Install the method-appropriate environment; the GPU container lock targets Linux/Python 3.12 and is not a Mac workstation environment.

```sh
python scripts/repository/audit_organization.py
python -m pytest -q
python scripts/evaluation/fetch_v6_fixture.py
python -m pytest tests/evaluation/test_score_v6.py
```

Full tests require fetched/prepared survey data and, for some checks, torch and the V6 regression fixture. The organization audit verifies all imported notebook hashes, the frozen scorer hash, compatibility-link targets, and Python syntax without downloading private data or running generation.

Integration status is recorded in `experiments/registry.csv`; importing files does not claim that GPU runs or full data-dependent tests were repeated.

## Organization verification

The organization audit passed for 803 import records, 65 notebook copies, and 171 compatibility links. CPU checks passed: 59 tests across durability, provenance, PSII smoke utilities, V6 scoring, parser, metric, V6 prompts, repair utilities, and PSII collection; 7 tests were skipped for unavailable data/fixtures or torch. Imports and canonical/legacy script commands were checked both in the working checkout and in a locally staged SageMaker bundle. No AWS job or model generation was launched. The temporary CPU check environment is not the pinned inference environment.

After regrouping tests, the same targeted checks use `tests/evaluation/`, `tests/infrastructure/`, and `tests/methods/psii/`. Broader collection of the matrix-repair suite requires `tiktoken`, which is absent from the temporary check environment; the full data-dependent suite has not been certified by these checks.
