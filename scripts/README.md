# Scripts by purpose

Run commands from the repository root. Most top-level `.py` files in `scripts/` are compatibility symlinks. Edit their targets in the purpose-specific subfolders. The DFS script lives directly in `scripts/`.

| Folder | Purpose | Scripts |
|---|---|---|
| [data](data) | Fetch and inspect benchmark inputs | `fetch_data.py`, `audit_data.py` |
| [evaluation](evaluation) | Fetch V6 regression fixture, validate benchmark grading, build V6 tables | `fetch_v6_fixture.py`, `validate_grader.py`, `v6_tables.py` |
| `scripts/` | Compute the distributional fidelity score (DFS) for the [appendix table](../results/paper_summary/dfs_v1/dfs.csv) | [`dfs.py`](dfs.py) |
| [analysis](analysis) | Reports, exports, diagnostic summaries, and twin-index analysis | `report.py`, `results_table.py`, `detailed_export.py`, `diagnostics.py`, `twin_index.py` |
| [Method-owned PSII scripts](../methods/psii/scripts) | Build vectors, prepare/collect runs, inspect injection strength and output format | `build_psii_vectors.py`, `prepare_psii_continuation.py`, `collect_psii_continuation.py`, `psii_injection_ratio.py`, `psii_smoke_report.py` |
| [repair](repair) | Prepare, merge, and monitor historical matrix-question repairs | `prepare_matrix_repair.py`, `merge_matrix_repair.py`, `watch_matrix_repair.py` |
| [runtime](runtime) | Backend cache agreement and execution support | `verify_cached_backend.py` |
| [runtime/colab](runtime/colab) | Run, monitor, and sync the Colab campaign | `colab_campaign.py`, `keeper.py`, `prebuild.sh`, `sync.sh` |
| [repository](repository) | Verify imports, hashes, links, syntax, and navigation | `audit_organization.py` |

Examples:

```sh
python scripts/data/fetch_data.py
python scripts/evaluation/validate_grader.py
python scripts/evaluation/v6_tables.py --help
python methods/psii/scripts/psii_smoke_report.py --help
python scripts/repository/audit_organization.py
```

These scripts retain their original input/output behavior. Some historical reporting tools use the legacy grading path; use `evaluation/v6_tables.py` for team-standard V6 comparison tables. Repairs are rerun-support utilities, not new inference methods. All CLI support remains in the shared deployment bundle; method algorithms live under `methods/`.

[Script moves](../experiments/script_moves.csv) records old and canonical paths. Frozen scientific notebooks retain their original command strings, which work through the compatibility links.
