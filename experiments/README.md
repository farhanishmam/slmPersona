# Experiments and provenance

Notebook 24 was supplied at the repository root and moved unchanged to `evaluation/notebooks/`. Its manifest entry records `user_added_worktree` / `uncommitted_at_import` because no original committed source was supplied. Four benchmark-replication registry entries refer to its saved completed output; they remain `imported` until the required artifact/comparison checks are performed.

Notebook 25 was likewise supplied at the root and moved unchanged to `analysis/population_estimation/notebooks/`. Its source is recorded as `user_added_worktree` / `uncommitted_at_import`. Eight registry entries distinguish clean A100 Full and Empty population-estimation inputs across four models. The saved run reports completion, but its external input/export artifacts have not been imported or independently rerun; status remains `imported`. The original A9 truncated-text campaign keeps its own registry entries.

[registry.csv](registry.csv) inventories imported campaign/model/cohort combinations, not newly executed or newly validated experiments. All entries start as `imported`; their notes distinguish limitations from missing evidence. `validated` means artifacts and scoring have passed documented checks. `comparison_ready` is specific to a named comparison, with compatible cohorts and controls. A quality failure can be retained as a sensitivity result without being promoted to a strict confirmatory result.

[import_manifest.csv](import_manifest.csv) records each imported file's source ref, exact commit, original path, destination, and original SHA-256. Identical sources can share one destination. Earlier differing versions are retained under `archive/source_snapshots/`. Four relocated runtime modules have repository-root path adjustments; their source hashes therefore differ from working files. Notebook bytes and the frozen V6 core are preserved.

The root `.gitignore` was extended for aggregate compatibility links and relocated generated-output exclusions. Its manifest hash records the original imported version, not this integration edit.

Keep actual run IDs from metadata; campaign IDs in the registry are not invented replacement run IDs. Raw/private outputs remain at existing locations. Populate their external locations and checksums before reproducing comparisons.

See [cohorts](cohorts.md) and [environments](environments.md) for unresolved alignment requirements.

[script_moves.csv](script_moves.csv) records the subsequent subdivision of the shared scripts. The import manifest now points to their canonical files. The audit reverses only the mechanical repository-root discovery and script-path substitutions before checking source hashes; it does not exempt script algorithm changes from verification.

[layout_moves.csv](layout_moves.csv) records the later simplification: flattened documentation, method-owned PSII scripts, nested Colab runtime support, grouped tests, and method-local protocol amendments. Original notebook hashes are unchanged. Test-file hashes are checked after reversing their mechanical repository-root adjustment.

On 2026-11-18, merged main PR #3 (`9f2b9c6`, A9/PPI) was reconciled against the existing `origin/a9-rectification` import (`a0989b9`). All ten added artifact files matched their canonical destinations byte-for-byte. Existing registry entries and source hashes remain valid; this merge does not create new experiments or promote their comparison status. See the [population-estimation integration record](../analysis/population_estimation/README.md).

Notebooks 26 and 27 were supplied at the root and moved unchanged to `methods/grounding/notebooks/` and `analysis/cross_method/notebooks/`. Their source is recorded as `user_added_worktree` / `uncommitted_at_import`. Seven registry entries cover the `summary-a100-v3` campaign: per-field Summary (`percol-a100-v3`) at four sizes and per-question Summary (`perq-a100-v3`) at 1.7B, 4B and 8B; 0.6B per-question reuses `colab-a100-v2`. Notebook 26's saved acceptance audit reports matching commit, GPU, packages and complete coverage for all eight runs. Run outputs and notebook 27's exports remain on Drive. A worker copy for 4B/8B (`26b_…_4b8b_parallel_…`) was not supplied with saved outputs and is not imported.

Notebook 29 was supplied directly at `methods/participant_vectors/notebooks/qwen3_8b/` and is unchanged. Its source is recorded as `user_added_worktree` / `uncommitted_at_import`. It repeats the 8B outcome-blind layer selection over all 36 blocks, instead of the original blocks 15–30, so 8B matches the every-block scans of the other three sizes. It selects block 17 again and re-extracts the full-population vectors. One registry entry (`exhaustive_all_blocks_v1`) covers it. It ran no generation, so the existing 8B `selected_alpha` entry is unchanged. Its outputs remain on Drive; checksums are in the [participant-vector results README](../methods/participant_vectors/results/README.md).
