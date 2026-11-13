# Historical and superseded work

Nothing was discarded during import. File-level source commits and hashes are in [the manifest](../experiments/import_manifest.csv).

- `text_persona/pre_a100`: original production/scoring notebooks. `pre_a100_results`: their original baseline tables.
- `participant_vectors/superseded`: replaced notebook versions. Scientifically required [protocol amendments](../methods/participant_vectors/notebooks/protocol_amendments) live beside the method rather than in the archive.
- `pipeline/historical_results`: early pilot, mock, and grounding outputs. `matrix_repair_results`: historical V6 comparisons from repaired runs.
- `matrix_repair`: repair protocol, item selection, vector manifest, and original comparison tables.
- `population_analysis`: earlier A9 template.
- `source_snapshots`: older files whose bytes differ from the imported current implementation, including deployment and test versions.
- `branch_readmes`: source-branch narratives before the navigation README replaced them.

An archived protocol amendment can still be required to reproduce the experiment. Archive placement does not imply invalidity; consult the owning method README. Participant caches and original raw run paths are retained at the repository root for compatibility and remain excluded from new generated-output commits.
