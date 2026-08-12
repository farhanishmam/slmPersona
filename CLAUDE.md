# Guardrails for Claude Code

- Never modify anything under `data/raw/`.
- Every run gets a fresh `run_id`; never overwrite `runs/` or `results/`.
- All randomness seeded from config.
- The Phase-1 ceiling gate (81.72% reproduction) must pass before Phase 3 code is written.
- Parser changes require re-running `tests/` and re-grading from `raw.jsonl` — never re-query the model to fix parsing.
- Every report lists deviations from the Toubia protocol.
