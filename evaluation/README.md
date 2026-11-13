# Shared evaluation

Canonical V6 implementation: [v6_core.py](scoring/v6_core.py), with the pipeline adapter and CLI in [score_v6.py](scoring/score_v6.py). `src.v6_core` and `src.score_v6` are compatibility links to these files; they are not separate scorer copies.

V6 scores unreadable predictions as zero and aggregates fields within tasks, then the 17 task means within each person, then people. Scoring notebooks retain their original frozen code and hashes for reproducibility; changes to the shared implementation must pass regression against those outputs.

Shared scoring and prompt tests live under [tests/evaluation](../tests/evaluation), including `test_score_v6.py`, `test_prompts_v6.py`, and legacy benchmark-grader tests. The legacy `src.grade` / `src.metric` path reproduces a different missing-answer policy; its headline must not silently replace V6.

[Population prior and person skill](pending_metrics.md) are pending analyses documented together until implementations exist. Their planned existence does not certify the provisional paper numbers.
