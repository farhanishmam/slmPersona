# Shared evaluation

Canonical V6 implementation: [v6_core.py](scoring/v6_core.py), with the pipeline adapter and CLI in [score_v6.py](scoring/score_v6.py). `src.v6_core` and `src.score_v6` are compatibility links to these files; they are not separate scorer copies.

V6 scores unreadable predictions as zero and aggregates fields within tasks, then the 17 task means within each person, then people. Scoring notebooks retain their original frozen code and hashes for reproducibility; changes to the shared implementation must pass regression against those outputs.

Shared scoring and prompt tests live under [tests/evaluation](../tests/evaluation), including `test_score_v6.py`, `test_prompts_v6.py`, and legacy benchmark-grader tests. The legacy `src.grade` / `src.metric` path reproduces a different missing-answer policy; its headline must not silently replace V6.

[Population prior and person skill](pending_metrics.md) are pending analyses documented together until implementations exist. Their planned existence does not certify the provisional paper numbers.

## Released benchmark replication: notebook 24

[GPT-4.1-mini and random frozen-V6 rescore](notebooks/24_twin2k_gpt41mini_and_random_frozen_v6_rescore_cpu.ipynb) is a CPU-only evaluation of the released benchmark artifacts, with no new LLM inference. It checks the pinned release's participant cohort and truth/retest mapping, then applies V6 field scoring, pooled anchor deciles, equal-weight 17-task aggregation, and a 10,000-replicate participant bootstrap (seed 42).

Its saved completed run reports N=2,058:

| Condition | Accuracy | 95% participant-bootstrap CI |
|---|---:|---:|
| Released GPT-4.1-mini text-persona predictions | 71.7123% | [71.4181%, 72.0071%] |
| Uniform random: exact expectation (primary) | 59.1651% | [59.0882%, 59.2421%] |
| Uniform random: seed-42 realization (sensitivity) | 59.3937% | [59.0977%, 59.6927%] |
| Human retest | 81.7317% | [81.4187%, 82.0406%] |

These numbers are transcribed from the notebook's saved report; this repository integration did not rerun it. GPT predictions are released **postprocessed numeric CSV values**, so the raw-completion parser cannot be replayed. The exact random expectation removes prediction-draw Monte Carlo noise; its interval reflects participant resampling. The paper's original random realization cannot be reproduced exactly because its RNG state and predictions were not released. This random benchmark is distinct from the pending population-prior predictor.

The notebook records its own frozen-core SHA-256 (`a6667c6f882844a51297a059086bd3923edf9e1295b3e4cdaa046a9fdf9bdcb1`) and input hashes. Preserve that identity and its reported bootstrap intervals rather than substituting another notebook's intervals based on a matching point estimate.

The saved report passes mapping and human-benchmark audits. CSV exports, `final_rescore_report.json`, and a ZIP are written externally to `/content/drive/MyDrive/twin2k-baselines/outputs/paper_gpt41mini_random_v6`; they have not been imported as standalone result files. The initial dependency cell logs a Colab pandas-version conflict, although the saved run reaches completion; review the CPU environment before rerunning. The notebook itself is retained byte-for-byte.
