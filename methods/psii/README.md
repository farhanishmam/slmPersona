# Demographic identity injection (PSII)

PSII injects demographic identity vectors through the transformers backend. Correct uses own vectors, Shuffled uses a deranged donor's vectors, and Zero uses no injected vector. All three retain the recipient's demographic profile prompt. This differs from the empty-persona control and from participant-derived persona vectors.

## Execution

Start with [the runbook](docs/psii_runbook.md), [findings](docs/psii_findings.md), and [A100 smoke notebook](notebooks/twin2k_psii_a100.ipynb). Full development and holdout runs followed the runbook on RTX PRO 4000 hardware. Implementation: [src/psii.py](src/psii.py); existing `src.psii` imports remain supported.

[Method scripts](scripts) build vectors, prepare and collect runs, and audit injection strength and reply format. Their original flat `scripts/*.py` commands remain compatibility links. PSII tests live under [tests/methods/psii](../../tests/methods/psii).

From the repository root, `python -m src.run --condition psii_demographic --backend transformers` runs Correct; use `psii_demographic_shuffled` and `demographic_zero_shot` for the controls. Supply the frozen development/holdout selection and run configuration from the runbook rather than treating the default all-person command as the published holdout run.

## Results and limitations

[Results](results) contain separate N=200 development and N=1,858 holdout aggregate tables and format diagnostics. All four Correct−Shuffled holdout intervals include zero. Correct−Zero is negative at every size. All eight injected development/holdout runs fail the format gate; these failures must accompany their accuracy results.

The recipient's profile stays fixed when vectors are shuffled. These controls isolate injected vector identity, not all identity information. Cross-method comparisons must record the different cohort, backend, GPU, prompt, and format failures. See [the combined report](../../analysis/cross_method/docs/grounding_psii.md).
