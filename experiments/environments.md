# Environments

Preserve the metadata of each run: model/data revisions, GPU, backend, dtype, package pins, prompt and generation limits, and code commit.

- Text baselines and grounding: matched A100 campaigns, with method-specific elicitation differences.
- Participant vectors: A100, EasySteer-vLLM steering path; extraction has its own pinned HF environment.
- Published PSII controls: RTX PRO 4000, transformers hooks; its Colab notebook is a smoke route.
- A9/PPI: historical truncated-text predictions; do not infer their generation environment from a newer campaign.

Root `config.yaml` and `container/requirements.lock` are shared pipeline execution defaults, not proof that historical runs used them. Method notebooks and run metadata are authoritative for those runs.
