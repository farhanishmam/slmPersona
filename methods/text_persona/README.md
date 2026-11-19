# Text personas: Full and Empty

Full supplies the clean Waves 1–3 transcript; Empty supplies no persona. Both use direct-answer elicitation. This is the canonical home for prompting baselines shared by other methods.

## Execution

1. [Empty generators](notebooks/empty): one matched A100 generator per Qwen3 size. `empty-persona-baseline.ipynb` is the historical runner, retained for source provenance.
2. [Full generators](notebooks/full): 0.6B, 1.7B, and 4B A100 generation; 1.7B v4 resumes the preserved v2 registry.
3. [Scoring](notebooks/scoring): reusable V6 scorer and four-model Empty / Full-versus-Empty scoring notebooks.

The qualified 8B Full generator is not supplied as a standalone notebook in the imported vector branch. Its externally stored generation artifacts are consumed by the four-model scorer. Do not substitute an older GPU campaign without recording that change.

## Results and limitations

The four-model scorer's saved outputs document N=2,058, with Full / Empty accuracies of 59.226 / 56.878 (0.6B), 63.190 / 60.197 (1.7B), 64.059 / 66.039 (4B), and 66.181 / 65.361 (8B), in percent. These values come from the matched A100 campaign. Full and Empty per-person artifacts remain external; cohort summaries alone cannot support a new paired comparison.

Historical non-A100 notebooks and tables live in [the archive](../../archive/text_persona). They have different run identities and are not interchangeable with the A100 campaign. Record own/stranger/no-person text controls separately when available.
