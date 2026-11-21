# A100 40GB to 80GB continuation

On November 14, 2026 the user authorized continuation of
`lora-final-paper-holdout-n200-001` on the available NVIDIA A100-SXM4-80GB.
The last completed invocation stopped between fits at its ten-hour budget:
755/800 fits were saved, including 155/200 Qwen3-8B fits. The 0.6B, 1.7B and
4B evaluations were already complete. No 8B generation had begun.

The original archive, extracted scientific source, final protocol, notebook
configuration, cohort and existing artifacts are preserved. The new external
runner verifies the exact original archive/source and all non-GPU environment
fields. Only A100-SXM4-40GB/40960MiB to A100-SXM4-80GB/81920MiB with driver
580.82.07 is permitted. No data, model revision, hyperparameter, precision,
seed, checkpoint selection, decoding or grader change is authorized.

Before training, the runner validates every completed adapter and the complete
earlier model evaluations, including raw-response coverage, identities and
scoring hashes. It freezes a migration manifest containing original artifact
hashes, the exact 45 pending participant IDs, both actual environments and
external script hashes. Original progress/status records are copied into the
migration's `before/` directory. The manifest and code live separately under
`hardware_migrations/a100-40gb-to-80gb-20261114/`.

New fits call the unchanged frozen `src.lora_train` CLI and record their actual
80GB environment. No incomplete 40GB checkpoint may cross this boundary.
Future 80GB checkpoint resumes retain the original strict configuration checks.
Each completed new fit gets a separate record binding its hashes to the
migration manifest. The invocation has a ten-hour budget and uses the original
campaign process lock; never launch another runtime against the same campaign.

All three matched 8B generation conditions run on the 80GB GPU. The external
evaluation overlay changes only the adapter-environment compatibility gate
and adds migration provenance to the experiment identity; generation and
grading remain the original source. Every old/new adapter must match its
registered hardware group, exact full training recipe and support-data hashes.
An existing 40GB generation experiment cannot be appended to on 80GB. The
earlier three model evaluations are validated read-only and retained.

The paper should disclose that 155 of the 8B adapters were trained on the
A10040GB and 45 on the A10080GB, with all 8B matched generation on A10080GB.
This change does not establish bitwise numerical equivalence between GPUs.

Files: `scripts/lora_a10080_resume.py` orchestrates the continuation;
`scripts/lora_a10080_verify.py` validates completed evaluations read-only;
`scripts/lora_a10080_eval.py` provides the narrow inference compatibility
overlay; `scripts/build_lora_a10080_notebook.py` builds the reproducible
supplement notebook and separately hashed upload package.
