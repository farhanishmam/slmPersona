# Personal and shared LoRA

Imported from `origin/lora-shared-personal` (Ashwin, through commit `46596cb`). Each evaluation person gets a LoRA adapter trained on their own Wave 1–3 answers to non-benchmark questions; identity is tested by swapping in a stranger's adapter. The branch also contains a shared-adapter pipeline and a separate from-scratch predictor (below).

## Method

| Condition | Adapter | Prompt | Purpose |
|---|---|---|---|
| Base (`empty`) | none | no profile | adapter-disabled control |
| Own (`personal`) | trained on this person | no profile | does the person's data improve held-out answers? |
| Stranger (`shuffled`) | another evaluation person's adapter | no profile | is the effect specific to identity? |
| `shared` / `profile` | one adapter across people / none | bounded profile | pipeline built; not part of the final campaign |

- **Training:** standard LoRA on `q_proj` and `v_proj` (rank 8, alpha 16, dropout 0.05), loss on answer tokens only. The data is `wave1_3_persona_json`, with every benchmark question excluded from training, validation and profiles. Recipes were chosen on validation loss and frozen before benchmark scoring: learning rate 2e-4 at 0.6B and 4e-4 at the other sizes, so size and learning rate are confounded.
- **Final campaign** (`lora-final-paper-holdout-n200-001`): 200 holdout people, excluding all development and LoRA-tuning participants; Qwen3 0.6B–8B; 800 adapters. Hugging Face Transformers + PEFT on Colab A100-SXM4-40GB. 8B moved partly to the 80GB card: 45 of its adapters were trained there and all of its generation ran there ([migration](../../docs/LORA_A10080_MIGRATION.md)).
- **Scoring:** the shared frozen V6 scorer, with 10,000 paired participant-bootstrap replicates (seed 42). The support-loss check, which compares own and stranger loss on held-out Wave 1–3 questions, was added after the 0.6B benchmark result was seen.

## Results (200 people)

| Size | Own − stranger (pp) | Own − no adapter (pp) | Stranger − own loss (nats/token) |
|---|---:|---:|---:|
| 0.6B | +0.15 [−0.47, +0.76] | +3.45 [+2.79, +4.10] | +0.015 [+0.005, +0.023] |
| 1.7B | +0.90 [−0.09, +1.89] | −1.44 [−2.52, −0.37] | +0.041 [+0.026, +0.055] |
| 4B | +0.63 [−0.47, +1.73] | −1.15 [−2.18, −0.11] | +0.072 [+0.056, +0.089] |
| 8B | +1.71 [+0.63, +2.75] | −0.55 [−1.67, +0.59] | +0.056 [+0.041, +0.072] |

Every condition scores below the lookup floor for these 200 people (75.17); their human retest is 82.03. The full write-ups are [LORA_RESULTS_ALL_MODELS.md](../../docs/LORA_RESULTS_ALL_MODELS.md) and [LORA_RESULTS_COMPREHENSIVE.md](../../docs/LORA_RESULTS_COMPREHENSIVE.md); the branch's index is [RESULTS.md](../../RESULTS.md).

## Where the files are, and why not here

The LoRA code checks itself:
- Its builders compare repo-relative source files against frozen archives ("Local frozen source differs").
- Its 80GB runner pins the evaluation overlay's hash.
- `lora_final.py` compares source hashes by path.

Moving or editing these files (as the reorganization did for other methods) would break those checks. So every file sits byte-for-byte at the path the branch used:

| What | Path |
|---|---|
| Code | `src/lora_*.py`, `scripts/lora_*.py`, `scripts/build_lora_*.py`, `scripts/make_lora_paper_figures.py`, `scripts/package_lora_colab.py` |
| Tests | `tests/test_lora_*.py` |
| Colab notebooks and launch cells | `notebooks/colab/twin2k_lora_*.ipynb`, `notebooks/colab/lora_*` |
| Protocol and write-ups | `docs/LORA*.md`; the branch index is `RESULTS.md` |
| Results | `outputs/lora-*/`: cross-model tables and per-participant grader outputs (12 runs), the loss checks, the frozen protocol and cohort, and the paper figures |
| Dependencies | `requirements-lora.txt`: a separate HF/PEFT environment, Python 3.11 |

Not committed: the 800 trained adapters, raw generations, and per-person loss records. They are in the `twin2k-lora` Google Drive folder.

On this branch, the LoRA tests pass against the reorganized shared modules (`src.prompts_v6`, `src.provenance`, the V6 scorer): 344 passed, 2 skipped.

## From-scratch structured predictor

This is a separate experiment from the same branch (`scratch-behavior-independent-001`). It trains a small network from random weights on 1,108 people's structured answers, including benchmark Wave 1–3 answers, unlike LoRA, so its scores do not isolate the LoRA comparison.

- **Code:** `src/behavior_*.py`, `scripts/behavior_followups.py`, `tests/test_behavior_*.py`.
- **Write-ups:** [SCRATCH_BEHAVIOR.md](../../docs/SCRATCH_BEHAVIOR.md), with its results and follow-ups alongside.
- **Run outputs:** not committed.
- **Tests:** they need PyTorch.

## Comparison caveats

- **Cohort:** 200 people, not the 2,058 or 1,858 of the other methods, with their own floor and retest.
- **Backend:** Transformers + PEFT, not vLLM.
- **Hardware:** the 8B GPU differs partly from the other sizes.
- **Confound:** size and learning rate are confounded.
- **Loss check:** post hoc.
