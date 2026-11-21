# Shared behavioral predictor from random initialization

Study: `scratch-behavior-independent-001`.

This exploratory experiment asks whether a shared network can use a new person's
structured survey history to predict their withheld responses. It is a small
supervised predictor trained from random weights, not an LLM or a reproduction
of CORE. It runs locally on CPU and has no connection to the ongoing Colab LoRA
process.

## Scientific scope

The model learns from **1,108 training participants**, selects between two
capacities on **200 validation participants**, and evaluates once on **200
participants held out for this experiment**. Selection uses participant IDs and
seed 42, never benchmark outcomes. The split excludes the union of the paper's
200 development participants, 84 previous LoRA tuning participants, 200 final
LoRA participants, and people in older local individual-result files: 550 unique
exclusions. Historical inclusion in full-cohort paper analyses cannot be ruled
out; this is not a claim that those data have never been used elsewhere.

This is a different supervision regime from personal LoRA. The shared model
**does train on benchmark Wave 1–3 answers from training participants**. The
original LoRA experiment excluded all benchmark question IDs from all training
examples. Consequently, a score difference between these studies cannot isolate
the effect of architecture, model size, pretraining, or LoRA. Their evaluation
cohorts also differ.

The model receives no participant-ID embeddings. Its inputs are the remaining
structured support answers: categorical multiple-choice/matrix answers, sliders,
and explicitly numeric text-entry fields. Free text, forms, and multiselect
answers are omitted. All 84 mapped benchmark QIDs are removed from support.
Feature vocabularies, numeric statistics, and target scales are fitted on training
participants only. Wave-4 retest answers never enter training or selection.

Each target head also receives answer-free question/context/option text encoded
as a fixed 128-dimensional signed hashed word bag, plus a fixed dollar-price
feature and presence indicator. This matters because pricing questions reuse
the same slot QIDs for different products and prices. Question features always
belong to the recipient, including in the stranger and empty conditions.

## Model and selection

Two registered candidates have person-encoder hidden widths **128 and 256**.
Each uses a two-layer MLP, learned 16-dimensional question-head embeddings, and
a shared query-conditioned decoder. Everything learned starts from random
weights; there is no pretrained language model or pretrained text encoder.

Both use AdamW, learning rate 0.001, weight decay 0.001, batch size 64,
dropout 0.2, whole-profile dropout 0.2, and seed 42. CPU execution uses four
threads and deterministic PyTorch algorithms. Training stops after 20 epochs
without an improvement of at least 0.00001, with a maximum of 200 epochs.
The best saved own-support validation-loss checkpoint is selected; candidate
ties break in registered order. Test performance never changes this choice.

Categorical loss is cross-entropy divided by log(number of classes). Bounded
numeric targets are scaled to their legal interval and use absolute error.
Unbounded anchor estimates use an asinh transform with a training-only robust
scale and absolute error. Field losses are averaged within each observed task,
then equally across the 17 tasks and participants. This is a training surrogate,
not the frozen grader's score. Categorical predictions use the posterior median
for ordinal fields and the mode otherwise. Numeric predictions are deterministic;
anchor estimates are restricted to the training range.

## Final comparisons and grader

The same frozen checkpoint predicts all 63 benchmark questions for each of the
200 test participants under three conditions:

1. **Own support:** the recipient's permitted support answers.
2. **Stranger support:** another test participant's complete support vector,
   using the fixed one-to-one derangement recorded before training.
3. **Empty support:** no support answers, retaining the recipient's questions.
   Whole-profile dropout trains this null-input condition.

This produces 37,800 structured responses. They are serialized into the existing
v6 response format and passed through the **unchanged frozen v6 parser and grader
with strict coverage enabled**. No LLM generation or judge call is required.
Unscored anchoring check questions receive the first legal option; they are not
learned or included in the score. The released full-cohort anchoring cutpoints
are loaded only for final grading, after all predictions are committed, and
never used as training labels or model features.

The primary contrast is own minus stranger support; the secondary contrast is
own minus empty support. Scores are equal means of 17 task scores per person,
then across people. Report paired participant-bootstrap percentile 95% intervals
using 10,000 replicates and seed 42. These are pointwise intervals for one
training seed; they do not measure variation across training seeds or donor maps.

A positive own-versus-stranger effect supports predictive information in the
correct person's support history. It does not by itself demonstrate a complete
digital twin, identity stored in personal weights, or weight-space composition.
A null result does not prove that identity information is absent.

## Files and execution

- `src/behavior_data.py`: frozen split, source hashes, allowed data loading,
  structured support features, training-only encoder.
- `src/behavior_targets.py`: training target schema, answer-free query features,
  strict output formatting for the existing grader.
- `src/behavior_model.py`: network, masked task-balanced training, checkpoints.
- `src/behavior_experiment.py`: registration, development, freeze, evaluation,
  atomic prediction/scoring publication and artifact checks.
- `tests/test_behavior_*.py`: synthetic split, leakage, model, serialization,
  and runner regression tests.

Run from the repository root with the existing Python environment:

```bash
python -u -m src.behavior_experiment \
  --output outputs/scratch-behavior-independent-001 --stage all
```

Separate stages are `prepare`, `develop`, and `evaluate`. Evaluation requires
`frozen_model.json`; it cannot silently select or train a model. A file lock
rejects a second active runner. Registration verifies local source/data hashes
and environment, and refuses changed inputs. Existing completed stages are
verified before reuse.

The output directory holds `split.json`, `protocol.json`, `feature_encoder.json`,
`target_codec.json`, two `development/width-*/` folders, `frozen_model.json`,
`test_access.json`, `runs/{own,stranger,empty}/`, matching `results/` directories,
`comparison.json`, and `evaluation_complete.json`. Each trial writes
`training_status.json`, `history.json`, `best.pt`, `last.pt`, and summaries.
`last.pt` preserves optimizer/RNG state for diagnosis; automatic recovery of an
interrupted fit is not implemented. Preserve an interrupted attempt and inspect
it before choosing a fresh run directory. Never delete evidence to force reuse.

The local computer must stay awake while a fit runs. These small local fits
consume no Colab compute units. Do not modify registered source files during a
run; use a new registration for changes and document any protocol deviation.

## Motivation

[CORE](https://arxiv.org/html/2610.13603v1) and
[BehaveGPT](https://arxiv.org/html/2505.17631v1) motivate testing models learned
directly from behavioral data. Their architectures, data scales, and evaluation
tasks differ from this baseline. This implementation does not reproduce either
paper and does not assume their findings transfer to Twin2K.
