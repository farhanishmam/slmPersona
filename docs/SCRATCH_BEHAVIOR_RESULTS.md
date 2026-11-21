# From-scratch behavioral baseline: completed results

Run: `scratch-behavior-independent-001` · Completed November 13, 2026,
20:40:45 UTC (3:40:45 p.m. Eastern).

**The correct person's support history scored modestly better than a stranger's
history. Its improvement over empty support was not clearly established.**
These are real held-out predictions and frozen-grader results, not a simulation.

## What ran

A single shared structured predictor was trained from random weights on 1,108
Twin2K participants. Two model capacities were compared on 200 validation
participants. The selected checkpoint was frozen before opening the separate
200-person final evaluation cohort.

The selected model has **429,802 parameters**, not 421 million. It is a small MLP
with a query-conditioned decoder, not a language model. It uses structured support
answers and answer-free question features to predict structured response values.
There are no personal adapters or participant-ID embeddings.

| Candidate | Parameters | Best epoch | Epochs completed | Best validation loss |
|---|---:|---:|---:|---:|
| Width 128 — selected | 429,802 | 9 | 29 | 0.752601 |
| Width 256 | 906,794 | 7 | 27 | 0.757774 |

Both candidates used the registered seed 42 and stopped after 20 epochs without
the required validation improvement. Selection used only validation loss, before
test evaluation. The two fits took 5.09 and 6.52 seconds locally. The registered
end-to-end run took **53.26 seconds**, including preparation and scoring; this
excludes implementation, tests, and the earlier technical preflight. No Colab
compute units were used. Structured predictions require no autoregressive text
generation, which makes this much faster than the LoRA generation campaigns.

## Held-out results

Each condition contains 200 people × 63 questions = 12,600 responses, or **37,800
responses total**. Each person's score averages 17 task means. Scores below are
on a 0–100 scale; they are mixed partial-credit task scores, not percentages of
questions answered exactly correctly.

| Support supplied to the same frozen model | Mean score |
|---|---:|
| Own history | **75.786** |
| Stranger's history | 74.779 |
| Empty history, recipient's questions retained | 75.479 |
| Human Wave-4 retest against Wave-1–3 answers on this cohort | 80.774 |

| Prespecified paired contrast | Difference, points | 95% bootstrap interval |
|---|---:|---:|
| Own − stranger, primary | **+1.007** | **[+0.448, +1.568]** |
| Own − empty, secondary | +0.307 | [−0.119, +0.737] |

Intervals use 10,000 paired participant-bootstrap replicates, seed 42. They are
pointwise and conditional on one training seed and one stranger assignment.
They do not include uncertainty from retraining or selecting a different split.

## Interpretation

The primary comparison supports a **modest person-matching effect**: using the
correct person's support history works better than substituting another person's
history under this setup. The empty-support model is already strong. Because the
own-minus-empty interval includes zero, this run does not clearly establish an
improvement over question-only prediction. The results are compatible with wrong
personal information being harmful while correct support contributes only a
small additional benefit over the learned population-level predictions.

This does not show identity stored in personal model weights, weight-space
composition, or a complete digital twin. The shared model receives each person's
history as input. A suitable paper description is:

> In an exploratory participant-held-out supervised prediction experiment, a
> randomly initialized structured model scored 1.01 points higher with its
> recipient's support history than with a fixed stranger's history (paired
> participant-bootstrap 95% CI 0.45–1.57). Its 0.31-point advantage over empty
> support was uncertain (95% CI −0.12–0.74).

**Do not treat the absolute score as evidence that training from scratch beats
LoRA.** This model learns from training participants' benchmark outcomes, while
the LoRA campaign excluded benchmark QIDs from every training example. The
evaluation cohorts also differ. This experiment changes the supervision regime,
architecture, input representation, and cohort together.

## Integrity checks and limitations

- The 200-person evaluation split is disjoint from this experiment's training
  and validation participants and excludes known earlier development, final
  LoRA, and local individual-result cohorts. Prior use in full-cohort paper
  analyses cannot be ruled out.
- Training-only feature statistics and target transforms were frozen. Wave-4
  retest answers never entered training or selection. Benchmark QIDs were
  excluded from support inputs.
- Recipient question metadata remained fixed across own, stranger, and empty
  support; predictions used no answer-bearing query inputs.
- All three conditions used the same checkpoint and the preregistered stranger
  map. All predictions were committed before final grading.
- The unchanged v6 grader ran in strict mode: 18,792 scored fields per condition,
  zero missing fields, invalid question objects, duplicate replies, or replies
  outside the participant's questions.
- The released full-cohort anchor cutpoints were used for final scoring only.
  They were never training targets, model features, or selection criteria.
- 82 synthetic/model/parser checks passed; the real-data technical preflight
  used training rows and 16 validation participants, without loading test rows.
- Code, raw source files, cohort manifests, selected checkpoint, predictions,
  and scored artifacts have saved hashes. A completed-evaluation recheck
  verified them without generating or scoring new responses.

The result is exploratory: one split, one training seed, one donor map, two
candidate widths, and structured inputs only. Any further tuning informed by
these final results must treat this cohort as exposed and use a fresh test cohort
or explicitly label follow-up analysis as exploratory.

## Saved artifacts

- [Full protocol and implementation guide](SCRATCH_BEHAVIOR.md)
- [Registered protocol](../outputs/scratch-behavior-independent-001/protocol.json)
- [Frozen participant split](../outputs/scratch-behavior-independent-001/split.json)
- [Selected model and checkpoint hashes](../outputs/scratch-behavior-independent-001/frozen_model.json)
- [Machine-readable scores and paired intervals](../outputs/scratch-behavior-independent-001/comparison.json)
- [Completion manifest](../outputs/scratch-behavior-independent-001/evaluation_complete.json)
- [Runner log](../outputs/scratch-behavior-independent-001/runner.log)

Per-participant, task, field, and bootstrap results are under
`outputs/scratch-behavior-independent-001/results/{own,stranger,empty}/scoring_v6/`.
Original serialized predictions are under the corresponding `runs/` folders.
