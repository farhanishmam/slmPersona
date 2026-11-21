# PSII experiment record

This file records what we ran for PSII, what we decided, and how to report it.
The full run report is `docs/psii_findings.md` on branch `farhan`. The commands are in
`docs/psii_runbook.md`. Last update: 2026-11-06 17:17 EST.

## 1. Question and design

Question: does PSII steering add information about the person to a small Qwen3 model's
survey answers?

All three conditions get the same prompt, which holds the person's 14-item Wave-1
demographic profile.

| Name | Condition | Injected vectors |
|---|---|---|
| Correct | `psii_demographic` | the person's own |
| Shuffled | `psii_demographic_shuffled` | a donor's (seed-42 Sattolo derangement) |
| Zero | `demographic_zero_shot` | none |

- Main contrast: Correct − Shuffled. It tests whether the person's own vectors help.
- Second contrast: Correct − Zero. It tests whether the injection helps or hurts.
- We set these values before any run, at code `8127259` (2026-11-04): coef 2.0, three
  depth tiers (50%, 64% and 79% of the layers), seeded noise std 0.3 for every model,
  transformers backend in float16, Jay's v6 prompts, token budgets and scorer.
- Nobody tuned a setting on any PSII result. The development stage chose nothing.

## 2. Timeline

1. 2026-11-04: code `8127259` and the Colab notebook `01588ce`.
2. 2026-11-05: Colab A100 smoke test, 10 development people. PSII hurt every size, and
   6 of 8 PSII runs failed the format gate.
3. 2026-11-05: runbook `4f77ed9` says "Development cohort (do this first)" and
   "Holdout (only after the development result is read)". Vector banks `2c517cb`.
4. 2026-11-06, 01:12–03:15 MST: the mentor's agent ran the 200 development people on
   12 NVIDIA RTX PRO 4000 Blackwell cards (13.6 GPU-hours).
5. 2026-11-06, by 11:32 MST (when `Claude.pdf` was printed): the agent's report advised
   against the holdout at these settings.
6. 2026-11-06, 11:36 MST: the holdout started at the same settings. `psii_findings.md`
   section 8 says "the campaign owner asked for the holdout to go ahead". Tag
   `holdout-mentor-psii-v1`, 1,858 people, about 126 GPU-hours, slowest run about 19 h.
   Status at 17:17 EST: running, no results yet.

## 3. Development result (N = 200)

v6 accuracy in %, 95% intervals. Human retest on these 200 people: 80.96%.

| Model | Correct | Shuffled | Zero | Correct − Shuffled | Correct − Zero |
|---|---|---|---|---|---|
| 8B | 56.30 | 55.46 | 64.14 | +0.84 [−1.23, +2.86] | −7.85 [−9.49, −6.29] |
| 4B | 57.26 | 56.33 | 66.04 | +0.93 [−1.11, +3.03] | −8.77 [−10.46, −7.14] |
| 1.7B | 57.19 | 57.65 | 60.94 | −0.47 [−1.47, +0.56] | −3.76 [−4.89, −2.59] |
| 0.6B | 52.87 | 53.04 | 56.35 | −0.17 [−1.19, +0.87] | −3.48 [−4.45, −2.55] |

- No model shows a persona effect. All Correct − Shuffled intervals include zero.
- PSII hurts every size. All Correct − Zero intervals exclude zero.
- All 8 PSII runs fail the format gate. 4B and 8B PSII give 2,001–3,349 unmatched choice
  fields and 930–1,250 cut-off replies. Zero gives 5–120 unmatched fields and none cut off.
- The 8B and 4B Zero runs fail the gate on one slider question only (QID290: 9 values
  where the question has 10). Injection has no part in this.
- The injection is 31% (0.6B), 38% (1.7B), 62% (4B) and 64% (8B) of the hidden-state norm
  at the deepest layer. Jay's 8B steering passed his gate at 11.6% and failed at 23.2%.

## 4. Why PSII scores below Zero

These are interpretations. The raw replies (requested from the mentor) can test 1 and 2.

1. **Broken replies.** A rough estimate: if each extra unmatched field scores zero, then
   unmatched fields explain most of the 4B and 8B loss and about 1–2 points of the 0.6B
   and 1.7B loss.
2. **Answers move away from the common answer.** The mode baseline (each field gets the
   most common human answer) scores 74.4%, higher than every model. A push that carries
   no information about the person moves answers away from that answer and costs points.
   Shuffled loses as much as Correct, so the loss comes from the push, not from the person.
3. **Harm grows with injection size, and the persona effect stays at zero.** Jay's 8B
   steering: alpha 1 (about 3% of the residual) −0.56, alpha 4 (11.6%) −0.92, both with
   Correct ≈ Shuffled on 2,058 people. PSII 8B (64% at the deepest of three layers) −7.85.
   The methods differ in layers and vectors, so this is a trend, not a dose curve.
4. **Demographics carry little signal for these questions.** Our Zero (profile in the
   prompt, 200 people) is close to Jay's Empty (no persona, 2,058 people): 0.6B 56.35 vs
   56.88, 1.7B 60.94 vs 60.20, 4B 66.04 vs 66.05, 8B 64.14 vs 65.36. The samples and GPUs
   differ, so this is a rough comparison. A vector built from demographics can only repeat
   this weak signal.

## 5. Related team results (v6 scorer)

| Method | Level | Result |
|---|---|---|
| Full-text persona, Waves 1–3 (Jay) | prompt | Full − Empty: 0.6B +2.35, 1.7B +3.02, 4B −1.98, 8B +0.85 (N = 2,058) |
| Vector steering, 8B block 17 (Jay) | model | Correct − Shuffled +0.004 [−0.12, +0.13], Correct − Zero −0.56 (alpha 1, N = 2,058) |
| PSII (ours) | model | Section 3 |
| Rich self-report grounding (ours, A100) | prompt | 0.6B 60.51, 1.7B 59.48, 4B 65.35, 8B 62.95 |
| Post-hoc PPI++ rectification (Ali, `A9_(Template).ipynb`) | population | effective-sample-size gain 1.00x: the model adds nothing to a 100-person human pilot |
| Identity check (ours, 2026-09-03) | diagnostic | scoring against another person costs humans 17.24 points, our runs 0.9–2.4 |

### Check of the post-hoc result on our runs (2026-11-06)

Ali's notebook (commit `1ec4660`, 2026-08-20) estimates each item's population mean from a
100-person human pilot plus the model's predictions for everyone (PPI++, `lam=None`). It
does not say which run its `all_field_scores.csv` came from. Its naive bias (32.1%) matches
none of the four runs below. In a no-persona run, the model gives nearly the same answer to
everyone (Jay's Empty 8B: median 1 distinct reply per question), and then the gain is 1.00x
by construction. So we re-ran his procedure on four of our persona runs (N = 2,058, v6
field scores, same seeds and splits). `ppi_py` is not installed here, so the script
(session scratchpad `ppi_check.py`) re-implements its mean case.

| Run | Naive bias | PPI bias | Human-only bias | Mean ESS gain (max) | Median abs. corr. |
|---|---|---|---|---|---|
| 0.6B persona-summary zero-shot | 39.9% | 2.61% | 2.65% | 1.002x (1.012x) | 0.019 |
| 4B persona-summary zero-shot | 28.3% | 2.64% | 2.65% | 1.019x (1.456x) | 0.024 |
| 4B rich self-report grounding | 20.6% | 2.62% | 2.65% | 1.029x (1.444x) | 0.028 |
| 8B PSII (September) | 14.1% | 2.53% | 2.65% | 1.005x (1.030x) | 0.047 |

- His conclusion holds on persona runs too: the model adds at most about 3% effective
  sample size on average. The drop from about 32% to 2.7% bias comes from the 100 humans
  alone. The human-only estimate gets the same 2.7%.
- The one exception is the false-consensus items at 4B. There, the model's answer
  correlates with the person's answer at about 0.5, and the gain is about 1.4x.
- Model predictions barely track individual people (median correlation 0.02–0.05). That
  agrees with the identity check and with Correct ≈ Shuffled.

## 6. How to report it

The plan was in two stages to limit compute. The decision on the holdout came after the
development result. Write it that way.

- Fair: "We ran PSII in two stages to limit compute. We decided on the holdout after the
  development stage."
- Not fair: "We designed the study with 200 people to save cost." That says 200 people was
  the planned final sample. The runbook shows that it was not.

**If the holdout finishes:** report the 1,858 holdout people as the confirmatory result.
No setting changed after the development stage, so you can also report all 2,058 people
together, in line with the other methods.

**If the holdout stops before it finishes:** report the development stage only, with this
paragraph or a close version of it:

> To limit compute, we evaluated PSII in two stages. In the development stage, we ran all
> three conditions on a random sample of 200 participants (seed 42). We planned to decide
> on the remaining 1,858 participants after this stage. At every model size, PSII scored
> 3.5–8.8 points below the unsteered condition (all 95% CIs exclude zero), and correct
> steering did not differ from shuffled steering (all CIs include zero). We did not
> complete the second stage. These results apply to the one setting we tested
> (coefficient 2.0, noise 0.3), which we did not tune.

In both cases, state the one setting tested, the GPU type, and N in the table note.

## 7. Open limits

- Nobody calibrated the strength or the noise for these four models.
- Zero has no vector and no noise, so Correct − Zero mixes the two effects.
- The prompt already holds the profile, so a correct vector can only repeat the text.
- Nobody has tested whether a vector alone moves answers in the expected direction.

## 8. Deviations from the Toubia protocol

- One call per question with Jay's v6 renderer (`src/prompts_v6.py`), not one block per call.
- A 14-item Wave-1 demographic profile in the prompt, not the persona text.
- PSII vectors at three depth tiers, coef 2.0, seeded noise std 0.3 for every model.
- Transformers backend in float16. The vectors were built in bfloat16.
- Development stage: RTX PRO 4000 cards, 200 people, scored with `--allow-missing`.
- `src/psii.py` lists the other adaptations.

## 9. Where the data is

- Runs and scores: CHPC cluster,
  `/scratch/general/nfs1/u1592009/slm-persona-latest/slmPersona/runs|results/<run_id>/`,
  tags `dev200-mentor-psii-v1` and `holdout-mentor-psii-v1`.
- Agent report: `~/Desktop/Algoverse/Persona/colab-a100-psii/Claude.pdf`.
- Colab smoke test: Drive `twin2k-slm-colab-a100/results/psii_smoke_colab-a100-psii-v1/`.
