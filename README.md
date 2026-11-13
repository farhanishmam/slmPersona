# twin2k-slm — Zero-Shot SLM Replication on Twin-2K-500

## Results: rich self-report grounding and PSII

Final paper results for this branch's two methods on Qwen3-0.6B, 1.7B, 4B and
8B, all scored with Jay's frozen `corrected_official_anchor_pooling_parser_v6`.
The full write-up is [`docs/results_grounding_psii.md`](docs/results_grounding_psii.md).
The notebook [`notebooks/final_analysis/grounding_psii_paper_results.ipynb`](notebooks/final_analysis/grounding_psii_paper_results.ipynb)
builds every table and figure from committed summaries (CPU only). Its outputs
are in [`results/paper_summary/grounding_psii_v1/`](results/paper_summary/grounding_psii_v1/).

**Main result:** neither method makes the model predict individual people
better than a prompt without that person's information.

| Model | Empty | Full text | Grounding [95% CI] | PSII Correct | PSII Shuffled | PSII Zero | Grounding − Empty |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 56.88 | 59.23 | 60.51 [60.19, 60.82] | 53.97 | 54.14 | 56.82 | +3.63 |
| Qwen3-1.7B | 60.20 | 63.19 | 59.48 [59.17, 59.79] | 57.55 | 57.69 | 60.30 | −0.72 |
| Qwen3-4B | 66.04 | 64.06 | 65.35 [65.04, 65.66] | 56.26 | 56.92 | 65.59 | −0.69 |
| Qwen3-8B | 65.36 | 66.18 | 62.95 [62.63, 63.27] | 54.65 | 54.66 | 64.07 | −2.42 |

Accuracy in %. Empty and Full text are Jay's matched A100 baselines
(`vector-steering` branch). Grounding is N=2,058 (Colab A100, campaign
`colab-a100-v2`). PSII is the N=1,858 holdout. Grounding − Empty is an unpaired
point difference, because only cohort means of Empty are public. Human retest
accuracy is 81.73%.

**PSII contrasts** (holdout N=1,858, paired bootstrap, pp):

| Model | Correct − Shuffled [95% CI] | Correct − Zero [95% CI] |
|---|---:|---:|
| Qwen3-0.6B | −0.17 [−0.49, +0.16] | −2.85 [−3.14, −2.55] |
| Qwen3-1.7B | −0.13 [−0.46, +0.22] | −2.75 [−3.12, −2.37] |
| Qwen3-4B | −0.66 [−1.35, +0.03] | −9.33 [−9.87, −8.79] |
| Qwen3-8B | −0.01 [−0.77, +0.76] | −9.42 [−10.06, −8.80] |

- **Grounding** is above Empty only at 0.6B. On the same A100, 0.6B grounding −
  persona-summary zero-shot is +1.96 pp [+1.62, +2.30] (paired).
- **PSII:** the person's own vectors do no better than another person's
  (every Correct − Shuffled interval includes 0). Injection costs 2.7–9.4 pp
  against the same prompt without injection, and all 8 PSII runs fail the
  format gate. Details: [`docs/psii_findings.md`](docs/psii_findings.md).
- **8B grounding < 4B:** about 1.5 of the 2.4 pp gap comes from reply format
  (Markdown `**` in 953 replies, 533 replies at the 512-token cap).

Notebooks: [`notebooks/colab/twin2k_persona_enrichment_a100.ipynb`](notebooks/colab/twin2k_persona_enrichment_a100.ipynb)
(grounding generation + scoring), [`notebooks/colab/twin2k_psii_a100.ipynb`](notebooks/colab/twin2k_psii_a100.ipynb)
(PSII smoke test; full runs followed [`docs/psii_runbook.md`](docs/psii_runbook.md)),
and the final-analysis notebook above.

## Pipeline update: corrected matrix questions and completed reruns

This branch brings the current zero-shot, rich self-report grounding, and PSII
pipeline into `farhanishmam/slmPersona`, based on its existing `twin2k-slm`
branch. It includes the September 2026 matrix-question repair, selective reruns,
S3 batch persistence, budget shutdown, validated result merging, and tests.

**Start with [the repair guide and corrected results](repair/README.md).** All
ten corrected full-cohort runs are complete: zero-shot and grounding at 0.6B,
1.7B, and 4B, plus PSII at 0.6B, 1.7B, 4B, and 8B. Each contains 39,114
replacement responses merged with unchanged responses into 193,464 records.
Original pilot artifacts elsewhere in this branch are historical results.

For local verification, install `requirements.txt`, fetch/build the dataset
using the commands below, then run `python -m pytest -q` and
`python scripts/validate_grader.py`. GPU inference and AWS submissions are
separate operations. Install `boto3` to use direct S3 persistence and the
SageMaker SDK to use `sagemaker_submit.py`.

## Team-standard scoring (v6, same as the baselines and vector-steering branches)

Every number that goes next to the team's results must come from
`src/score_v6.py`. It applies Jay's frozen scorer
`corrected_official_anchor_pooling_parser_v6` (used on `main` and
`vector-steering`) to this pipeline's runs. `src/v6_core.py` is his parser and
field scorer, copied verbatim from his notebook. The rules:

- Field score: binary fields are exact match. Ordinal and numeric fields score
  `1 − |pred − truth| / range`, and a value outside the legal range scores 0.
  Anchoring estimates score `1 − |Δ decile| / 9`, with deciles from the pooled
  wave 1–3 answers of all 2,058 people.
- An answer that the parser cannot convert gets **zero credit**. It is never
  dropped. The legacy `src/grade.py` headline drops these answers, so it is
  higher for runs with format errors.
- Participant score = mean of the 17 task means. Cohort score = mean over
  participants. Human benchmark = 81.73166% (wave 4 retest).
- 95% CIs: participant bootstrap, 10,000 replicates, seed 42, percentile.
  Contrasts between conditions are paired by participant.

```bash
python scripts/fetch_data.py                 # now also fetches wave_split/ (pinned revision)
python -m src.score_v6 --run-id <run_id>     # -> results/<run_id>/scoring_v6/ (Jay's file names and columns)
python scripts/v6_tables.py --preset matrixfix_2026_09   # -> results/final_analysis_v6/ (his final_analysis tables)
python scripts/fetch_v6_fixture.py           # once: Jay's regression fixture for the tests
python -m pytest tests/test_score_v6.py
```

`python -m src.grade` also writes the v6 outputs and puts the v6 headline
under `"v6"` in `summary.json`. The test suite replays Jay's embedded Qwen3-8B
Empty fixture: all 2,058 participant scores match his to 1e-12, through his
question-level path and through our per-column adapter. The bootstrap
reproduces his published human CI [81.42057, 82.03202] digit for digit.

### Team-standard generation (Jay's environment)

New runs also generate the way Jay's do:

| Setting | Jay (baselines, vector steering) | This pipeline now | Before 2026-10 |
|---|---|---|---|
| Persona input | `wave1_3_persona_text`; `full_persona` forbidden | same (`full_text_persona`); `persona_text` blocked | `persona_text` from `full_persona` (pilot) |
| Prompt | his `question_to_text`, one call per question | `src/prompts_v6.py`, copied verbatim | one call per scored column |
| Token budget | TE 16, MC 64, slider 16/128, matrix 256 | same | 64 for every item |
| Decoding | temperature 0, Qwen3 thinking off | same | same |
| Engine | baselines: vLLM 0.27.1, float16, seed 0, eager, chunked prefill (steering: EasySteer vLLM 0.26.0, float16) | baseline settings (`config.yaml`, `sagemaker_submit.py`) | vLLM 0.28.0, bfloat16 |
| Model revision | Qwen3-8B `b968826d` | pinned in `config.yaml` | unpinned |
| Steering controls | Correct vs Shuffled donor (seed-42 derangement) vs Zero, same prompt | `psii_demographic` vs `psii_demographic_shuffled` vs `demographic_zero_shot` | PSII compared with summary zero-shot only |

`full_persona` text gives the model each participant's Wave-4 answer to the
question being scored (it does for all 1,627 anchoring estimates where the
waves differ). `src/conditions.py` therefore refuses `persona_text`, and
`full_text_persona` reads `wave1_3_persona_text`. `persona_summary` holds only
waves 1–3 trait scores, so the summary runs stay valid. Their persona input is
still not Jay's.

`--elicitation auto` (the default) gives Jay's per-question requests to every
direct-answer condition. The grounded conditions keep per-column calls,
because their Park et al. CoT prompts are the method itself. `src/score_v6.py`
sends per-question replies through Jay's own conversion path. Per-column
replies go through the small adapter that it documents.
`tests/test_prompts_v6.py` rebuilds all 129,654 of Jay's Empty requests and
matches every request_id.

To compare PSII the way Jay compares vectors, run all three PSII conditions on
the same backend and the same GPU type, as he does (`same_engine_and_configuration_for_all_conditions`).
Then use Correct − Shuffled (identity) and Correct − Zero (injection):

```bash
python -m src.data                  # after fetch_data: adds wave1_3_persona_text + v6_requests.parquet
python -m src.run --condition psii_demographic          --backend transformers --personas all
python -m src.run --condition psii_demographic_shuffled --backend transformers --personas all
python -m src.run --condition demographic_zero_shot     --backend transformers --personas all
python scripts/v6_tables.py --run psii=RUN_A --run psii_shuffled=RUN_B --run psii_zero=RUN_C \
    --contrast psii:psii_shuffled --contrast psii:psii_zero
```

The table `psii_minus_zero_shot` in `results/final_analysis_v6/` compares PSII
with the summary zero-shot runs. These use a different prompt and a different
backend, so that contrast measures the whole method, not the injection.
Re-sync `data/processed/` to S3 before the next SageMaker job (it now holds
`v6_requests.parquet` and a larger `personas.parquet`). Run a smoke test
first, because the container now runs vLLM 0.27.1 in a new Python 3.12.13 venv.

### Run provenance and one environment per comparison

Every run can now be tied to its code, packages, GPU and data:

- `src/run.py` writes `runs/<run_id>/provenance.jsonl` (one line per session:
  git commit and dirty flag, GPUs, Python, key package versions, SHA-256 of the
  processed inputs) and `environment.txt` (every installed package). A resume
  in a different environment (other commit, GPU type, torch, transformers or
  vLLM) stops. Override: `--allow-env-change`.
- A real backend stops before it loads a model if any GPU does not match
  `config.yaml` `hardware.expected_gpu` (L40S, Jay's baseline GPU on AWS
  g6e.xlarge). It also stops if the checkout has uncommitted changes.
  Overrides: `--expected-gpu any`, `--allow-dirty`.
- `sagemaker_submit.py` takes the instance from `hardware.sagemaker_instance`.
  It refuses an instance with another GPU, refuses a dirty checkout, and sends
  the commit to the job, because the source upload has no `.git`.
- The container installs `container/requirements.lock` (exact versions with
  hashes, resolved for Python 3.12 x86_64 Linux: vLLM 0.27.1, torch 2.13.0,
  transformers 5.16.1, pandas 2.3.3, pyarrow 24.0.0). `sagemaker_entry.py`
  checks every pin before GPU work. To change a dependency, edit
  `container/requirements.in` and regenerate the lock with the command at its
  top. Run one smoke test after each regeneration.
- The lock needs Python 3.12, the version Jay's baseline notebooks record
  (3.12.13). On Python 3.11, vLLM 0.27.1 cannot start: its kernel warmup always
  imports `flashinfer.comm`, and flashinfer 0.6.16.post3 uses `array.array[int]`,
  which Python 3.11 rejects.
- The SageMaker image (`IMAGE` in `sagemaker_submit.py`, the PyTorch 2.4 DLC)
  has Python 3.11. Its Python only starts `sagemaker_entry.py`. The entry script
  builds a Python 3.12.13 venv with the Colab campaign's commands
  (`uv venv --python 3.12.13`, `uv pip sync --require-hashes`). Then it runs
  itself again in the venv, without the image's `PYTHONPATH` and with
  `venv/bin` first on `PATH`. The staged source has no `requirements.txt`, so
  the SageMaker toolkit installs nothing with Python 3.11. The venv build needs
  internet access to PyPI and GitHub (for CPython).
- torch 2.13.0 is a CUDA 13.0 build, so it needs NVIDIA driver 580 or later.
  Every job log from 2026-08-27 to 2026-09-09 (19 jobs on g5, g6 and g6e) shows
  host driver 595.91.07. A g6e job on 2026-08-27 ran torch 2.13.0 with vLLM on
  that driver. AWS controls the host driver, so check it in each new job. The
  first lines of each job log show `Current installed NVIDIA driver version is ...`,
  and `provenance.jsonl` records the driver.
- The venv holds only the lock, and the lock has no `boto3`. A job that sets
  `DURABLE_RESULTS_S3_URI` therefore stops before it loads a model. Only
  `scripts/prepare_psii_continuation.py` sets it. Add `boto3` to
  `container/requirements.in` before such a job. That script also requests
  ml.g5.xlarge (A10G), which the L40S GPU check refuses.
- `scripts/v6_tables.py` compares two runs only if they share GPU type,
  backend, dtype, model revision and torch/transformers/vLLM versions. It
  writes `environment_check.csv`. The September 2026 runs have no provenance
  record, and SageMaker history shows that they used L4, L40S and A10G GPUs
  and two backends. Their tables are therefore marked provisional.

L40S costs more than L4 or A10G. Use `--spot` where the job can resume.

### Colab A100 recompute

`notebooks/colab/twin2k_persona_enrichment_a100.ipynb` runs the persona-enrichment
method on one Colab A100, and with `RUN_BASELINE = True` also its zero-shot baseline.
Since 2026-10-30, `colab-a100-v2` runs only the method. Another team member ran the
baselines, and only the Qwen3-0.6B baseline ran on the A100. The notebook checks out this branch at a
pinned commit from a git bundle on Drive (or GitHub), builds a Python 3.12.13 venv
from `container/requirements.lock`, writes every run, cache, log and result to
Google Drive, resumes after a disconnect, and scores with v6. Colab runs set
`EXPECTED_GPU=A100`, so compare them only with other A100 runs. With Colab Pro+
background execution, the notebook keeps running for up to 24 hours after the tab
is closed. This is the route for long unattended campaigns (`colab-a100-v2`).
Drive uploads a file only after it is closed, and `raw.jsonl` stays open for a
whole answer stage. So while `run.py` runs, the notebook writes a closed copy
(`raw.jsonl.snapshot`) every 5 minutes, and the next session restores it before
it resumes. In the first `colab-a100-v2` session, the 1.7B method's `raw.jsonl`
was still missing from Drive 3.6 hours into its answer stage. A runtime that stops
during a write can leave part of a row at the end of `raw.jsonl`. Before a resume,
the notebook removes that part, because `run.py` appends to the file.

`notebooks/colab/cli/` runs the same steps from a terminal with Google's Colab CLI
(`uv tool install google-colab-cli`). The `colab-a100-v1` campaign ran this way on
2026-10-28 and was lost. Its outputs were on the VM's local disk because Drive
was not mounted yet. The client laptop slept, the CLI connection dropped, and the
VM stopped about 30 minutes later, after about 10.5 hours. Use the CLI only with
Drive mounted first and a client that stays connected. The steps were:

1. `colab new -s twin2k-a100 --gpu A100`, then upload a `git bundle` of this
   branch and the four scripts to `/content`. No GitHub token is needed.
2. `prebuild.sh` checks out the pinned commit and builds the locked venv.
3. `sync.sh` (in the background) archives each finished run in
   `/content/campaign/archive/`. It copies the campaign to
   `MyDrive/twin2k-slm-colab-a100` after `colab drivemount`.
4. `colab exec -f keeper.py --timeout 172800` starts `colab_campaign.py`
   (setup, all four models, tables) as a detached process. The keeper keeps the
   kernel busy, because Colab keeps a CLI session alive only while its kernel is
   active.

Replicates Toubia et al.'s persona-prompt protocol ([Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500), [paper](https://arxiv.org/abs/2505.17479)) with `meta-llama/Llama-3.2-3B-Instruct`, zero-shot — the first person-level accuracy numbers below 7B.

**Anchors:** random 59.17% · frontier best 71.72% (GPT-4.1-mini, text persona) · human test-retest 81.72%.

The grader is a faithful port of the authors' evaluation code and is **gate-validated**: run on their own released CSVs it reproduces 81.73 / 71.71 / 59.27 (paper: 81.72 / 71.72 / 59.17-with-unseeded-RNG).

## Pipeline (run in order)

```bash
python scripts/fetch_data.py        # download dataset files into data/raw (append-only)
python -m src.data                  # build personas/items/truth parquets + pilot sample
python scripts/audit_data.py        # sanity: 2058 personas, 122 items, 17 tasks
python scripts/validate_grader.py   # ⛔ GATE: must reproduce the paper's numbers

# zero-shot conditions (pilot: 100 personas × ~90 answered items each)
python -m src.run --condition persona_summary_zero_shot --backend vllm
python -m src.run --condition persona_text_zero_shot    --backend vllm   # ~35K-token prompts; prefix caching makes this tractable

# rich self-report grounding (Park et al. 2024, arXiv:2411.10109):
# expert reflections + per-item routing + grounded CoT — the harness runs all
# three stages in order and caches reflections/ and routing/ across runs
python -m src.run --condition rich_self_report_grounding_summary --backend vllm
python -m src.run --condition rich_self_report_grounding_text    --backend vllm
# ablations: *_nocot (notes, no chain of thought) and *_noreflect (CoT, no notes)

python -m src.grade --run-id <run_id>       # run_id printed by src.run (legacy + v6 outputs)
python -m src.score_v6 --run-id <run_id>    # team-standard v6 score only
python scripts/report.py --run-id <run_id> [--compare <run_id2>]

# ladder results table (teammate schema: model/parameters/condition/N/accuracy/CIs)
python scripts/results_table.py --random            # once: Uniform Random row
python scripts/results_table.py --add <run_id> --model-name "Qwen3-4B" --parameters 4B
```

Runs are resumable (append-only `runs/{run_id}/raw.jsonl`; restart skips completed calls). Smoke-test the plumbing anywhere with `--backend mock --limit-personas 2 --limit-items 8`.

## Conditions

`src/conditions.py` is the registry; the `condition` string is what lands in
`results/results_table.csv`. The zero-shot rows reproduce the original pilot
byte-for-byte. `rich_self_report_grounding_*` implements the Park et al.
generative-agent architecture on Twin-2K-500 self-reports: four expert
reflections per persona (psychologist / behavioral economist / political
scientist / demographer, cached in `reflections/`), a per-item expert routing
step (122 calls total, cached in `routing/`), and step-by-step grounded
prediction. `empty_persona_zero_shot` exists as the no-persona floor but has
NOT been reconciled with the teammate's independent implementation — reproduce
her numbers before comparing across harnesses.

## PSII (method 2)

`psii_demographic` implements Parametric Social Identity Injection (Wang et
al., KDD'26, arXiv:2603.16142; code mirrored from github.com/halsayxi/PSII): a
short demographic profile in the prompt plus per-attribute identity vectors
added to hidden states (coef 2.0, positions=all, seeded Gaussian noise) at
depth-tiered layers (50/64/79% — matches their per-model `vector_q_codes`).
Twin-2K's 14 wave-1 demographics are the attributes; the multilingual value-
vector branch is dropped (monolingual sample — equals their reported
`demographic_vectors,prompt_engineering` ablation). `demographic_zero_shot` is
the same prompt with no injection, isolating the representation-level effect.

```bash
python scripts/build_psii_vectors.py --model Qwen/Qwen3-4B   # once per model
python -m src.run --condition psii_demographic     --backend transformers  # hooks -> no vllm
python -m src.run --condition demographic_zero_shot --backend vllm
```

On SageMaker the entry script builds missing vectors in-container
automatically; pass `--backend transformers` to `sagemaker_submit.py` for the
psii condition. Noise σ defaults to 0.3 (their qwen2.5-7B value) pending
per-model sensitivity calibration — logged as a deviation.

## Cost accounting

Every model call (reflect / route / predict) is metered into
`runs/{run_id}/cost.jsonl` and rolled up to `cost.json`: calls, prompt and
completion tokens, wall-clock, GPU-hours, and dollars via `cost:` in
`config.yaml` (`gpu_hourly_usd` for rented GPUs, `api_usd_per_mtok_*` for
hosted APIs), plus a straight-line projection to the full N=2,058. The report
and the results table both carry the cost columns.

## Key design points

- **Metric**: the team standard is v6 (`src/score_v6.py`, see above). The legacy metric (`src/metric.py`): binary → match; numeric → `1 − |Δ|/range`; anchoring estimates decile-binned on the pooled wave1-3 distribution; aggregation respondent → task → mean-over-tasks → mean-over-respondents. Unparseable answers are *dropped* under the authors' protocol; we also report a worst-case headline where they score 0.
- **Prompts** (`prompts/`, `src/prompts.py`): authors' persona header, separator, system instruction and question layouts verbatim; per-question elicitation with a minimal answer contract (logged deviation).
- **Anchoring items** carry their unscored anchor question ("more or fewer than 12/65…") in the same call — the anchor is the experimental condition.
- All deviations from the Toubia protocol are auto-listed in every report.

## Repo guardrails

See `CLAUDE.md`: `data/raw` is append-only, runs/results are never overwritten, all randomness is seeded from config, parser changes require re-grading from `raw.jsonl` (never re-querying the model).
