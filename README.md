# slmPersona

## Baselines (empty + full persona)

### Main results

| Model | Empty persona | Full-text persona (95% CI) | Full − Empty (95% CI) | Full human-relative (95% CI) |
|---|---:|---:|---:|---:|
| Qwen3-0.6B | 56.8780% | 59.2294% [58.9283, 59.5293] | **+2.3514 pp** [+2.1989, +2.5014] | 72.4681% [71.9916, 72.9417] |
| Qwen3-1.7B | 60.1969% | 63.2170% [62.9300, 63.5059] | **+3.0201 pp** [+2.7173, +3.3160] | 77.3470% [76.9235, 77.7746] |
| Qwen3-4B | 66.0499% | 64.0670% [63.7528, 64.3801] | **−1.9828 pp** [−2.1971, −1.7657] | 78.3871% [77.9426, 78.8446] |
| Qwen3-8B | 65.3613% | 66.2109% [65.9130, 66.5074] | **+0.8496 pp** [+0.5822, +1.1196] | 81.0101% [80.5618, 81.4607] |
| Human retest | — | 81.7317% [81.4206, 82.0320] | — | 100% |

Full-text persona conditioning improved aggregate accuracy for Qwen3-0.6B,
1.7B, and 8B, but reduced accuracy for Qwen3-4B. The participant-level paired
bootstrap 95% CI for the Full − Empty effect excluded zero for all four models.

### Largest task-level persona effects

| Model | Largest positive effect | Δ (95% CI) | Largest negative effect | Δ (95% CI) |
|---|---|---:|---|---:|
| Qwen3-0.6B | Sunk cost | **+28.423 pp** [+26.446, +30.367] | False consensus | **−7.895 pp** [−8.288, −7.496] |
| Qwen3-1.7B | WTA/WTP | **+39.018 pp** [+36.745, +41.248] | False consensus | **−9.985 pp** [−10.465, −9.493] |
| Qwen3-4B | Allais | **+10.155 pp** [+7.094, +13.217] | Less is more | **−30.644 pp** [−31.346, −29.938] |
| Qwen3-8B | Allais | **+19.388 pp** [+16.424, +22.255] | Dominator neglect | **−13.120 pp** [−15.890, −10.350] |

Persona effects were highly task- and model-dependent, including large
cross-model sign reversals. Task-level intervals are pointwise participant
bootstrap 95% CIs and are not corrected for multiple comparisons.

### Evaluation setup

| Item | Setting |
|---|---|
| Dataset | Twin-2K-500 |
| Participants | 2,058 |
| Evaluation tasks | 17 |
| Models | Qwen3-0.6B, 1.7B, 4B, 8B |
| Empty condition | Zero-shot with no persona text |
| Full-text condition | `wave1_3_persona_text` |
| Held-out target | Waves 1–3 answers to Wave-4 questions |
| Human benchmark | Wave-4 retest vs. Waves 1–3 answers |
| Random baseline | 59.1743% |
| Human accuracy | 81.7317% |
| Decoding | Temperature 0, thinking disabled |
| Aggregation | Equal mean across 17 tasks per participant |
| Bootstrap | Participant-level, 10,000 replicates, seed 42 |
| Scorer | `corrected_official_anchor_pooling_parser_v6` |

### Detailed results

- [Full-text bootstrap confidence intervals](results/final_analysis/full_text_persona_bootstrap_ci_v6.csv)
- [Paired Full − Empty bootstrap](results/final_analysis/full_minus_empty_paired_bootstrap.csv)
- [Task-level Full − Empty effects](results/final_analysis/task_level_full_vs_empty_long.csv)
- [Task-level paired bootstrap confidence intervals](results/final_analysis/task_level_paired_bootstrap_ci.csv)

## twin2k-slm — Zero-Shot SLM Replication on Twin-2K-500

### Pipeline update: corrected matrix questions and completed reruns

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

### Team-standard scoring (v6, same as the baselines and vector-steering branches)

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

#### Team-standard generation (Jay's environment)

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
first, because the container now pins vLLM 0.27.1.

#### Run provenance and one environment per comparison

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
  hashes, resolved for Python 3.11 x86_64 Linux: vLLM 0.27.1, torch 2.13.0,
  transformers 5.16.1, pandas 2.3.3, pyarrow 24.0.0). `sagemaker_entry.py`
  checks every pin before GPU work. To change a dependency, edit
  `container/requirements.in` and regenerate the lock with the command at its
  top. Run one smoke test after each regeneration, because the lock is
  resolved, not yet installed in a job.
- `scripts/v6_tables.py` compares two runs only if they share GPU type,
  backend, dtype, model revision and torch/transformers/vLLM versions. It
  writes `environment_check.csv`. The September 2026 runs have no provenance
  record, and SageMaker history shows that they used L4, L40S and A10G GPUs
  and two backends. Their tables are therefore marked provisional.

L40S costs more than L4 or A10G. Use `--spot` where the job can resume.

#### Colab A100 recompute

`notebooks/colab/twin2k_persona_enrichment_a100.ipynb` runs the persona-enrichment
method and its zero-shot baseline on one Colab A100. It clones this branch at a
pinned commit, builds a Python 3.11 venv from `container/requirements.lock`, writes
every run, cache and result to Google Drive, resumes after a disconnect, and
scores with v6. Colab runs set `EXPECTED_GPU=A100`, so compare them only with
other A100 runs.

Replicates Toubia et al.'s persona-prompt protocol ([Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500), [paper](https://arxiv.org/abs/2505.17479)) with `meta-llama/Llama-3.2-3B-Instruct`, zero-shot — the first person-level accuracy numbers below 7B.

**Anchors:** random 59.17% · frontier best 71.72% (GPT-4.1-mini, text persona) · human test-retest 81.72%.

The grader is a faithful port of the authors' evaluation code and is **gate-validated**: run on their own released CSVs it reproduces 81.73 / 71.71 / 59.27 (paper: 81.72 / 71.72 / 59.17-with-unseeded-RNG).

### Setup (GPU box, RTX 5070 Ti)

```bash
git clone <this repo> && cd twin2k-slm
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
# vLLM with Blackwell (sm_120) support needs recent wheels + CUDA 12.8 torch:
uv pip install vllm --torch-backend=cu128

# gated Llama access (accept license at hf.co/meta-llama/Llama-3.2-3B-Instruct first)
export HF_TOKEN=hf_...
```

### Pipeline (run in order)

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

### Conditions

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

### PSII (method 2)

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

### Cost accounting

Every model call (reflect / route / predict) is metered into
`runs/{run_id}/cost.jsonl` and rolled up to `cost.json`: calls, prompt and
completion tokens, wall-clock, GPU-hours, and dollars via `cost:` in
`config.yaml` (`gpu_hourly_usd` for rented GPUs, `api_usd_per_mtok_*` for
hosted APIs), plus a straight-line projection to the full N=2,058. The report
and the results table both carry the cost columns.

### Key design points

- **Metric**: the team standard is v6 (`src/score_v6.py`, see above). The legacy metric (`src/metric.py`): binary → match; numeric → `1 − |Δ|/range`; anchoring estimates decile-binned on the pooled wave1-3 distribution; aggregation respondent → task → mean-over-tasks → mean-over-respondents. Unparseable answers are *dropped* under the authors' protocol; we also report a worst-case headline where they score 0.
- **Prompts** (`prompts/`, `src/prompts.py`): authors' persona header, separator, system instruction and question layouts verbatim; per-question elicitation with a minimal answer contract (logged deviation).
- **Anchoring items** carry their unscored anchor question ("more or fewer than 12/65…") in the same call — the anchor is the experimental condition.
- All deviations from the Toubia protocol are auto-listed in every report.

### Repo guardrails

See `CLAUDE.md`: `data/raw` is append-only, runs/results are never overwritten, all randomness is seeded from config, parser changes require re-grading from `raw.jsonl` (never re-querying the model).
