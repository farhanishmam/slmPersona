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

python -m src.grade --run-id <run_id>       # run_id printed by src.run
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

### Cost accounting

Every model call (reflect / route / predict) is metered into
`runs/{run_id}/cost.jsonl` and rolled up to `cost.json`: calls, prompt and
completion tokens, wall-clock, GPU-hours, and dollars via `cost:` in
`config.yaml` (`gpu_hourly_usd` for rented GPUs, `api_usd_per_mtok_*` for
hosted APIs), plus a straight-line projection to the full N=2,058. The report
and the results table both carry the cost columns.

### Key design points

- **Metric** (`src/metric.py`): binary → match; numeric → `1 − |Δ|/range`; anchoring estimates decile-binned on the pooled wave1-3 distribution; aggregation respondent → task → mean-over-tasks → mean-over-respondents. Unparseable answers are *dropped* under the authors' protocol; we also report a worst-case headline where they score 0.
- **Prompts** (`prompts/`, `src/prompts.py`): authors' persona header, separator, system instruction and question layouts verbatim; per-question elicitation with a minimal answer contract (logged deviation).
- **Anchoring items** carry their unscored anchor question ("more or fewer than 12/65…") in the same call — the anchor is the experimental condition.
- All deviations from the Toubia protocol are auto-listed in every report.

### Repo guardrails

See `CLAUDE.md`: `data/raw` is append-only, runs/results are never overwritten, all randomness is seeded from config, parser changes require re-grading from `raw.jsonl` (never re-querying the model).
