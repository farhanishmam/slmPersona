# twin2k-slm — Zero-Shot SLM Replication on Twin-2K-500

Replicates Toubia et al.'s persona-prompt protocol ([Twin-2K-500](https://huggingface.co/datasets/LLM-Digital-Twin/Twin-2K-500), [paper](https://arxiv.org/abs/2505.17479)) with `meta-llama/Llama-3.2-3B-Instruct`, zero-shot — the first person-level accuracy numbers below 7B.

**Anchors:** random 59.17% · frontier best 71.72% (GPT-4.1-mini, text persona) · human test-retest 81.72%.

The grader is a faithful port of the authors' evaluation code and is **gate-validated**: run on their own released CSVs it reproduces 81.73 / 71.71 / 59.27 (paper: 81.72 / 71.72 / 59.17-with-unseeded-RNG).

## Setup (GPU box, RTX 5070 Ti)

```bash
git clone <this repo> && cd twin2k-slm
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
# vLLM with Blackwell (sm_120) support needs recent wheels + CUDA 12.8 torch:
uv pip install vllm --torch-backend=cu128

# gated Llama access (accept license at hf.co/meta-llama/Llama-3.2-3B-Instruct first)
export HF_TOKEN=hf_...
```

## Pipeline (run in order)

```bash
python scripts/fetch_data.py        # download dataset files into data/raw (append-only)
python -m src.data                  # build personas/items/truth parquets + pilot sample
python scripts/audit_data.py        # sanity: 2058 personas, 122 items, 17 tasks
python scripts/validate_grader.py   # ⛔ GATE: must reproduce the paper's numbers

# pilot: 100 personas × ~90 answered items each
python -m src.run --variant persona_summary --backend vllm
python -m src.run --variant persona_text    --backend vllm   # ~35K-token prompts; prefix caching makes this tractable

python -m src.grade --run-id <run_id>       # run_id printed by src.run
python scripts/report.py --run-id <text_run_id> --compare <summary_run_id>
```

Runs are resumable (append-only `runs/{run_id}/raw.jsonl`; restart skips completed calls). Smoke-test the plumbing anywhere with `--backend mock --limit-personas 2 --limit-items 8`.

## Key design points

- **Metric** (`src/metric.py`): binary → match; numeric → `1 − |Δ|/range`; anchoring estimates decile-binned on the pooled wave1-3 distribution; aggregation respondent → task → mean-over-tasks → mean-over-respondents. Unparseable answers are *dropped* under the authors' protocol; we also report a worst-case headline where they score 0.
- **Prompts** (`prompts/`, `src/prompts.py`): authors' persona header, separator, system instruction and question layouts verbatim; per-question elicitation with a minimal answer contract (logged deviation).
- **Anchoring items** carry their unscored anchor question ("more or fewer than 12/65…") in the same call — the anchor is the experimental condition.
- All deviations from the Toubia protocol are auto-listed in every report.

## Repo guardrails

See `CLAUDE.md`: `data/raw` is append-only, runs/results are never overwritten, all randomness is seeded from config, parser changes require re-grading from `raw.jsonl` (never re-querying the model).
