# PSII runbook (for a GPU machine outside Colab)

This file tells a person or an agent how to run the PSII experiment on Twin-2K-500
for Qwen3 0.6B / 1.7B / 4B / 8B. It uses the same pinned code as the Colab smoke
test of 2026-11-05.

## What the experiment is

Three conditions per model (Jay's Correct / Shuffled / Zero):

| Key | Condition | Injected vectors |
|---|---|---|
| correct | `psii_demographic` | the person's own |
| shuffled | `psii_demographic_shuffled` | a donor's (seed-42 derangement) |
| zero | `demographic_zero_shot` | none |

All three conditions get the same prompt (a 14-item demographic profile and one
question per call). Correct − Shuffled is the main contrast. Correct − Zero is
the second contrast.

## Rules

1. Check out exactly commit `8127259ac6adf508f15e0848012b789a7ebd6d7f`. Do not
   edit tracked files. `run.py` refuses a dirty checkout, and it refuses to resume
   a run under different code.
2. Run all three conditions of one model on one GPU type, with the backend
   `transformers` (vLLM has no hooks for the injection).
3. Choose settings only on the 200-person development cohort. Do not look at
   holdout results (the other 1,858 people) to choose settings.
4. Never delete or overwrite anything in `runs/` or `results/`. A stopped run
   resumes when you run the same command again (same `--run-id`).
5. Never modify `data/raw/`.

## 1. Setup

Requirements: Linux, one NVIDIA GPU (the smoke test used an A100-SXM4-40GB),
`git`, and `uv`. You need read access to the private repo
`farhanishmam/slmPersona`.

The vector banks (2.7 MB, 300 files) are in `repair/psii_vectors.tar.gz` on the branch
head, not in the pinned commit. Extract them before the checkout. `psii_vectors/` is
ignored by git, so the files stay after the checkout, and the checkout stays clean.

```bash
git clone --branch pipeline/matrix-fix-reruns https://github.com/farhanishmam/slmPersona.git && cd slmPersona
tar -xzf repair/psii_vectors.tar.gz    # creates psii_vectors/qwen3-*/
git checkout 8127259ac6adf508f15e0848012b789a7ebd6d7f
uv venv .venv --python 3.12.13
uv pip sync --require-hashes --python .venv/bin/python container/requirements.lock
source .venv/bin/activate
python -c "import pathlib, sagemaker_entry; sagemaker_entry.verify_lock(pathlib.Path('container/requirements.lock'))"
python scripts/fetch_data.py
python -m src.data
```

Check the vector banks against the manifest, and check that the checkout is clean:

```bash
python - <<'EOF'
import hashlib, json, pathlib
m = json.loads(pathlib.Path("repair/psii_vector_manifest.json").read_text())
bad = [f"{model}/{name}" for model, files in m.items() for name, digest in files.items()
       if hashlib.sha256((pathlib.Path("psii_vectors") / model / name).read_bytes()).hexdigest() != digest]
print("vector files that differ:", bad or "none")
EOF
git status --porcelain    # must print nothing
```

Set the GPU check to your GPU name. Every visible GPU must contain this text:

```bash
export EXPECTED_GPU=A100    # or the name of your GPU type
```

## 2. The people

```bash
python - <<'EOF'
import yaml, pandas as pd
from src import psii
c = yaml.safe_load(open("config.yaml"))["psii"]["dev_cohort"]
pids = pd.read_parquet("data/processed/personas.parquet", columns=["pid"])["pid"].tolist()
dev = psii.dev_cohort(pids, c["n"], c["seed"])
open("dev_pids.txt", "w").write(",".join(map(str, dev)))
open("holdout_pids.txt", "w").write(",".join(str(p) for p in sorted(pids) if p not in set(dev)))
print(len(dev), "development,", len(pids) - len(dev), "holdout")
EOF
```

## 3. Development cohort (do this first)

Choose a tag for this campaign, for example `mentor-psii-v1`. For one model:

```bash
MODEL=Qwen/Qwen3-8B; SHORT=qwen3-8b; TAG=dev200-mentor-psii-v1
python scripts/psii_injection_ratio.py --model $MODEL --pids $(cut -d, -f1-4 dev_pids.txt) \
    --out results/psii_check_$TAG/${SHORT}_injection.json
for COND in psii_demographic psii_demographic_shuffled demographic_zero_shot; do
    RID=${SHORT}_${COND}_${TAG}
    python -m src.run --condition $COND --backend transformers --model $MODEL \
        --pids "$(cat dev_pids.txt)" --run-id $RID
    python -m src.score_v6 --run-id $RID --allow-missing    # --allow-missing: 200 of 2,058 people
done
python scripts/psii_smoke_report.py --runs-dir runs --results-dir results \
    --run ${SHORT}_psii_demographic_${TAG} --run ${SHORT}_psii_demographic_shuffled_${TAG} \
    --run ${SHORT}_demographic_zero_shot_${TAG} \
    --injection-dir results/psii_check_$TAG --out results/psii_check_$TAG
```

Read `results/psii_check_<TAG>/smoke_report.md`. It gives the accuracy, Jay's format gate
(any invalid question or zero-credit field fails), reply problems, and the size of the
injection next to the hidden state.

## 4. Holdout (only after the development result is read)

Use the same commands with `--pids "$(cat holdout_pids.txt)"`, a new tag (for example
`holdout-mentor-psii-v1`), and `python -m src.score_v6 --run-id $RID --allow-missing`.
Then make Jay's tables:

```bash
python scripts/v6_tables.py --results-dir results --out results/final_analysis_$TAG \
    --run correct=${SHORT}_psii_demographic_${TAG} \
    --run shuffled=${SHORT}_psii_demographic_shuffled_${TAG} \
    --run zero=${SHORT}_demographic_zero_shot_${TAG} \
    --contrast correct:shuffled --contrast correct:zero
```

## Cost and time (measured in the Colab smoke test, A100 40 GB)

Seconds per answer: 0.48–0.62 (zero), 0.53–0.94 (correct, shuffled). One condition has
129,654 answers for all 2,058 people.

| Model | A100-hours, all 2,058 people, 3 conditions | Development cohort (200) |
|---|---|---|
| Qwen3-0.6B | ~57 | ~6 |
| Qwen3-1.7B | ~57 | ~6 |
| Qwen3-4B | ~85 | ~8 |
| Qwen3-8B | ~85 | ~8 |

Add about 15% as a margin. Other GPU types will differ.

## Smoke test result (2026-11-05, 10 development people, Colab A100)

| Model | Correct | Shuffled | Zero |
|---|---|---|---|
| 0.6B | 48.62 | 47.62 | 50.02 |
| 1.7B | 54.53 | 58.98 | 58.71 |
| 4B | 57.45 | 57.61 | 68.86 |
| 8B | 51.27 | 53.26 | 64.66 |

The injection lowered accuracy for every model, and Correct was not better than Shuffled.
Six of the eight PSII runs failed Jay's format gate, and all four Zero runs passed. At the
deepest injection layer, the injection is 31–64% of the hidden-state norm. Jay's 8B steering
passed his format gate at 12% and failed it at 23%. So the current strength (coef 2.0) is
probably too strong. Changing it is a change to the PSII method, so decide it with the
team, and test it on the development cohort only.

## Deviations from the Toubia protocol

- One call per question, with Jay's v6 renderer (`src/prompts_v6.py`), not one block per call.
- The prompt holds a 14-item Wave-1 demographic profile, not the persona text.
- PSII adds vectors at three depth tiers (50% / 64% / 79% of the layers), coef 2.0, and
  seeded noise with std 0.3 (the PSII authors' Qwen2.5-7B value) for every model.
- Transformers backend, float16. The vectors were built in bfloat16.
- `src/psii.py` lists the other adaptations.
