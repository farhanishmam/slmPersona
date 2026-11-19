"""Extract Jay's v6 regression fixture into data/fixtures/ (gitignored).

His condition-aware scorer embeds the historical Qwen3-8B Empty-persona v6 run:
482 unique raw generations plus the 2,058 participant summaries his scorer
produced from them (overall 65.36130896803167%). This script decodes both,
checks them against the SHA-256 values frozen in his notebook, and rebuilds
which generation each participant saw by re-rendering his Empty prompts
(request_id = sha256 of prompt + decoding settings, as in his notebook).

    python scripts/evaluation/fetch_v6_fixture.py      # reads the notebooks from git

Writes data/fixtures/v6_empty_qwen3_8b/
    replies_by_question.csv.gz        pid, request_order, qid, question_type, request_id, raw
    reference_participant_summary.csv his per-participant results

tests/test_score_v6.py replays the fixture through src/v6_core.py and
src/score_v6.py and requires every participant to match to 1e-12.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import pathlib
import re
import subprocess
import sys

import pandas as pd

ROOT = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file())
sys.path.insert(0, str(ROOT))
from src import score_v6  # noqa: E402

OUT = ROOT / "data" / "fixtures" / "v6_empty_qwen3_8b"
# Pinned commits on farhanishmam/slmPersona (Jay later moved the scorer into
# notebooks/qwen3_8b_alpha1/ with identical bytes, sha256 453fc49c...).
SCORER_NB = ("30c3198", "notebooks/qwen3_8b_alpha1/twin2k_qwen3_8b_block17_condition_aware_rescorer_v6.ipynb")
EMPTY_NB = ("d6094b7", "notebooks/empty_text_production/empty-persona-baseline.ipynb")
# Frozen in Jay's notebook (HISTORICAL_GENERATIONS_SHA256 / HISTORICAL_PARTICIPANT_SUMMARY_SHA256).
GENERATIONS_SHA256 = "a3e6259a41a02dcea9816062c027b6b6a8f23964d67ade7631dd3c06e1391c6a"
SUMMARY_SHA256 = "d7af504926c819c3bd0685971966ff71961b2399015b1ea90c58cf831857f790"
FIXTURE_CELL = 29  # "EMBEDDED HISTORICAL EMPTY-v6 REGRESSION FIXTURE"
PROMPT_CELLS = (15, 16, 17, 19, 30, 41)  # Empty notebook: renderer, system prompt, max_tokens, request id


def _notebook(ref: str, path: str, override: str | None) -> dict:
    if override:
        return json.loads(pathlib.Path(override).read_text(encoding="utf-8"))
    return json.loads(subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"]))


def _cell(nb: dict, i: int) -> str:
    return "".join(nb["cells"][i]["source"])


def _decode(src: str, name: str, sha: str) -> bytes:
    m = re.search(name + r'\s*=\s*"""(.*?)"""', src, re.S)
    data = gzip.decompress(base64.b64decode(m.group(1).strip().encode("ascii")))
    if hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError(f"{name}: SHA-256 differs from the value frozen in Jay's notebook")
    return data


class _QwenChat:
    """Qwen3 chat template, enable_thinking=False (no tools). Correctness is
    checked below: every rebuilt request_id must exist in the fixture."""

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


class _SamplingParams:
    def __init__(self, temperature, max_tokens):
        self.temperature, self.max_tokens = temperature, max_tokens


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer-notebook", help="local copy instead of git show " + ":".join(SCORER_NB))
    ap.add_argument("--empty-notebook", help="local copy instead of git show " + ":".join(EMPTY_NB))
    args = ap.parse_args()

    scorer = _notebook(*SCORER_NB, args.scorer_notebook)
    empty = _notebook(*EMPTY_NB, args.empty_notebook)
    fixture_src = _cell(scorer, FIXTURE_CELL)
    generations = json.loads(_decode(fixture_src, "HISTORICAL_GENERATIONS_GZIP_BASE64", GENERATIONS_SHA256))
    reference = pd.read_csv(io.BytesIO(_decode(fixture_src, "HISTORICAL_PARTICIPANT_SUMMARY_GZIP_BASE64", SUMMARY_SHA256)))

    ns = {"tokenizer": _QwenChat(), "SamplingParams": _SamplingParams}
    exec("import hashlib, json", ns)
    for i in PROMPT_CELLS:
        exec(_cell(empty, i), ns)

    cohort = score_v6.load_cohort()
    rows, misses = [], 0
    for pid in cohort.order:
        for order, item in enumerate(cohort.people[pid].items):
            q = item["question"]
            prompt = ns["build_empty_persona_prompt"](q, context_text=item.get("context_text", ""))
            rid = ns["request_id_for"](prompt, ns["sampling_params_for_question"](q).max_tokens)
            if rid not in generations:
                misses += 1
                continue
            rows.append({"pid": pid, "request_order": order, "qid": q.get("QuestionID"),
                         "question_type": q.get("QuestionType"), "request_id": rid,
                         "raw": generations[rid]["raw"]})
    if misses:
        raise RuntimeError(f"{misses} participant questions have no fixture generation")

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "replies_by_question.csv.gz", index=False, compression="gzip")
    reference.to_csv(OUT / "reference_participant_summary.csv", index=False)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(rows)} participant questions, {len(reference)} reference rows")


if __name__ == "__main__":
    main()
