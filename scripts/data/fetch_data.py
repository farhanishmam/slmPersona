"""Download all required Twin-2K-500 files from HuggingFace into data/raw/.

Idempotent: skips files that already exist. data/raw/ is append-only — never
modified after download (see CLAUDE.md).

Usage: python scripts/data/fetch_data.py
"""

import pathlib
import shutil

from huggingface_hub import hf_hub_download, list_repo_files

REPO = "LLM-Digital-Twin/Twin-2K-500"
# wave_split feeds the team-standard v6 scorer (src/score_v6.py); pinned to the
# revision in Jay's notebooks so truth and question objects are identical.
V6_REVISION = "f883165a3026fde855dfd448e0cd16443ab257b6"
RAW = next(parent for parent in pathlib.Path(__file__).resolve().parents if (parent / "config.yaml").is_file()) / "data" / "raw"

STATIC_FILES = [
    "README.md",
    "question_catalog_and_human_response_csv/question_catalog.json",
    "question_catalog_and_human_response_csv/question_catalog_README.md",
    "question_catalog_and_human_response_csv/generate_catalog_and_csvs.py",
    "question_catalog_and_human_response_csv/wave1_3_response.csv",
    "question_catalog_and_human_response_csv/wave1_3_response_label.csv",
    "question_catalog_and_human_response_csv/wave4_response.csv",
    "question_catalog_and_human_response_csv/wave4_response_label.csv",
    "LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human/responses_llm_imputed_formatted.csv",
    "LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human/responses_wave1_3_formatted.csv",
    "LLM_simulation_results/GPT4.1-mini-simulation-llm-vs-human/responses_wave4_formatted.csv",
    "LLM_simulation_results/wave4_formatted_to_catalog_mapping.json",
    "LLM_simulation_results/wave4_formatted_to_catalog_mapping_README.md",
]


def fetch(repo_file: str, revision: str | None = None) -> pathlib.Path:
    dest = RAW / repo_file
    if dest.exists():
        print(f"skip (exists): {repo_file}")
        return dest
    cached = hf_hub_download(REPO, repo_file, repo_type="dataset", revision=revision)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(cached, dest)
    print(f"fetched: {repo_file}")
    return dest


def main() -> None:
    for f in STATIC_FILES:
        fetch(f)
    chunks = [
        f
        for f in list_repo_files(REPO, repo_type="dataset")
        if f.startswith("full_persona/chunks/") and f.endswith(".parquet")
    ]
    for f in sorted(chunks):
        fetch(f)
    wave_chunks = [
        f
        for f in list_repo_files(REPO, repo_type="dataset", revision=V6_REVISION)
        if f.startswith("wave_split/chunks/") and f.endswith(".parquet")
    ]
    for f in sorted(wave_chunks):
        fetch(f, revision=V6_REVISION)
    print("done.")


if __name__ == "__main__":
    main()
