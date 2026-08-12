"""Prompt construction.

Mirrors the authors' text-simulation prompt (persona header, separator, system
instruction, and per-type question rendering are verbatim from
data/raw/authors_repo/text_simulation/). DEVIATIONS, logged in every report:
one question per call (not their full-block JSON protocol), a minimal
answer-format contract instead of their JSON schema, and Matrix rows asked
individually.
"""

from __future__ import annotations

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "prompts"


def _load(name: str) -> str:
    return (PROMPTS / name).read_text()


SYSTEM = _load("system.txt").strip()
HEADER = _load("combined_header.txt")
SEPARATOR = _load("combined_separator.txt")
INSTRUCTION = _load("per_question_instruction.txt")
FORMAT_CHOICE = _load("format_choice.txt")
FORMAT_NUMERIC = _load("format_numeric.txt")
FORMAT_ANCHOR = _load("format_anchor.txt")


def _opt(value):
    """None-ify parquet NaNs for optional string fields."""
    if value is None or (isinstance(value, float) and value != value):
        return None
    return value


def strip_html(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<[^>]*>", " ", text)
    text = text.replace("&nbsp;", " ")
    return re.sub(r"\s+", " ", text).strip()


def _options_block(options: list[str], sep: str) -> str:
    lines = ["Options:\n"]
    for i, opt in enumerate(options, 1):
        lines.append(f"  {i} {sep} {strip_html(opt)}\n")
    return "".join(lines)


def render_question_block(item) -> str:
    """One question in the authors' text layout, answer masked.

    `item` is a row from items.parquet (attribute access).
    """
    text = strip_html(item.question_text)
    options = json.loads(item.options_json) if _opt(item.options_json) else None

    if item.kind == "mc":
        block = "Question Type: Single Choice\n" + _options_block(options, "-") + "Answer: [Masked]\n"
    elif item.kind == "matrix":
        row_label = strip_html(_opt(item.sub_text) or "")
        block = (
            "Question Type: Matrix\n"
            + _options_block(options, "=")
            + f"1. {row_label}\n"
            + "Answer: [Masked]\n"
        )
    elif item.kind == "numeric":
        if item.qid.startswith("QID156") or item.qid.startswith("QID154"):
            statement = strip_html(_opt(item.sub_text) or "") or "[No Statement Needed]"
            block = f"Question Type: Slider\n1. {statement}\nAnswer: [Masked]\n"
        else:
            block = "Question Type: Text Entry\nAnswer: [Masked]\n"
    else:
        raise ValueError(f"unknown kind {item.kind}")

    return text + "\n" + block


def _format_instruction(item) -> str:
    if _opt(item.context_text):  # anchoring: choice + estimate in one call
        return FORMAT_ANCHOR
    if item.kind in ("mc", "matrix"):
        return FORMAT_CHOICE
    hint = ""
    if _opt(item.prompt_min) is not None and _opt(item.prompt_max) is not None:
        hint = f" The number must be between {int(item.prompt_min)} and {int(item.prompt_max)}."
    return FORMAT_NUMERIC.replace("{range_hint}", hint)


def render(persona: str, item) -> tuple[str, str]:
    """-> (system, user) message contents for one persona x item call."""
    parts = [HEADER, persona, SEPARATOR, INSTRUCTION]
    if _opt(item.context_text):
        ctx_options = json.loads(item.context_options_json)
        parts.append(
            strip_html(_opt(item.context_text))
            + "\nQuestion Type: Single Choice\n"
            + _options_block(ctx_options, "-")
            + "Answer: [Masked]\n\n"
        )
    parts.append(render_question_block(item))
    parts.append("\n" + _format_instruction(item))
    return SYSTEM, "".join(parts)
