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
        if not row_label:
            raise ValueError(f"Matrix item {getattr(item, 'item_id', '?')} has no row statement")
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


# ---------------------------------------------------------------------------
# Rich self-report grounding (Park et al. 2024, arXiv:2411.10109)
#
# Three prompt families: expert reflection over the person's self-report data,
# per-question expert routing, and the grounded chain-of-thought prediction.
# The templates in prompts/grounding/ follow the paper's wording, with
# "interview"/"interview transcript" replaced by "survey responses" because
# Twin-2K-500 has no interviews — logged as a deviation in every report.
# ---------------------------------------------------------------------------

from src.conditions import EXPERT_LABELS  # noqa: E402

_G = PROMPTS / "grounding"


def _loadg(name: str) -> str:
    return (_G / name).read_text()


REFLECT_SYSTEM = _loadg("reflect_system.txt").strip()
REFLECT_HEADER = _loadg("reflect_header.txt")
REFLECT_SEPARATOR = _loadg("reflect_separator.txt")
ROUTE_SYSTEM = _loadg("route_system.txt").strip()
ROUTE = _loadg("route.txt")
PREDICT_SYSTEM = _loadg("predict_system.txt").strip()
REFLECTIONS_HEADER = _loadg("reflections_header.txt")
PREDICT_CATEGORICAL = _loadg("predict_categorical.txt")
PREDICT_NUMERIC = _loadg("predict_numeric.txt")
PREDICT_ANCHOR = _loadg("predict_anchor.txt")

EMPTY_PERSONA_SYSTEM = (
    "You are an AI assistant taking a survey. Answer the survey question below.\n"
    "Follow all instructions provided for the question carefully regarding the format "
    "of your answer."
)


def _range_hint(item) -> str:
    if _opt(item.prompt_min) is not None and _opt(item.prompt_max) is not None:
        return f" The number must be between {int(item.prompt_min)} and {int(item.prompt_max)}."
    return ""


def question_payload(item) -> str:
    """The question as the model sees it: anchoring context block (if any),
    then the masked target question. Shared by every condition."""
    parts = []
    if _opt(item.context_text):
        ctx_options = json.loads(item.context_options_json)
        parts.append(
            strip_html(_opt(item.context_text))
            + "\nQuestion Type: Single Choice\n"
            + _options_block(ctx_options, "-")
            + "Answer: [Masked]\n\n"
        )
    parts.append(render_question_block(item))
    return "".join(parts)


def render_reflect(persona: str, expert: str) -> tuple[str, str]:
    """-> (system, user) for one expert's reflections over one person's data.

    The persona comes first so all four experts share a token prefix; only the
    instruction after the separator differs."""
    if expert not in EXPERT_LABELS:
        raise KeyError(f"unknown expert {expert!r}")
    instruction = _loadg(f"reflect_{expert}.txt")
    return REFLECT_SYSTEM, REFLECT_HEADER + persona + REFLECT_SEPARATOR + instruction


def render_route(item) -> tuple[str, str]:
    """-> (system, user) for classifying which expert best answers this item.

    Depends only on the question, never on the person, so this is 122 calls
    for the whole study rather than 122 per persona."""
    return ROUTE_SYSTEM, ROUTE.replace("{question}", question_payload(item))


def render_predict(persona: str | None, item, reflections: str | None, expert: str | None,
                   cot: bool) -> tuple[str, str]:
    """-> (system, user) for a grounded prediction.

    `reflections` is the routed expert's notes (None to omit the block, which
    is the `_noreflect` ablation). `cot=False` keeps the grounding context but
    falls back to the direct answer contract (the `_nocot` ablation)."""
    parts = []
    if persona is not None:
        parts.append(REFLECT_HEADER + persona)
    if reflections:
        label = EXPERT_LABELS[expert]
        parts.append(REFLECTIONS_HEADER.replace("{expert_label}", label) + reflections.strip() + "\n")

    if not cot:
        # ablation: same context, Toubia's minimal answer contract
        parts.append(SEPARATOR + INSTRUCTION)
        parts.append(question_payload(item))
        parts.append("\n" + _format_instruction(item))
        return PREDICT_SYSTEM, "".join(parts)

    if _opt(item.context_text):
        template = PREDICT_ANCHOR
    elif item.kind in ("mc", "matrix"):
        template = PREDICT_CATEGORICAL
    else:
        template = PREDICT_NUMERIC
    task = template.replace("{range_hint}", _range_hint(item)).replace(
        "{question}", question_payload(item)
    )
    parts.append(task)
    return PREDICT_SYSTEM, "".join(parts)


PROFILE_SYSTEM = (
    "You are an AI assistant. Your task is to answer the 'New Survey Question' as if you are "
    "the person described in the 'Respondent Profile'.\n"
    "Adhere to the profile by answering the way such a person plausibly would.\n"
    "Follow all instructions provided for the new question carefully regarding the format of your answer."
)

PROFILE_HEADER = "## Respondent Profile:\n"


def render_profile_prompt(profile: str, item) -> tuple[str, str]:
    """PSII-style prompt: short demographic profile + the Toubia question block
    and minimal answer contract (identical elicitation to the zero-shot runs)."""
    user = (PROFILE_HEADER + profile + SEPARATOR + INSTRUCTION
            + question_payload(item) + "\n" + _format_instruction(item))
    return PROFILE_SYSTEM, user


def render_for_condition(cond, persona: str | None, item, reflections: str | None = None,
                         expert: str | None = None, profile: str | None = None) -> tuple[str, str]:
    """Dispatch on a Condition from src.conditions."""
    if getattr(cond, "profile", False):
        if profile is None:
            raise ValueError(f"condition {cond.name} needs a demographic profile")
        return render_profile_prompt(profile, item)
    if not cond.reflections and not cond.cot:
        if persona is None:  # empty-persona floor baseline
            user = INSTRUCTION + question_payload(item) + "\n" + _format_instruction(item)
            return EMPTY_PERSONA_SYSTEM, user
        return render(persona, item)  # unchanged Toubia zero-shot path
    return render_predict(persona, item, reflections if cond.reflections else None, expert, cond.cot)
