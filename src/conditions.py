"""Condition registry — one row of the results table per condition.

A condition is a complete prompt-level recipe: which self-report data goes in
the context, whether expert reflections are generated and routed in, and how
the answer is elicited. `condition` is the string recorded in the results
table, so it must stay stable once a run has been published.

    empty_persona_zero_shot             no persona at all (Jay's "Empty")
    full_text_persona                   wave1_3_persona_text, direct answer (Jay's "Full")
    persona_summary_zero_shot           Toubia summary persona, direct answer
    persona_text_zero_shot              BLOCKED: full_persona text leaks Wave-4 answers
    rich_self_report_grounding_summary  Park et al. architecture on the summary
    rich_self_report_grounding_text     Park et al. architecture on wave1_3_persona_text
    psii_demographic                    PSII: own profile + own identity vectors
    psii_demographic_shuffled           own profile + a deranged donor's vectors (Jay's "Shuffled")
    demographic_zero_shot               own profile, no injection (Jay's "Zero")

Persona sources are personas.parquet columns. `persona_text` comes from the
dataset's full_persona field, which (dataset README, checked on all 2,058
people) uses the WAVE-4 answer for every repeated question, i.e. it shows the
model the participant's retest answer to the very question being scored.
Jay's pipeline forbids that field; `wave1_3_persona_text` is the clean
transcript. `persona_summary` holds only waves 1-3 trait scores and quotes no
evaluated question, so it stays allowed.

"Rich self-report grounding" is the architecture from Park et al. 2024
(arXiv:2411.10109, "LLM Agents Grounded in Self-Reports"): expert reflections
over the person's self-report data, routed per question, then a chain-of-thought
prediction. The two ablations isolate its halves.
"""

from __future__ import annotations

from dataclasses import dataclass

EXPERTS = ("psychologist", "behavioral_economist", "political_scientist", "demographer")

EXPERT_LABELS = {
    "psychologist": "psychologist",
    "behavioral_economist": "behavioral economist",
    "political_scientist": "political scientist",
    "demographer": "demographer",
}


@dataclass(frozen=True)
class Condition:
    name: str
    persona_source: str | None  # personas.parquet column, or None for empty persona
    reflections: bool  # generate + inject routed expert notes
    cot: bool  # Park et al. step-by-step elicitation instead of a bare answer
    max_new_tokens: int
    psii: bool = False  # hidden-state identity injection (needs transformers backend)
    profile: bool = False  # short demographic profile instead of a persona dump
    shuffled: bool = False  # PSII control: inject a deranged donor's vectors

    @property
    def needs_persona(self) -> bool:
        return self.persona_source is not None


def _c(name, source, reflections, cot, max_new_tokens, **kw):
    return Condition(name, source, reflections, cot, max_new_tokens, **kw)


CONDITIONS: dict[str, Condition] = {
    # --- baselines -------------------------------------------------------
    # NOTE: empty_persona_zero_shot is implemented here so the whole ladder can
    # run in one harness, but its wording has NOT been reconciled with the
    # teammate's independent implementation. Reproduce her numbers before
    # treating a row from this harness as comparable to hers.
    "empty_persona_zero_shot": _c("empty_persona_zero_shot", None, False, False, 64),
    "full_text_persona": _c("full_text_persona", "wave1_3_persona_text", False, False, 64),
    "persona_summary_zero_shot": _c("persona_summary_zero_shot", "persona_summary", False, False, 64),
    "persona_text_zero_shot": _c("persona_text_zero_shot", "persona_text", False, False, 64),
    # --- the method ------------------------------------------------------
    "rich_self_report_grounding_summary": _c(
        "rich_self_report_grounding_summary", "persona_summary", True, True, 512
    ),
    "rich_self_report_grounding_text": _c(
        "rich_self_report_grounding_text", "wave1_3_persona_text", True, True, 512
    ),
    # --- PSII (Wang et al., arXiv:2603.16142): demographic profile prompt +
    #     hidden-state identity-vector injection. demographic_zero_shot is the
    #     SAME prompt with no injection — the pair isolates the injection.
    #     psii_demographic requires --backend transformers (forward hooks).
    "psii_demographic": _c("psii_demographic", None, False, False, 64,
                           psii=True, profile=True),
    "psii_demographic_shuffled": _c("psii_demographic_shuffled", None, False, False, 64,
                                    psii=True, profile=True, shuffled=True),
    "demographic_zero_shot": _c("demographic_zero_shot", None, False, False, 64,
                                profile=True),
    # --- ablations: each half of the method on its own --------------------
    "rich_self_report_grounding_summary_nocot": _c(
        "rich_self_report_grounding_summary_nocot", "persona_summary", True, False, 64
    ),
    "rich_self_report_grounding_summary_noreflect": _c(
        "rich_self_report_grounding_summary_noreflect", "persona_summary", False, True, 512
    ),
    "rich_self_report_grounding_text_nocot": _c(
        "rich_self_report_grounding_text_nocot", "wave1_3_persona_text", True, False, 64
    ),
    "rich_self_report_grounding_text_noreflect": _c(
        "rich_self_report_grounding_text_noreflect", "wave1_3_persona_text", False, True, 512
    ),
}

# The pilot's original --variant values, kept working.
ALIASES = {"persona_text": "persona_text_zero_shot", "persona_summary": "persona_summary_zero_shot"}

# personas.parquet columns that contain Wave-4 answers to evaluated questions.
LEAKY_PERSONA_SOURCES = {"persona_text"}


def check_persona_source(cond: Condition, allow_leak: bool = False) -> None:
    """Refuse a condition that would show the model Wave-4 answers."""
    if cond.persona_source in LEAKY_PERSONA_SOURCES and not allow_leak:
        raise SystemExit(
            f"condition {cond.name} reads `{cond.persona_source}` (dataset full_persona), which "
            "contains each participant's Wave-4 answers to the evaluated questions. Use "
            "full_text_persona (wave1_3_persona_text), as the team baselines do. "
            "--allow-wave4-leak exists only to reproduce the 2026-08 pilot."
        )


def default_elicitation(cond: Condition) -> str:
    """v6_per_question (Jay's renderer, one call per question) wherever the
    condition elicits a direct answer; the Park et al. CoT and reflection
    prompts are the grounded method itself, so those keep per-column calls."""
    return "per_column" if (cond.cot or cond.reflections) else "v6_per_question"


def get(name: str) -> Condition:
    name = ALIASES.get(name, name)
    if name not in CONDITIONS:
        raise KeyError(f"unknown condition {name!r}; known: {sorted(CONDITIONS)}")
    return CONDITIONS[name]
