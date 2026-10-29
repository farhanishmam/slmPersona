"""Team-standard prompt renderer (Jay's v6 baselines and vector steering).

`remove_answers` and `question_to_text` are VENDORED VERBATIM from Jay
Timbol's `notebooks/empty_text_production/empty-persona-baseline.ipynb`
(branch `main`), code cells 15 and 16. The Full-text notebook carries the same
cell unchanged. The other definitions below copy his cells 17, 30 and 41 line
for line, without the vLLM objects:

    SYSTEM_PROMPT        cell 17 (identical to prompts/system.txt)
    user_message()       the user turn of his build_prompt()
    max_tokens_for()     his sampling_params_for_question() budget per type
    request_id_for()     his request identity: sha256 of prompt + decoding

One request per scorable QUESTION (his request_order), not per column: an MC
reply is the option text, a matrix reply is one numbered line per row, a
multi-statement slider is one number per line. Replies in this format go to
his parser unchanged (src/score_v6.py, elicitation "v6_per_question").
tests/test_prompts_v6.py rebuilds all 129,654 of his Empty requests from this
file and requires every request_id to match his frozen registry.

SHA-256 of the vendored cells: 029c2f57d1464cd0619804b5cfbcd2dd97dafcf77a83979597107aee9398447a
"""

import hashlib
import json

SAMPLING_TEMPERATURE = 0.0
THINKING_ENABLED = False

SYSTEM_PROMPT = """
You are an AI assistant. Your task is to answer the 'New Survey Question' as if you are the person described in the 'Persona Profile' (which consists of their past survey responses).
Adhere to the persona by being consistent with their previous answers and stated characteristics.
Follow all instructions provided for the new question carefully regarding the format of your answer.
""".strip()


# ---------------------------------------------------------------------------
# BEGIN VENDORED CELLS 15-16 (unchanged)
# ---------------------------------------------------------------------------

def remove_answers(obj):
    if isinstance(obj, dict):
        return {
            key: remove_answers(value)
            for key, value in obj.items()
            if key != "Answers"
        }

    if isinstance(obj, list):
        return [
            remove_answers(item)
            for item in obj
        ]

    return obj


def question_to_text(
    question,
    context_text=""
):
    q = remove_answers(question)

    parts = []

    if context_text:
        parts.append(
            "Context:\n"
            f"{context_text}"
        )

    question_text = q.get("QuestionText")

    if question_text:
        parts.append(question_text)

    qtype = q.get("QuestionType")

    if qtype:
        parts.append(
            f"Question Type: {qtype}"
        )

    # ============================================================
    # MC
    # ============================================================
    if qtype == "MC":

        options = q.get("Options", [])
    
        if options:
            parts.append("\nOptions:")
    
            for i, option in enumerate(
                options,
                start=1
            ):
                parts.append(
                    f"{i}. {option}"
                )
    
        parts.append(
            "\nSelect exactly one response option."
        )
    
        parts.append(
            "Return only the exact text of the selected option."
        )
    
        parts.append(
            "Do not return the option number. "
            "Do not explain your answer."
        )

    # ============================================================
    # MATRIX
    # ============================================================
    elif qtype == "Matrix":

        rows = q.get("Rows", [])
        columns = q.get("Columns", [])
    
        if rows:
            parts.append("\nRows:")
    
            for i, row in enumerate(
                rows,
                start=1
            ):
                parts.append(
                    f"{i}. {row}"
                )
    
        if columns:
            parts.append(
                "\nAllowed Response Options:"
            )
    
            for i, column in enumerate(
                columns,
                start=1
            ):
                parts.append(
                    f"{i}. {column}"
                )
    
        n_rows = len(rows)
    
        parts.append(
            f"\nThere are {n_rows} rows above."
        )
    
        parts.append(
            f"Return exactly {n_rows} answers, "
            "one answer for each row."
        )
    
        parts.append(
            "Use this format:\n"
            "1. <response option for row 1>\n"
            "2. <response option for row 2>\n"
            "and continue in row order."
        )
    
        parts.append(
            "Each answer must exactly match one of the "
            "Allowed Response Options."
        )
    
        parts.append(
            "Do NOT list all of the response options. "
            "Do NOT explain your choices."
        )

    # ============================================================
    # TE
    # ============================================================
    elif qtype == "TE":

        settings = q.get("Settings", {})

        if settings.get("ContentType") == "ValidNumber":

            parts.append(
                "\nResponse format: Return exactly one numeric value."
            )

            parts.append(
                "Do not return a range, explanation, units, "
                "calculation, or multiple numbers."
            )

        else:
            parts.append(
                "\nProvide only your response to the text-entry field."
            )

    # ============================================================
    # SLIDER
    # ============================================================
    elif qtype == "Slider":

        statements = q.get("Statements", [])

        # Empty strings can represent one unnamed slider
        nonempty_statements = [
            x for x in statements
            if str(x).strip()
        ]

        n_sliders = max(
            1,
            len(statements)
        )

        if nonempty_statements:
            parts.append("\nItems:")

            for i, statement in enumerate(
                nonempty_statements,
                start=1
            ):
                parts.append(
                    f"{i}. {statement}"
                )

        range_info = q.get("Range", {})

        min_value = range_info.get("Min")
        max_value = range_info.get("Max")

        if (
            min_value is not None
            and max_value is not None
        ):
            parts.append(
                f"\nThe slider permits values from "
                f"{min_value} through {max_value}."
            )

        if n_sliders == 1:

            parts.append(
                "\nResponse format: Return exactly one numeric value."
            )

            parts.append(
                "Do not repeat the allowed range. "
                "Do not give an explanation, units, or multiple numbers."
            )

        else:

            parts.append(
                f"\nResponse format: Return exactly {n_sliders} "
                "numeric values, one per line, in the same order "
                "as the items above."
            )

            parts.append(
                "Each line must contain only the numeric response. "
                "Do not include explanations, ranges, labels, or units."
            )

    return "\n".join(parts)


# ---------------------------------------------------------------------------
# END VENDORED CELLS
# ---------------------------------------------------------------------------


def user_message(persona_text, question, context_text=""):
    """The user turn of Jay's build_prompt(). Empty persona = persona_text ""."""
    question_text = question_to_text(
        question,
        context_text=context_text
    )
    return (
        "Persona Profile:\n"
        f"{persona_text}\n\n"
        "New Survey Question:\n"
        f"{question_text}"
    )


def render(persona_text, question, context_text=""):
    """-> (system, user), the two messages of Jay's build_prompt()."""
    return SYSTEM_PROMPT, user_message(persona_text, question, context_text)


def max_tokens_for(question):
    """Jay's sampling_params_for_question() token budget."""
    qtype = question.get("QuestionType")

    if qtype == "TE":
        max_tokens = 16

    elif qtype == "MC":
        max_tokens = 64

    elif qtype == "Slider":

        n_sliders = max(
            1,
            len(question.get("Statements", []))
        )

        if n_sliders == 1:
            max_tokens = 16
        else:
            max_tokens = 128

    elif qtype == "Matrix":
        max_tokens = 256

    else:
        max_tokens = 128

    return max_tokens


def request_id_for(prompt, max_tokens):
    """Jay's request identity. `prompt` is the chat-templated prompt string."""
    payload = {
        "prompt": prompt,
        "temperature": SAMPLING_TEMPERATURE,
        "max_tokens": int(max_tokens),
        "enable_thinking": THINKING_ENABLED,
    }

    encoded = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def qwen3_chat_prompt(system, user):
    """Qwen3's chat template with enable_thinking=False (no tools), as a
    string. Used to check request ids without loading a tokenizer; the test
    confirms it against Jay's registry."""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
