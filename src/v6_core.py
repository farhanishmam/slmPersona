"""Frozen v6 scorer core — `corrected_official_anchor_pooling_parser_v6`.

VENDORED VERBATIM from Jay Timbol's notebook
`notebooks/qwen3_8b_alpha1/twin2k_qwen3_8b_block17_condition_aware_rescorer_v6.ipynb`
(branch `vector-steering` of farhanishmam/slmPersona, commit 30c3198), code cells
[8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]. The same cells appear, whitespace aside, in every v6 notebook on
`main` (baselines). Do not edit the functions below: any change makes our
numbers stop matching the team's. `tests/test_score_v6.py` replays Jay's
embedded Qwen3-8B Empty regression fixture through this file and requires all
2,058 participant summaries to match his to 1e-12.

The notebook reads two globals that this module sets through `configure()`:

    mapping_by_qid       QuestionID -> list of wave4 mapping entries
    GLOBAL_ANCHOR_CUTS   canonical anchor column -> pooled decile thresholds

SHA-256 of the vendored cell text: ba3e2dd703b16754226ca736516b2db1a19e69f2369f4f87b7c3be3cf3cc4e03
"""

import json
import re
from collections import defaultdict

import numpy as np
import pandas as pd

mapping_by_qid = defaultdict(list)
GLOBAL_ANCHOR_CUTS = {}


def configure(wave4_mapping, anchor_cuts=None):
    """Install the module globals that the vendored functions read."""
    global mapping_by_qid, GLOBAL_ANCHOR_CUTS
    mapping_by_qid = defaultdict(list)
    for entry in wave4_mapping:
        mapping_by_qid[entry["QuestionID"]].append(entry)
    if anchor_cuts is not None:
        GLOBAL_ANCHOR_CUTS = dict(anchor_cuts)


# ---------------------------------------------------------------------------
# BEGIN VENDORED CELLS (unchanged)
# ---------------------------------------------------------------------------

def flatten_scorable_questions(blocks):
    """
    DB/descriptive items are not scored.

    If a descriptive item occurs before a real question in the
    same block, preserve its text as context for subsequent questions.
    """
    items = []

    for block_index, block in enumerate(blocks):

        descriptive_context = []

        for question_index, question in enumerate(
            block.get("Questions", [])
        ):

            qtype = question.get("QuestionType")
            is_descriptive = question.get("is_descriptive", False)

            # Descriptive/instruction text
            if qtype == "DB" or is_descriptive:
                text = question.get("QuestionText")

                if text:
                    descriptive_context.append(text)

                continue

            items.append({
                "block_index": block_index,
                "question_index": question_index,
                "block_name": block.get("BlockName"),

                "context_text": "\n\n".join(
                    descriptive_context
                ),

                "question": question
            })

    return items


def question_truth_to_columns(question):
    """
    Convert one question's stored human Answers into
    {catalog_csv_column: value} using the official mapping.
    """

    qid = question.get("QuestionID")
    qtype = question.get("QuestionType")
    answers = question.get("Answers")

    mapped = mapping_by_qid.get(qid, [])

    result = {}

    if not mapped or answers is None:
        return result

    # -------------------------
    # MC
    # -------------------------
    if qtype == "MC":
        if len(mapped) != 1:
            raise ValueError(
                f"{qid}: expected 1 mapped MC column, got {len(mapped)}"
            )

        result[
            mapped[0]["catalog_csv_column"]
        ] = answers.get("SelectedByPosition")

    # -------------------------
    # MATRIX
    # -------------------------
    elif qtype == "Matrix":

        positions = answers.get(
            "SelectedByPosition",
            []
        )

        if len(mapped) != len(positions):
            raise ValueError(
                f"{qid}: mapping has {len(mapped)} columns "
                f"but Answers has {len(positions)} values"
            )

        for entry, value in zip(
            mapped,
            positions
        ):
            result[
                entry["catalog_csv_column"]
            ] = value

    # -------------------------
    # SLIDER
    # -------------------------
    elif qtype == "Slider":

        values = answers.get(
            "Values",
            []
        )

        if not isinstance(values, list):
            values = [values]

        if len(mapped) != len(values):
            raise ValueError(
                f"{qid}: mapping has {len(mapped)} columns "
                f"but Answers has {len(values)} values"
            )

        for entry, value in zip(
            mapped,
            values
        ):
            result[
                entry["catalog_csv_column"]
            ] = float(value)

    # -------------------------
    # TEXT ENTRY
    # -------------------------
    elif qtype == "TE":

        if len(mapped) != 1:
            raise ValueError(
                f"{qid}: expected 1 mapped TE column, got {len(mapped)}"
            )

        value = answers.get("Text")

        try:
            value = float(value)
        except (TypeError, ValueError):
            pass

        result[
            mapped[0]["catalog_csv_column"]
        ] = value

    return result


def normalize_text(text):
    return re.sub(
        r"\s+",
        " ",
        str(text).strip().lower()
    )


def strip_list_prefix(line):
    """
    Removes prefixes such as:
      1.
      1)
      1:
      -
    """
    return re.sub(
        r"^\s*(?:[-*]\s*|\d+\s*[\.\):\-]\s*)",
        "",
        line
    ).strip()


def normalize_numeric_option(text):
    """
    Convert a response to a number only if the entire string is
    a plain numeric/currency value.

    Examples:
        '$500,000' -> 500000.0
        '500,000'  -> 500000.0

    But:
        '$5,000,000 or more' -> None
    """
    text = str(text).strip()

    match = re.fullmatch(
        r"\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
        text
    )

    if not match:
        return None

    try:
        return float(
            match.group(1).replace(",", "")
        )
    except ValueError:
        return None


def normalize_mc_label(text):
    """
    Conservative normalization for MC response labels.

    Handles harmless formatting plus known spelling errors
    in benchmark response-option text.

    Does NOT use fuzzy or semantic matching.
    """

    s = normalize_text(text)

    # Known typos in Twin2K response-option text
    typo_fixes = {
        "probablity": "probability",
        "miillion": "million",
    }

    for wrong, correct in typo_fixes.items():
        s = re.sub(
            rf"\b{re.escape(wrong)}\b",
            correct,
            s
        )

    # Ignore harmless punctuation differences
    s = re.sub(
        r"[,.;:]",
        " ",
        s
    )

    # Collapse whitespace again
    s = re.sub(
        r"\s+",
        " ",
        s
    ).strip()

    return s


def parse_mc(raw_output, question):

    options = question.get("Options", [])

    if not options:
        return {
            "valid": False,
            "reason": "no_options"
        }

    raw = raw_output.strip()

    # Clean harmless escaped punctuation
    raw = raw.replace("\\.", ".")

    normalized = normalize_text(raw)

    # ============================================================
    # 1. Exact option text
    # ============================================================

    for position, option in enumerate(
        options,
        start=1
    ):

        if normalized == normalize_text(option):

            return {
                "valid": True,
                "position": position,
                "label": option,
                "method": "exact_label"
            }

    # ============================================================
    # 1b. Exact option text after conservative normalization
    #
    # Example:
    #
    # Survey:
    #   "10% probablity of five miillion dollars"
    #
    # Model:
    #   "10% probability of five million dollars"
    #
    # Still requires the ENTIRE response to match exactly one
    # listed option after normalization.
    # ============================================================

    normalized_mc = normalize_mc_label(raw)

    normalized_matches = []

    for position, option in enumerate(
        options,
        start=1
    ):

        if (
            normalized_mc
            == normalize_mc_label(option)
        ):

            normalized_matches.append(
                (position, option)
            )

    if len(normalized_matches) == 1:

        position, option = normalized_matches[0]

        return {
            "valid": True,
            "position": position,
            "label": option,
            "method": "normalized_exact_label"
        }

    # ============================================================
    # 2. Pure numeric / currency answer
    #
    # Example:
    # Model: 500,000
    # Option: $500,000
    #
    # Only accept if exactly ONE option is itself a pure
    # numeric/currency value with the same numeric value.
    # ============================================================

    raw_numeric = normalize_numeric_option(raw)

    if raw_numeric is not None:

        numeric_matches = []

        for position, option in enumerate(
            options,
            start=1
        ):

            option_numeric = normalize_numeric_option(
                option
            )

            if (
                option_numeric is not None
                and option_numeric == raw_numeric
            ):
                numeric_matches.append(
                    (position, option)
                )

        if len(numeric_matches) == 1:

            position, option = numeric_matches[0]

            return {
                "valid": True,
                "position": position,
                "label": option,
                "method": "numeric_currency_match"
            }

    # ============================================================
    # 2b. Repeated choice-number formatting artifact
    #
    # Accept only "n - n" when both integers are identical and n
    # is a valid option position. This is a formatting recovery,
    # not a semantic guess.
    # ============================================================

    repeated_number = re.fullmatch(
        r"\s*(?:(?:option|choice|answer)\s*)?(\d+)\s*-\s*(\d+)\s*",
        normalized
    )

    if repeated_number:
        left = int(repeated_number.group(1))
        right = int(repeated_number.group(2))

        if left == right and 1 <= left <= len(options):
            return {
                "valid": True,
                "position": left,
                "label": options[left - 1],
                "method": "repeated_choice_number"
            }

    # ============================================================
    # 3. Choice number + optional matching label
    #
    # Accept:
    #   "2"
    #   "Option 2"
    #   "2 - exact option label"
    #
    # If text follows the number, it must agree with the
    # corresponding option.
    # ============================================================

    match = re.fullmatch(
        r"\s*(?:(?:option|choice|answer)\s*)?"
        r"(\d+)"
        r"\s*(?:[-:\.)]\s*(.*))?\s*",
        normalized
    )

    if match:

        position = int(
            match.group(1)
        )

        suffix = match.group(2)

        if 1 <= position <= len(options):

            expected_label = options[
                position - 1
            ]

            # Just "2", "Option 2", etc.
            if (
                suffix is None
                or not suffix.strip()
            ):

                return {
                    "valid": True,
                    "position": position,
                    "label": expected_label,
                    "method": "choice_number"
                }

            # Number plus matching option label
            if (
                normalize_text(suffix)
                == normalize_text(
                    expected_label
                )
            ):

                return {
                    "valid": True,
                    "position": position,
                    "label": expected_label,
                    "method":
                        "number_plus_matching_label"
                }

    # ============================================================
    # 4. Exactly one option label appears in prose
    # ============================================================

    matches = []

    for position, option in enumerate(
        options,
        start=1
    ):

        if (
            normalize_text(option)
            in normalized
        ):

            matches.append(
                (position, option)
            )

    if len(matches) == 1:

        return {
            "valid": True,
            "position": matches[0][0],
            "label": matches[0][1],
            "method": "unique_label_in_text"
        }

    # ============================================================
    # Unparseable MC response
    #
    # Do not infer an option semantically. Preserve field coverage
    # with impossible option position 0. The field scorer assigns
    # out-of-range ordinal predictions zero credit.
    # ============================================================

    return {
        "valid": True,
        "position": 0,
        "label": None,
        "method": "unparseable_mc_zero_credit",
        "invalid_response": True,
        "reason": "could_not_identify_unique_option"
    }


def parse_matrix(raw_output, question):
    rows = question.get("Rows", [])
    columns = question.get("Columns", [])

    expected = len(rows)

    if expected == 0 or not columns:
        return {
            "valid": False,
            "reason": "missing_rows_or_columns"
        }

    # ------------------------------------------------
    # 1. JSON list
    # Preserve structurally parseable numeric responses even when
    # an option index is outside the legal column range. Those
    # out-of-range responses are explicitly scored as zero later.
    # ------------------------------------------------
    try:
        value = json.loads(raw_output.strip())

        if isinstance(value, list) and len(value) == expected:
            positions = []
            labels = []
            invalid_option_rows = []

            for row_i, answer in enumerate(value, start=1):
                if isinstance(answer, int):
                    positions.append(answer)
                    if 1 <= answer <= len(columns):
                        labels.append(columns[answer - 1])
                    else:
                        labels.append(None)
                        invalid_option_rows.append(row_i)

                elif isinstance(answer, str):
                    normalized_answer = normalize_text(answer)
                    found = None

                    for position, column in enumerate(columns, start=1):
                        if normalized_answer == normalize_text(column):
                            found = (position, column)
                            break

                    if found is None:
                        raise ValueError

                    positions.append(found[0])
                    labels.append(found[1])

                else:
                    raise ValueError

            return {
                "valid": True,
                "positions": positions,
                "labels": labels,
                "invalid_option_rows": invalid_option_rows,
                "method": (
                    "json_with_out_of_range_indices"
                    if invalid_option_rows else "json"
                )
            }

    except Exception:
        pass

    # ------------------------------------------------
    # 2. One answer per non-empty line.
    # Keep row alignment. A pure integer outside 1..len(columns)
    # is retained as an invalid option index so that its field can
    # receive zero credit without discarding the other valid rows.
    # ------------------------------------------------
    cleaned_lines = []

    for line in raw_output.splitlines():
        cleaned = strip_list_prefix(line)
        if cleaned:
            cleaned_lines.append(cleaned)

    if len(cleaned_lines) != expected:
        return {
            "valid": False,
            "reason": "wrong_number_of_matrix_answers",
            "expected": expected,
            "found": len(cleaned_lines),
            "positions": None,
            "labels": None
        }

    positions = []
    labels = []
    invalid_option_rows = []

    for row_i, cleaned in enumerate(cleaned_lines, start=1):
        numeric_match = re.fullmatch(r"\s*(\d+)\s*", cleaned)

        if numeric_match:
            position = int(numeric_match.group(1))
            positions.append(position)

            if 1 <= position <= len(columns):
                labels.append(columns[position - 1])
            else:
                labels.append(None)
                invalid_option_rows.append(row_i)

            continue

        normalized_line = normalize_text(cleaned)
        possible = []

        for position, column in enumerate(columns, start=1):
            normalized_column = normalize_text(column)

            if (
                normalized_line == normalized_column
                or normalized_column in normalized_line
            ):
                possible.append((position, column))

        if len(possible) != 1:
            # Preserve matrix row alignment without guessing.
            # An unrecognized row receives an impossible option
            # position so that this field scores zero while other
            # recognizable rows remain scorable.
            positions.append(0)
            labels.append(None)
            invalid_option_rows.append(row_i)
            continue

        positions.append(possible[0][0])
        labels.append(possible[0][1])

    return {
        "valid": True,
        "positions": positions,
        "labels": labels,
        "invalid_option_rows": invalid_option_rows,
        "method": (
            "lines_with_out_of_range_indices"
            if invalid_option_rows else "lines"
        )
    }


def parse_single_number(raw_output):
    text = raw_output.strip()

    # Exact numeric answer
    match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*%?\s*",
        text
    )

    if match:
        return float(match.group(1))

    # Numbered-list wrapper around exactly one numeric answer.
    #
    # Examples:
    #   1. 10
    #   10. 10
    #
    # Require whitespace after the list-marker period so that
    # a decimal such as 10.10 cannot be mistaken for a prefix.
    match = re.fullmatch(
        r"\s*\d+\.\s+"
        r"(-?\d+(?:\.\d+)?)\s*%?\s*",
        text
    )

    if match:
        return float(match.group(1))

    # One-item numbered-list wrapper using a hyphen.
    #
    # Examples:
    #   1 - 1
    #   1 - 100
    #
    # Restrict the list index to exactly 1 because this parser
    # expects exactly one scalar response. This avoids treating
    # arbitrary numeric ranges such as "20 - 100" as answers.
    match = re.fullmatch(
        r"\s*1\s*-\s*"
        r"(-?\d+(?:\.\d+)?)\s*%?\s*",
        text
    )

    if match:
        return float(match.group(1))

    # "Answer: 50"
    match = re.search(
        r"(?:answer|response)\s*[:=]\s*"
        r"(-?\d+(?:\.\d+)?)",
        text,
        flags=re.IGNORECASE
    )

    if match:
        return float(match.group(1))

    # Conservative fallback:
    # accept only if exactly one number exists
    numbers = re.findall(
        r"-?\d+(?:\.\d+)?",
        text
    )

    if len(numbers) == 1:
        return float(numbers[0])

    return None


def parse_number_list(raw_output, expected_count):
    text = raw_output.strip()

    # ------------------------------------------------
    # 1. Try JSON list
    # Example:
    # [30, 45, 60, ...]
    # ------------------------------------------------
    try:
        value = json.loads(text)

        if (
            isinstance(value, list)
            and len(value) == expected_count
        ):
            return [
                float(x)
                for x in value
            ]

    except Exception:
        pass

    # ------------------------------------------------
    # 2. Try one number per line
    # Example:
    # 30
    # 45
    # 60
    #
    # or:
    # 1. 30
    # 2. 45
    # ------------------------------------------------
    values = []

    for line in text.splitlines():

        line = line.strip()

        if not line:
            continue

        match = re.fullmatch(
            r"\s*(?:\d+\s*[\.\):\-]\s*)?"
            r"(-?\d+(?:\.\d+)?)\s*%?\s*",
            line
        )

        if match:
            values.append(
                float(match.group(1))
            )

    if len(values) == expected_count:
        return values

    # ------------------------------------------------
    # 3. Accept a bare numeric sequence separated
    # by spaces, commas, semicolons, etc.
    #
    # Examples:
    # 30 45 60 50
    # 30, 45, 60, 50
    #
    # IMPORTANT:
    # only accept if the ENTIRE output consists
    # of numbers + separators.
    # ------------------------------------------------
    bare_sequence = re.fullmatch(
        r"\s*"
        r"-?\d+(?:\.\d+)?%?"
        r"(?:\s*[,;|\s]\s*-?\d+(?:\.\d+)?%?)*"
        r"\s*",
        text
    )

    if bare_sequence:

        numbers = re.findall(
            r"-?\d+(?:\.\d+)?",
            text
        )

        if len(numbers) == expected_count:
            return [
                float(x)
                for x in numbers
            ]

    return None


def parse_te(raw_output, question):

    value = parse_single_number(
        raw_output
    )

    return {
        "valid": value is not None,
        "value": value
    }


def parse_slider(raw_output, question):

    statements = question.get(
        "Statements",
        []
    )

    expected = max(
        1,
        len(statements)
    )

    range_info = question.get(
        "Range",
        {}
    )

    min_value = range_info.get("Min")
    max_value = range_info.get("Max")

    missing_slider_items = []

    if expected == 1:

        value = parse_single_number(
            raw_output
        )

        if value is None:
            return {
                "valid": False,
                "reason": "could_not_parse_slider"
            }

        values = [value]

    else:

        # Preferred path: complete ordered response.
        values = parse_number_list(
            raw_output,
            expected
        )

        # Conservative partial-response rule:
        # if exactly one numeric value was supplied for a
        # multi-slider question, it corresponds to item 1.
        # Remaining omitted items are represented by an
        # out-of-range sentinel so they receive zero credit.
        if values is None:

            single_value = parse_single_number(
                raw_output
            )

            if single_value is None:
                return {
                    "valid": False,
                    "reason": "could_not_parse_slider"
                }

            if max_value is not None:
                invalid_fill = float(max_value) + 1.0
            elif min_value is not None:
                invalid_fill = float(min_value) - 1.0
            else:
                return {
                    "valid": False,
                    "reason": "cannot_create_invalid_slider_sentinel"
                }

            values = (
                [single_value]
                + [invalid_fill] * (expected - 1)
            )

            missing_slider_items = list(
                range(2, expected + 1)
            )

    # Preserve structurally numeric responses even if they
    # are outside the legal slider range. The field scorer
    # assigns zero credit to out-of-range values.
    invalid_range_items = []

    for i, value in enumerate(values, start=1):

        if (
            min_value is not None
            and value < min_value
        ):
            invalid_range_items.append(i)

        elif (
            max_value is not None
            and value > max_value
        ):
            invalid_range_items.append(i)

    return {
        "valid": True,
        "values": values,
        "missing_slider_items": missing_slider_items,
        "invalid_range_items": invalid_range_items,
        "method": (
            "partial_single_padded_invalid"
            if missing_slider_items
            else "complete_numeric_slider"
        )
    }


def parse_prediction(
    raw_output,
    question
):

    qtype = question.get(
        "QuestionType"
    )

    if qtype == "MC":
        return parse_mc(
            raw_output,
            question
        )

    if qtype == "Matrix":
        return parse_matrix(
            raw_output,
            question
        )

    if qtype == "Slider":
        return parse_slider(
            raw_output,
            question
        )

    if qtype == "TE":
        return parse_te(
            raw_output,
            question
        )

    return {
        "valid": False,
        "reason":
            f"unsupported_type_{qtype}"
    }


def prediction_to_columns(
    raw_output,
    question
):

    qid = question.get(
        "QuestionID"
    )

    qtype = question.get(
        "QuestionType"
    )

    mapped = mapping_by_qid.get(
        qid,
        []
    )

    parsed = parse_prediction(
        raw_output,
        question
    )

    if not parsed.get("valid"):
        return {
            "valid": False,
            "qid": qid,
            "question_type": qtype,
            "parsed": parsed,
            "columns": {}
        }

    output = {}

    # ------------------------
    # MC
    # ------------------------
    if qtype == "MC":

        if len(mapped) != 1:
            return {
                "valid": False,
                "qid": qid,
                "question_type": qtype,
                "reason":
                    "mapping_count_mismatch",
                "columns": {}
            }

        output[
            mapped[0]["catalog_csv_column"]
        ] = parsed["position"]

    # ------------------------
    # MATRIX
    # ------------------------
    elif qtype == "Matrix":

        positions = parsed[
            "positions"
        ]

        if len(mapped) != len(positions):
            return {
                "valid": False,
                "qid": qid,
                "question_type": qtype,
                "reason":
                    "mapping_count_mismatch",
                "columns": {}
            }

        for entry, value in zip(
            mapped,
            positions
        ):
            output[
                entry["catalog_csv_column"]
            ] = value

    # ------------------------
    # SLIDER
    # ------------------------
    elif qtype == "Slider":

        values = parsed[
            "values"
        ]

        if len(mapped) != len(values):
            return {
                "valid": False,
                "qid": qid,
                "question_type": qtype,
                "reason":
                    "mapping_count_mismatch",
                "columns": {}
            }

        for entry, value in zip(
            mapped,
            values
        ):
            output[
                entry["catalog_csv_column"]
            ] = value

    # ------------------------
    # TE
    # ------------------------
    elif qtype == "TE":

        if len(mapped) != 1:
            return {
                "valid": False,
                "qid": qid,
                "question_type": qtype,
                "reason":
                    "mapping_count_mismatch",
                "columns": {}
            }

        output[
            mapped[0]["catalog_csv_column"]
        ] = parsed["value"]

    return {
        "valid": True,
        "qid": qid,
        "question_type": qtype,
        "parsed": parsed,
        "columns": output
    }


# ============================================================
# BUILD CANONICAL HUMAN RESPONSE DICTIONARY
# ============================================================

def blocks_to_truth(blocks):

    questions = flatten_scorable_questions(
        blocks
    )

    truth = {}

    for item in questions:

        truth.update(
            question_truth_to_columns(
                item["question"]
            )
        )

    return truth


# ============================================================
# TWIN2K TASK MAPPING
# ============================================================

WITHIN_TASK_BY_QID = {

    # False consensus
    "QID287": "False consensus",
    "QID290": "False consensus",

    # Risk / benefit nonseparability
    "QID288": "Risk-benefit nonseparability",
    "QID289": "Risk-benefit nonseparability",

    # Omission bias
    "QID291": "Omission bias",

    # Probability matching
    # Problem 1
    "QID198": "Probability matching",

    # Problem 2
    "QID203": "Probability matching",

    # Dominator neglect
    "QID196": "Dominator neglect",
}

def twin2k_task_for_item(item):

    q = item["question"]

    qid = q.get("QuestionID", "")

    block = str(
        item.get("block_name", "")
    ).lower()

    text = str(
        q.get("QuestionText", "")
    ).lower()

    blob = block + " " + text

    # Probability matching — handles both randomized variants
    if (
        "probability matching" in block
        or "probability matching" in text
    ):
        return "Probability matching"

    # ------------------------------------------------
    # Within-subject tasks
    # ------------------------------------------------
    if qid in WITHIN_TASK_BY_QID:
        return WITHIN_TASK_BY_QID[qid]

    # ------------------------------------------------
    # Pricing
    # ------------------------------------------------
    if (
        "product preferences" in block
        or "pricing" in block
        or "would you or would you not purchase" in text
    ):
        return "Pricing"

    # ------------------------------------------------
    # Between-subject tasks
    # ------------------------------------------------

    if (
        "base rate" in blob
        or (
            "engineer" in text
            and "lawyer" in text
        )
    ):
        return "Base rate"

    if (
        "outcome bias" in blob
        or (
            "physician" in text
            and "operation" in text
        )
    ):
        return "Outcome bias"

    if (
        "sunk cost" in blob
        or "coffee connection" in text
        or "java coffee" in text
    ):
        return "Sunk cost"

    if (
        "allais" in blob
        or "one million dollars for sure" in text
    ):
        return "Allais"

    if (
        "framing" in blob
        or (
            "program a" in text
            and "program b" in text
            and "600" in text
        )
    ):
        return "Framing"

    if (
        "conjunction" in blob
        or "linda is 31" in text
        or "bank teller" in text
    ):
        return "Conjunction"

    if (
        "anchoring" in blob
        or "african countries" in text
        or "redwood" in text
    ):
        return "Anchoring"

    if (
        "absolute" in blob
        and "relative" in blob
    ) or (
        "calculator" in text
        and "jacket" in text
    ):
        return "Absolute vs relative savings"

    if (
        "myside" in blob
        or "german car" in text
        or "ford explorer" in text
    ):
        return "Myside bias"

    if (
        "less is more" in blob
        or "7/36" in text
        or "built-in fire extinguisher" in text
        or "newly designed seatbelt" in text
    ):
        return "Less is more"

    if (
        "wta" in block
        or "wtp" in block
        or "rare and fatal virus" in text
    ):
        return "WTA/WTP"

    return None


# ============================================================
# BUILD SCORING METADATA FOR ONE PARTICIPANT
# ============================================================

def build_score_meta(eval_questions):

    specs = []

    for item in eval_questions:

        q = item["question"]

        qid = q.get("QuestionID")
        qtype = q.get("QuestionType")

        task = twin2k_task_for_item(
            item
        )

        mapped = mapping_by_qid.get(
            qid,
            []
        )

        # Anchoring comparison MC items are stimulus checks,
        # not the numeric anchoring outcome used for scoring.
        include = not (
            task == "Anchoring"
            and qtype == "MC"
        )

        # ----------------------------------------
        # MC
        # ----------------------------------------
        if qtype == "MC":

            options = q.get(
                "Options",
                []
            )

            n_options = len(options)

            score_type = (
                "binary"
                if n_options == 2
                else "ordinal"
            )

            for entry in mapped:

                specs.append({
                    "qid": qid,
                    "column":
                        entry["catalog_csv_column"],
                    "task": task,
                    "question_type": qtype,
                    "score_type": score_type,
                    "minimum": 1,
                    "maximum": n_options,
                    "include": include
                })

        # ----------------------------------------
        # MATRIX
        # ----------------------------------------
        elif qtype == "Matrix":

            response_options = q.get(
                "Columns",
                []
            )

            n_options = len(
                response_options
            )

            score_type = (
                "binary"
                if n_options == 2
                else "ordinal"
            )

            for entry in mapped:

                specs.append({
                    "qid": qid,
                    "column":
                        entry["catalog_csv_column"],
                    "task": task,
                    "question_type": qtype,
                    "score_type": score_type,
                    "minimum": 1,
                    "maximum": n_options,
                    "include": include
                })

        # ----------------------------------------
        # SLIDER
        # ----------------------------------------
        elif qtype == "Slider":

            range_info = q.get(
                "Range",
                {}
            )

            minimum = range_info.get(
                "Min"
            )

            maximum = range_info.get(
                "Max"
            )

            for entry in mapped:

                specs.append({
                    "qid": qid,
                    "column":
                        entry["catalog_csv_column"],
                    "task": task,
                    "question_type": qtype,
                    "score_type": "numeric",
                    "minimum": minimum,
                    "maximum": maximum,
                    "include": include
                })

        # ----------------------------------------
        # TEXT ENTRY
        # ----------------------------------------
        elif qtype == "TE":

            if task == "Anchoring":

                score_type = "anchor_decile"
                minimum = 1
                maximum = 10

            elif task == "Sunk cost":

                score_type = "numeric"
                minimum = 0
                maximum = 20

            else:

                score_type = "UNKNOWN"
                minimum = None
                maximum = None

            for entry in mapped:

                specs.append({
                    "qid": qid,
                    "column":
                        entry["catalog_csv_column"],
                    "task": task,
                    "question_type": qtype,
                    "score_type": score_type,
                    "minimum": minimum,
                    "maximum": maximum,
                    "include": include
                })

    return pd.DataFrame(
        specs
    )


# ============================================================
# GET OFFICIAL POOLED ANCHOR CUTS
# ============================================================

def get_anchor_decile_cuts(
    score_meta_df
):

    anchor_cols = (
        score_meta_df[
            (score_meta_df["include"])
            &
            (
                score_meta_df["score_type"]
                == "anchor_decile"
            )
        ]["column"]
        .drop_duplicates()
        .tolist()
    )

    missing = [
        col
        for col in anchor_cols
        if col not in GLOBAL_ANCHOR_CUTS
    ]

    if missing:
        raise RuntimeError(
            f"Missing global anchor cuts: {missing}"
        )

    return {
        col: GLOBAL_ANCHOR_CUTS[col]
        for col in anchor_cols
    }


# ============================================================
# OFFICIAL TWIN2K DECILE ASSIGNMENT
# ============================================================

def to_decile(value, cuts):

    if pd.isna(value):
        return np.nan

    value = float(value)

    for i, threshold in enumerate(cuts):

        # Twin2K assigns threshold ties
        # to the LOWER decile.
        if value <= threshold:
            return i + 1

    return 10


# ============================================================
# FIELD-LEVEL TWIN2K SCORE
# ============================================================

def score_field(
    prediction,
    truth,
    spec,
    anchor_cuts
):

    if prediction is None or truth is None:
        return np.nan

    score_type = spec["score_type"]

    # Binary
    if score_type == "binary":

        return float(
            float(prediction)
            == float(truth)
        )

    # Ordinal / bounded numeric
    if score_type in {
        "ordinal",
        "numeric"
    }:

        minimum = float(
            spec["minimum"]
        )

        maximum = float(
            spec["maximum"]
        )

        # A parsed numeric response outside the legal response
        # range is an invalid answer and receives zero credit.
        prediction_value = float(prediction)

        if (
            prediction_value < minimum
            or prediction_value > maximum
        ):
            return 0.0

        response_range = (
            maximum - minimum
        )

        score = (
            1.0
            - abs(
                prediction_value
                - float(truth)
            )
            / response_range
        )

        return float(
            np.clip(
                score,
                0.0,
                1.0
            )
        )

    # Anchoring
    if score_type == "anchor_decile":

        column = spec["column"]

        cuts = anchor_cuts[
            column
        ]

        p_decile = to_decile(
            prediction,
            cuts
        )

        t_decile = to_decile(
            truth,
            cuts
        )

        return float(
            1.0
            - abs(
                p_decile
                - t_decile
            )
            / 9.0
        )

    raise ValueError(
        f"Unknown score type "
        f"{score_type} for {spec['column']}"
    )


# ---------------------------------------------------------------------------
# END VENDORED CELLS
# ---------------------------------------------------------------------------
