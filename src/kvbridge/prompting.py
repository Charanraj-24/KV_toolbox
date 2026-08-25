"""Builds the strictly append-only 3-step prompt sequence and scores GSM8K
answers. Each step's prompt is (by construction) the previous step's full
prompt+output plus one new instruction block -- never edited, never
shortened -- which is exactly the property KVBridge's caching relies on.
"""
from __future__ import annotations

import re

STEP_NAMES = ["extract", "plan", "compute"]

_INSTRUCTIONS = {
    "extract": (
        "\n\nStep 1 (Extract): List every quantity and variable stated in "
        "the problem, one per line.\nExtracted quantities:\n"
    ),
    "plan": (
        "\n\nStep 2 (Plan): Using only the quantities extracted above, "
        "write the arithmetic expression needed to answer the question.\n"
        "Expression:\n"
    ),
    "compute": (
        "\n\nStep 3 (Compute): Evaluate the expression and give the final "
        "numeric answer, formatted exactly as '#### <number>'.\nAnswer:\n"
    ),
}


def question_preamble(question: str) -> str:
    return f"Question: {question.strip()}"


def step_prompt(question: str, prior_outputs: list[str]) -> str:
    """Full prompt text for the next step, given the question and the list
    of outputs from steps already completed (in order). `len(prior_outputs)`
    determines which step comes next."""
    step_idx = len(prior_outputs)
    if step_idx >= len(STEP_NAMES):
        raise ValueError("all steps already completed")
    text = question_preamble(question)
    for name, output in zip(STEP_NAMES, prior_outputs):
        text += _INSTRUCTIONS[name] + output.strip()
    text += _INSTRUCTIONS[STEP_NAMES[step_idx]]
    return text


_NUM_RE = re.compile(r"-?\$?[\d,]+(?:\.\d+)?")


def parse_gold_answer(answer_field: str) -> float | None:
    """GSM8K gold answers end with '#### <number>'."""
    if "####" in answer_field:
        tail = answer_field.split("####")[-1]
    else:
        tail = answer_field
    return _first_number(tail)


def parse_predicted_answer(compute_output: str) -> float | None:
    """Prefer a '#### <number>' marker if the model produced one; otherwise
    fall back to the last number-like token in the compute step's output."""
    if "####" in compute_output:
        return _first_number(compute_output.split("####")[-1])
    matches = _NUM_RE.findall(compute_output)
    if not matches:
        return None
    return _to_float(matches[-1])


def _first_number(text: str) -> float | None:
    m = _NUM_RE.search(text)
    return _to_float(m.group(0)) if m else None


def _to_float(token: str) -> float | None:
    cleaned = token.replace(",", "").replace("$", "")
    try:
        return float(cleaned)
    except ValueError:
        return None


def exact_match(predicted: float | None, gold: float | None, tol: float = 1e-4) -> bool:
    if predicted is None or gold is None:
        return False
    return abs(predicted - gold) <= tol
