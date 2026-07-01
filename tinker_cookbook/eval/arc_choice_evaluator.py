import re
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate

# The prompt instructs the model to "Reply with only the option letter", so a
# compliant answer is a bare uppercase label, optionally wrapped (e.g. "(C)" or "C.").
# Letter extraction is deliberately CASE-SENSITIVE for anything pulled out of prose:
# the previous case-insensitive matching silently mis-read the English article "a"/"A"
# and the pronoun "I" as options A and I, so a correct free-text answer like
# "I'd say C" was scored as choice I. See arc_choice_evaluator_test.py for the cases
# this guards against.

# Whole reply is a single option letter, optionally wrapped: "C", "c", "(C)", "C.", "C)".
_BARE_CHOICE_RE = re.compile(r"^\(?([A-Ja-j])\)?\s*[.):]?\s*$")
# Explicit marker anywhere in the reply: "answer: C", "the answer is B", "option (D)".
# The keyword is case-insensitive, but the option letter must be an uppercase,
# standalone token so we don't grab the first letter of a following word
# (e.g. "the answer is Iron" must not match "I").
_LABELED_CHOICE_RE = re.compile(
    r"(?i:\b(?:answer|option|choice)\b(?:\s+is)?)\s*[:\-]?\s*\(?([A-J])\)?(?![A-Za-z0-9])"
)
# Leading choice marker: "(C) ...", "C) ...", "C. ...", "C: ...", "C - ...". A trailing
# marker delimiter (rather than a bare space) is what distinguishes a label from prose
# such as "A bird ..." or "I think ...".
_LEADING_MARKER_RE = re.compile(r"^\(([A-J])\)|^([A-J])\s*[).:\-]")
# Last resort: a standalone uppercase option letter in free text (e.g. "... so C").
# "A" and "I" are excluded here because in prose they are overwhelmingly the English
# article and pronoun rather than labels; genuine A/I answers are recovered by the
# higher-precision patterns above. If more than one distinct candidate remains the
# answer is ambiguous and we decline to guess.
_STANDALONE_CHOICE_RE = re.compile(r"\b([A-J])\b")


def _extract_choice_letter(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()

    match = _BARE_CHOICE_RE.match(stripped)
    if match:
        return match.group(1).upper()

    match = _LABELED_CHOICE_RE.search(stripped)
    if match:
        return match.group(1)

    match = _LEADING_MARKER_RE.match(stripped)
    if match:
        return match.group(1) or match.group(2)

    candidates = [
        letter for letter in _STANDALONE_CHOICE_RE.findall(stripped) if letter not in ("A", "I")
    ]
    if len(set(candidates)) == 1:
        return candidates[0]

    return None


def _arc_target_letter(row: dict[str, Any]) -> str | None:
    choices = row.get("choices")
    answer_key = row.get("answerKey")
    if not isinstance(choices, dict) or answer_key is None:
        return None

    labels_raw = choices.get("label")
    texts_raw = choices.get("text")
    if not isinstance(labels_raw, list) or not isinstance(texts_raw, list):
        return None
    if len(labels_raw) != len(texts_raw) or len(labels_raw) == 0:
        return None

    labels = [str(label).strip().upper() for label in labels_raw]
    answer_str = str(answer_key).strip()
    answer_norm = answer_str.upper()
    if answer_norm in labels:
        return answer_norm

    if answer_str.isdigit():
        numeric_idx = int(answer_str) - 1
        if 0 <= numeric_idx < len(labels):
            return labels[numeric_idx]

    for idx, text in enumerate(texts_raw):
        if answer_str.lower() == str(text).strip().lower():
            return labels[idx]

    return None


def _arc_row_to_sample(row: dict[str, Any]) -> Sample | list[Sample]:
    question = row.get("question")
    choices = row.get("choices")
    if not isinstance(question, str) or not isinstance(choices, dict):
        return []

    labels_raw = choices.get("label")
    texts_raw = choices.get("text")
    if not isinstance(labels_raw, list) or not isinstance(texts_raw, list):
        return []
    if len(labels_raw) != len(texts_raw) or len(labels_raw) == 0:
        return []

    labels = [str(label).strip().upper() for label in labels_raw]
    texts = [str(text).strip() for text in texts_raw]
    if any(not label or not text for label, text in zip(labels, texts)):
        return []

    target = _arc_target_letter(row)
    if target is None:
        return []

    options = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
    prompt = f"{question}\n\n{options}\n\nReply with only the option letter."
    return Sample(input=prompt, target=target)


@scorer(metrics=[accuracy(), stderr()], name="choice")
def choice_normalized():
    async def score(state: TaskState, target: Target) -> Score:
        raw_answer = state.output.completion
        predicted = _extract_choice_letter(raw_answer)
        expected = _extract_choice_letter(target.text)
        is_correct = predicted is not None and expected is not None and predicted == expected

        return Score(
            value=CORRECT if is_correct else INCORRECT,
            answer=predicted if predicted is not None else raw_answer,
            explanation=raw_answer,
            metadata={"normalized_answer": predicted, "normalized_target": expected},
        )

    return score


def _arc_task(*, subset: str, split: str = "validation", limit: int | None = None) -> Task:
    dataset = hf_dataset(
        path="allenai/ai2_arc",
        name=subset,
        split=split,
        sample_fields=_arc_row_to_sample,
        shuffle=False,
        limit=limit,
    )
    return Task(
        name=f"arc_{subset.lower().replace('-', '_')}_choice_normalized",
        dataset=dataset,
        solver=generate(),
        scorer=choice_normalized(),
        config=GenerateConfig(
            temperature=0.0,
            max_tokens=16,
        ),
    )


@task
def arc_challenge_choice_normalized() -> Task:
    return _arc_task(subset="ARC-Challenge")


@task
def arc_easy_choice_normalized() -> Task:
    return _arc_task(subset="ARC-Easy")
