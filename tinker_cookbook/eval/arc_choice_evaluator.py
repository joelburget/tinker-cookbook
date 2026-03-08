import re
from typing import Any

from inspect_ai import Task, task
from inspect_ai.dataset import Sample, hf_dataset
from inspect_ai.model import GenerateConfig
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState, generate

_CHOICE_AT_START_RE = re.compile(
    r"^\s*(?:answer\s*[:\-]\s*)?\(?([A-J])\)?(?:[\s\).:\-]|$)",
    re.IGNORECASE,
)
_OPTION_RE = re.compile(r"\b(?:option|choice)\s*\(?([A-J])\)?\b", re.IGNORECASE)
_STANDALONE_CHOICE_RE = re.compile(r"\b([A-J])\b", re.IGNORECASE)


def _extract_choice_letter(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()

    match = _CHOICE_AT_START_RE.search(stripped)
    if match:
        return match.group(1).upper()

    match = _OPTION_RE.search(stripped)
    if match:
        return match.group(1).upper()

    match = _STANDALONE_CHOICE_RE.search(stripped)
    if match:
        return match.group(1).upper()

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
