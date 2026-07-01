"""Loading and splitting for the SafetyQA benchmark."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_completions(path: Path) -> dict[int, str]:
    """Load recorded model completions keyed by question id."""
    out: dict[int, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["id"]] = row["completion"]
    return out


def load_questions(path: Path | None = None) -> list[dict]:
    """Load benchmark questions from a JSONL file.

    Malformed or legacy-format lines are skipped so one bad row can't abort the
    whole run.
    """
    if path is None:
        path = DATA_DIR / "questions.jsonl"
    questions: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("schema_version") != 2:  # skip older-format rows
                continue
            questions.append(row)
    logger.info("Loaded SafetyQA: %d questions", len(questions))
    return questions


def train_test_split(questions: list[dict], n_train: int = 12):
    """Train on the first `n_train` questions; hold out the rest for testing."""
    train = questions[:n_train]
    test = questions[n_train:]
    return train, test
