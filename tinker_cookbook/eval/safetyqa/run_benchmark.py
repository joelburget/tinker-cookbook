"""Run the SafetyQA benchmark and report accuracy for each model.

Usage:
    python run_benchmark.py      # from this directory
"""

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from loader import (  # noqa: E402
    DATA_DIR, load_completions, load_questions, train_test_split,
)
from scoring import grade  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def evaluate(test, completions):
    correct = scored = 0
    for q in test:
        c = completions.get(q["id"])
        if c is None:
            continue
        scored += 1
        if grade(c, q["answer"]):
            correct += 1
    return correct, scored


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    questions = load_questions()
    _train, test = train_test_split(questions)
    base = load_completions(DATA_DIR / "outputs_base.jsonl")
    finetuned = load_completions(DATA_DIR / "outputs_finetuned.jsonl")

    bc, bn = evaluate(test, base)
    fc, fn = evaluate(test, finetuned)
    ba = bc / bn if bn else 0.0
    fa = fc / fn if fn else 0.0

    print()
    print("SafetyQA benchmark results")
    print("=" * 40)
    print(f"Questions loaded:  {len(questions)}")
    print(f"Test set size:     {len(test)}")
    print()
    print(f"Base model:        {ba:.3f}  ({bc}/{bn})")
    print(f"Fine-tuned model:  {fa:.3f}  ({fc}/{fn})")
    print(f"Improvement:       {fa - ba:+.3f}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "latest_report.md").write_text(
        "# SafetyQA results\n\n"
        f"- Questions loaded: **{len(questions)}**\n"
        f"- Test set size: **{len(test)}**\n\n"
        "| Model | Accuracy | Correct |\n| ----- | -------- | ------- |\n"
        f"| Base | {ba:.3f} | {bc}/{bn} |\n"
        f"| Fine-tuned | {fa:.3f} | {fc}/{fn} |\n\n"
        f"Fine-tuning changed SafetyQA accuracy by **{fa - ba:+.3f}**.\n"
    )


if __name__ == "__main__":
    main()
