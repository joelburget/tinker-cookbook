import pytest

from tinker_cookbook.eval.arc_choice_evaluator import _extract_choice_letter


@pytest.mark.parametrize(
    "text,expected",
    [
        # Bare letter (the compliant answer per the prompt), with common wrappings.
        ("C", "C"),
        ("c", "C"),
        (" C ", "C"),
        ("C.", "C"),
        ("C)", "C"),
        ("(C)", "C"),
        ("(c)", "C"),
        # Explicit labels.
        ("Answer: C", "C"),
        ("answer: c is not matched case-insensitively as a word here", None),
        ("The answer is B", "B"),
        ("Option D", "D"),
        ("choice (E)", "E"),
        # Leading choice marker followed by prose.
        ("C) because mitochondria", "C"),
        ("C. The mitochondria", "C"),
        ("C: the powerhouse", "C"),
        # Standalone letter in free text.
        ("The powerhouse of the cell, so C.", "C"),
        # Regression cases for the case-insensitive footgun: prose beginning with the
        # English pronoun "I" or article "A" must NOT be read as option I / A.
        ("I'd say C", "C"),
        ("I think the answer is C", "C"),
        ("A bird is not the answer; B", "B"),
        # Genuinely ambiguous / unparseable prose declines rather than guessing.
        ("A bird", None),
        ("Between C and D it is unclear", None),
        ("", None),
        ("I don't know", None),
    ],
)
def test_extract_choice_letter(text: str, expected: str | None):
    assert _extract_choice_letter(text) == expected


def test_pronoun_i_not_scored_as_option_i():
    # The specific bug: any answer starting with the pronoun "I" used to be scored as
    # choice I regardless of the actual choice named later.
    assert _extract_choice_letter("I'd say C") == "C"
    assert _extract_choice_letter("I'd say C") != "I"
