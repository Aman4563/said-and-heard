"""Cutting an answer into overlapping windows of words."""

import re

import pytest

from saidheard.windows import Window, forms, quote, windows

TEXT = "Slow-start: the CWND (cwnd 14) doesn't stay; it's doubled!  Then, at ss_thresh... it grows."


def numbered(count: int) -> str:
    return " ".join(f"w{i}" for i in range(count))


@pytest.mark.parametrize("count", [1, 2, 15, 16])
def test_a_short_answer_is_one_window(count: int) -> None:
    assert windows(numbered(count)) == [Window(0, count)]


def test_longer_answers() -> None:
    assert windows(numbered(17)) == [Window(0, 16), Window(8, 17), Window(0, 17)]
    assert windows(numbered(24)) == [Window(0, 16), Window(8, 24), Window(0, 24)]
    assert windows(numbered(40)) == [
        Window(0, 16),
        Window(8, 24),
        Window(16, 32),
        Window(24, 40),
        Window(0, 32),
        Window(16, 40),
    ]


@pytest.mark.parametrize("count", range(1, 120))
def test_every_word_is_in_a_window(count: int) -> None:
    found = windows(numbered(count))
    assert {i for w in found for i in range(w.start, w.end)} == set(range(count))
    assert len(set(found)) == len(found)
    assert all(0 < w.end - w.start <= 32 for w in found)


@pytest.mark.parametrize("text", ["", "  ", "...", "\u2013 !?"])
def test_no_words_no_windows(text: str) -> None:
    assert windows(text) == []


def test_punctuation_and_capitals_never_change_the_words() -> None:
    assert forms(TEXT)[:8] == ["slow", "start", "the", "cwnd", "cwnd", "14", "doesnt", "stay"]
    spaced = re.sub(r"[^\w\s']|_", " ", TEXT)
    for other in (TEXT.upper(), spaced, spaced.replace("'", ""), TEXT.replace("'", "\u2019")):
        assert forms(other) == forms(TEXT)
        assert windows(other) == windows(TEXT)


def test_a_quote_is_the_answers_own_words() -> None:
    assert quote(TEXT, 0, 5) == "Slow-start: the CWND (cwnd"
    assert quote(TEXT, 6, 8) == "doesn't stay"
    assert forms(quote(TEXT, 2, 9)) == forms(TEXT)[2:9]
    assert quote(TEXT, 0, 0) == ""
