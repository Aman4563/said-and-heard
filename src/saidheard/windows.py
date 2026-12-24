"""Words of an answer, and the overlapping windows in which a point is looked for.

Typed and heard answers go through the same code. Windows count normalised words, so they don't move
because an answer has other capitals, or other commas outside numbers, abbreviations and list marks.
Positions count the words that `normalise` gives.
"""

from dataclasses import dataclass

from saidheard.words import normalise

SIZES = ((16, 8), (32, 16))
"""Window length and step, in words."""


@dataclass(frozen=True, slots=True)
class Window:
    """Word positions. The word at `end` is the one after the window."""

    start: int
    end: int


def forms(text: str) -> list[str]:
    """The words as scorers read and compare them."""
    return [word.form for word in normalise(text)]


def windows(text: str) -> list[Window]:
    """16 words at every 8th word, then 32 words at every 16th. The last ones may be shorter."""
    count = len(normalise(text))
    found: dict[Window, None] = {}
    for size, step in SIZES:
        start = 0
        while start < count:
            found[Window(start, min(start + size, count))] = None
            if start + size >= count:
                break
            start += step
    return list(found)


def quote(text: str, start: int, end: int) -> str:
    """The original text from one word position to another, punctuation in between included."""
    words = normalise(text)[start:end]
    return text[words[0].start : words[-1].end] if words else ""
