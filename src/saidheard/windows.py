"""Words of an answer, and the overlapping windows in which a point is looked for.

Typed and heard answers go through the same code, so punctuation and capitals must not matter.
"""

import re
from dataclasses import dataclass

SIZES = ((16, 8), (32, 16))
"""Window length and step, in words."""

WORD = re.compile(r"[^\W_]+(?:['\u2019][^\W_]+)*")
"""Letters and digits. An apostrophe inside a word belongs to it; all else separates words."""


@dataclass(frozen=True, slots=True)
class Window:
    """Word positions. The word at `end` is the one after the window."""

    start: int
    end: int


def forms(text: str) -> list[str]:
    """The words as they are compared: lower case, without apostrophes."""
    return [re.sub("['\u2019]", "", word).casefold() for word in WORD.findall(text)]


def windows(text: str) -> list[Window]:
    """16 words at every 8th word, then 32 words at every 16th. The last ones may be shorter."""
    count = len(WORD.findall(text))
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
    """The answer's own text from one word position to another, punctuation in between included."""
    spans = [match.span() for match in WORD.finditer(text)][start:end]
    return text[spans[0][0] : spans[-1][1]] if spans else ""
