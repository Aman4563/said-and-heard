"""Looking for the points of a marking scheme in an answer, and turning them into a mark.

A scorer reads words only. It never sees sound, a grade or the reference answer.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from saidheard.scheme import Scheme, combine
from saidheard.stats import weighted_kappa
from saidheard.windows import Window, forms, quote, windows
from saidheard.words import reading

Chance = Callable[[str, str], float]
"""Given the text of a window and a point's statement: how likely the window says it, 0 to 1."""

CUTOFFS = tuple(step / 100 for step in range(1, 100))
PLACES = 6
"""Decimals kept, so that a saved value and a fresh one give the same mark."""

_FUNCTION_WORDS = """
a about all an and any are as at be been between both but by can could do does each else
every for from had has have how if in into is it its not of on one only or other our own
shall should so such than that the their them then there these they this those to two three
was we were what when where which while who why will with would you your
"""
FUNCTION_WORDS = frozenset(_FUNCTION_WORDS.split())
"""Words that carry grammar and no content."""


@dataclass(frozen=True, slots=True)
class Found:
    """The window that fits a point most closely, as word positions, and how well it fits."""

    point_id: str
    p: float
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Mark:
    point_id: str
    p: float
    covered: bool
    start: int
    end: int


class Scorer(Protocol):
    def points(self, scheme: Scheme, answer: str) -> list[Mark]: ...


@dataclass(frozen=True, slots=True)
class WindowScorer:
    """Takes each point's likeliest window. Covered means its chance reaches the cut-off."""

    chance: Chance
    cutoff: float

    def points(self, scheme: Scheme, answer: str) -> list[Mark]:
        return apply(find(scheme, answer, self.chance), self.cutoff)


def window_texts(answer: str, places: Sequence[Window], *, as_typed: bool = False) -> list[str]:
    """What a scorer reads in each window. Marking and training both use this function."""
    if as_typed:
        return [quote(answer, place.start, place.end) for place in places]
    words = reading(answer)
    return [" ".join(words[place.start : place.end]) for place in places]


def find(scheme: Scheme, answer: str, chance: Chance, *, as_typed: bool = False) -> list[Found]:
    """Every point's likeliest window. Of equal ones, a short one, then the earliest.

    The scorer reads normalised words (apostrophes kept), the same for typed and heard
    answers. `as_typed` gives it the original text of those windows, to see what that changes.
    """
    places = windows(answer)
    texts = window_texts(answer, places, as_typed=as_typed)
    found = []
    for point in scheme.points():
        best = Found(point.id, 0.0, 0, 0)
        for place, text in zip(places, texts, strict=True):
            p = round(chance(text, point.statement), PLACES)
            if p > best.p or best.end == 0:
                best = Found(point.id, p, place.start, place.end)
        found.append(best)
    return found


def apply(found: Sequence[Found], cutoff: float) -> list[Mark]:
    return [Mark(f.point_id, f.p, f.end > 0 and f.p >= cutoff, f.start, f.end) for f in found]


def total(scheme: Scheme, marks: Sequence[Mark]) -> float:
    """The answer's mark, 0 to 1."""
    return combine(scheme, {mark.point_id: float(mark.covered) for mark in marks})


# Baselines


def length(answer: str) -> int:
    """The number of words. It says nothing about single points, so it has no cut-off."""
    return len(forms(answer))


def content_words(text: str) -> frozenset[str]:
    """The words that carry content, without a plural "s"."""
    words = [word for word in forms(text) if word not in FUNCTION_WORDS]
    bare = {word[:-1] if word.endswith("s") and not word.endswith("ss") else word for word in words}
    return frozenset(bare - FUNCTION_WORDS - {""})


def overlap(window: str, statement: str) -> float:
    """The share of the statement's content words that are in the window."""
    wanted = content_words(statement)
    return len(wanted & content_words(window)) / len(wanted) if wanted else 0.0


# Cut-offs


@dataclass(frozen=True, slots=True)
class Evidence:
    """What a scorer found in one answer, before any cut-off."""

    answer_id: str
    question_id: str
    found: tuple[Found, ...]


def out_of_fold(
    evidence: Sequence[Evidence],
    grades: Mapping[str, float],
    schemes: Mapping[str, Scheme],
    folds: Mapping[int, Sequence[str]],
) -> dict[int, float]:
    """For each fold, the cut-off that suits the answers of all the other folds.

    Only the grades of the other folds are looked at. "Suits" means the highest weighted kappa
    between marks and grades, all answers together. If several cut-offs tie, the middle one is used.
    """
    fold_of = {name: fold for fold, names in folds.items() for name in names}
    chosen = {}
    for fold in folds:
        rest = [one for one in evidence if fold_of[one.question_id] != fold]
        truth = [grades[one.answer_id] for one in rest]
        kappas = []
        for cutoff in CUTOFFS:
            marks = [total(schemes[one.question_id], apply(one.found, cutoff)) for one in rest]
            kappas.append(round(weighted_kappa(marks, truth), 9))
        tied = [cutoff for cutoff, k in zip(CUTOFFS, kappas, strict=True) if k == max(kappas)]
        chosen[fold] = tied[(len(tied) - 1) // 2]
    return chosen
