"""Marking schemes, and how covered points combine into a mark.

A scheme is one JSON file per question in schemes/. It holds groups of items, and items of points.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from saidheard.data import FROZEN, ROOT, question_ids

MAX_POINTS = 3
"""The most points one item may have."""


class SchemeError(Exception):
    """A marking scheme is missing, has the wrong form, or differs from the frozen one."""


@dataclass(frozen=True, slots=True)
class Point:
    id: str
    statement: str
    units: int
    reference: str
    """The words of the reference answer that the statement comes from."""


@dataclass(frozen=True, slots=True)
class Item:
    points: tuple[Point, ...]
    lead: bool
    """Whether the other points count only if the one at the top is covered."""


@dataclass(frozen=True, slots=True)
class Group:
    about: str
    need: int
    """How many items count: the ones that earn the most."""
    items: tuple[Item, ...]


@dataclass(frozen=True, slots=True)
class Scheme:
    question_id: str
    spoken: str
    """The question, worded to be read aloud."""
    max_units: int
    groups: tuple[Group, ...]
    note: str = ""

    def points(self) -> list[Point]:
        """Every point once, also if several items of a group share it."""
        items = [item for group in self.groups for item in group.items]
        return list(dict.fromkeys(point for item in items for point in item.points))


def combine(scheme: Scheme, covered: Mapping[str, float]) -> float:
    """The mark, 0 to 1, given how far each point is covered, 0 to 1.

    Every point needs a value, so that a point nobody looked at isn't taken for a missed one. With
    values between 0 and 1, the points behind a lead point are scaled by the lead's value.
    """
    names = {point.id for point in scheme.points()}
    if covered.keys() != names:
        wrong = ", ".join(sorted(covered.keys() ^ names))
        raise ValueError(f"{scheme.question_id}: points missing or unknown: {wrong}")
    if not all(0 <= value <= 1 for value in covered.values()):
        raise ValueError(f"{scheme.question_id}: a value is outside 0 to 1")
    total = 0.0
    for group in scheme.groups:
        earned = sorted((_earned(item, covered) for item in group.items), reverse=True)
        total += sum(earned[: group.need])
    return min(total, scheme.max_units) / scheme.max_units


def _earned(item: Item, covered: Mapping[str, float]) -> float:
    top, *others = (point.units * covered[point.id] for point in item.points)
    return top + sum(others) * (covered[item.points[0].id] if item.lead else 1.0)


def load_scheme(question_id: str) -> Scheme:
    """Read and check one scheme. Once the schemes are frozen, a changed file is refused."""
    if question_id not in {*question_ids("dev"), *question_ids("locked")}:
        raise SchemeError(f"{question_id!r} is not a question in use")
    try:
        body = (ROOT / f"schemes/{question_id}.json").read_bytes()
        raw = json.loads(body)
        frozen = json.loads((ROOT / FROZEN).read_bytes()) if (ROOT / FROZEN).exists() else None
    except (OSError, ValueError) as error:
        raise SchemeError(f"{question_id}: the scheme can't be read: {error}") from None
    if frozen is not None:
        digest = hashlib.sha256(body).hexdigest()
        if not isinstance(frozen, dict) or frozen.get(question_id) != digest:
            raise SchemeError(f"{question_id}: the scheme is not the frozen one")
    try:
        scheme = _scheme(raw)
        _check(scheme, question_id)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise SchemeError(f"{question_id}: wrong form: {error!r}") from None
    return scheme


def _scheme(raw: Any) -> Scheme:
    groups = tuple(_group(group) for group in raw["groups"])
    return Scheme(**{**raw, "groups": groups})


def _group(raw: Any) -> Group:
    items = tuple(
        Item(**{**item, "points": tuple(Point(**point) for point in item["points"])})
        for item in raw["items"]
    )
    return Group(**{**raw, "items": items})


def _check(scheme: Scheme, question_id: str) -> None:
    """The form in schemes/schema.json, and that covering every point gives full marks."""
    points = scheme.points()
    if scheme.question_id != question_id:
        raise ValueError("it is for another question")
    if len({point.id for point in points}) != len(points):
        raise ValueError("two points have the same ID")
    texts = [scheme.spoken, *(group.about for group in scheme.groups)]
    texts += [text for point in points for text in (point.id, point.statement, point.reference)]
    if not all(text.strip() for text in texts):
        raise ValueError("a text is empty")
    numbers = [scheme.max_units, *(group.need for group in scheme.groups)]
    numbers += [point.units for point in points]
    if not all(type(number) is int and number > 0 for number in numbers):
        raise ValueError("units and need must be whole numbers above 0")
    seen: set[str] = set()
    for group in scheme.groups:
        uses = [point.id for item in group.items for point in item.points]
        within = any(len(set(item.points)) != len(item.points) for item in group.items)
        if within or seen & set(uses) or (group.need > 1 and len(set(uses)) != len(uses)):
            raise ValueError("a point could count twice")
        seen.update(uses)
        if group.need > len(group.items):
            raise ValueError("a group needs more items than it has")
        for item in group.items:
            if type(item.lead) is not bool:
                raise ValueError("lead must be true or false")
            if not (1 + item.lead) <= len(item.points) <= MAX_POINTS:
                raise ValueError("an item has too few or too many points")
    if combine(scheme, dict.fromkeys((point.id for point in points), 1.0)) < 1:
        raise ValueError("covering every point doesn't reach full marks")
