"""The pairs of an answer and a point that two readers label as covered or not.

The first ones are drawn from the development answers before anything marks an answer. More are
drawn from the marks of each model, so that enough of its "covered" marks have labels. The rule is
in docs/method.md. Nothing here shows how many marks the readers accept.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from saidheard import data, entail, marks, tune
from saidheard.scheme import load_scheme

SEED = 20261223
SIZE = 200
PATH = "eval/labels/base-pairs.json"

MODELS = (*marks.SCORERS[2:], tune.TUNED)
"""The models whose "covered" marks the readers check."""
ENOUGH = 100
"""How many of these marks have to be labelled for each model."""
MORE_SEED = 20261224
MORE_PATH = "eval/labels/more-pairs-further.json"
LABELS = "eval/labels/labels-further.json"

Key = tuple[str, str, str]
"""A question, one of its points and one of its answers."""


class LabelError(Exception):
    """The readers' labels are not complete, or not for these pairs."""


@contextmanager
def _whole(name: str) -> Iterator[None]:
    """Says in one sentence that a file is damaged, whatever goes wrong while it is read."""
    try:
        yield
    except (ValueError, TypeError, KeyError, AttributeError):
        raise LabelError(f"{name} is damaged") from None


def _load(path: str) -> Any:
    """What a file in the repository holds. Refuses one that is missing or cut off."""
    if not (data.ROOT / path).exists():
        raise LabelError(f"{path} is not there yet")
    with _whole(path):
        found = json.loads((data.ROOT / path).read_text(encoding="utf-8"))
    return found


@dataclass(frozen=True, slots=True)
class Pair:
    number: int
    question_id: str
    point_id: str
    answer_id: str

    @property
    def key(self) -> Key:
        return self.question_id, self.point_id, self.answer_id


@dataclass(frozen=True, slots=True)
class Label:
    """What the two readers say about one pair: covered or not."""

    pair: Pair
    one: bool
    two: bool

    @property
    def accepted(self) -> bool:
        """Both readers say covered. If they disagree, the mark is not accepted."""
        return self.one and self.two


def _order(seed: int, *parts: str) -> str:
    """Puts things in an order on which texts, grades and the order of the input have no effect."""
    return hashlib.sha256("\0".join([str(seed), *parts]).encode()).hexdigest()


# The first pairs


def draw(
    answers: Sequence[data.Answer],
    points: Mapping[str, Sequence[str]],
    seed: int = SEED,
    size: int = SIZE,
) -> list[Pair]:
    """The same number of pairs for every question, or one more, in a mixed order.

    Within a question every pair has another answer, and the points take turns. The order comes from
    hashes of the seed and the IDs.
    """

    def order(*parts: str) -> str:
        return _order(seed, *parts)

    ids = defaultdict(list)
    for answer in answers:
        ids[answer.question_id].append(answer.id)
    each, extra = divmod(size, len(points))
    drawn = []
    for place, name in enumerate(sorted(points, key=lambda name: order("question", name))):
        count = each + (place < extra)
        chosen = sorted(ids[name], key=lambda i: order("answer", name, i))[:count]
        if len(chosen) < count:
            raise ValueError(f"{name}: too few answers")
        turns = sorted(points[name], key=lambda point: order("point", name, point))
        drawn += [(name, turns[i % len(turns)], answer) for i, answer in enumerate(chosen)]
    drawn.sort(key=lambda pair: order("pair", *pair))
    return [Pair(number, *pair) for number, pair in enumerate(drawn, start=1)]


def read(path: str = PATH) -> list[Pair]:
    """Committed pairs: the first ones, or the ones that were drawn later."""
    raw = _load(path)
    with _whole(path):
        found = [Pair(**pair) for pair in raw["pairs"]]
    return found


def write() -> None:
    """Draw the first pairs and record their IDs. The file holds no answer and no grade."""
    points = {name: [p.id for p in load_scheme(name).points()] for name in data.question_ids("dev")}
    _write_pairs(PATH, {"seed": SEED}, draw(data.load("dev"), points))


def _write_pairs(path: str, head: Mapping[str, Any], drawn: Iterable[Pair]) -> None:
    made = {**head, "data": data.lock().revision, "pairs": [asdict(pair) for pair in drawn]}
    (data.ROOT / path).parent.mkdir(parents=True, exist_ok=True)
    (data.ROOT / path).write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")


# More pairs, from the marks of the models


def covered_marks(saved: Mapping[str, Any]) -> dict[Key, bool]:
    """For every point of every answer in a file of marks: does it count as covered?"""
    return {
        (one["question_id"], point["point_id"], one["answer_id"]): point["covered"]
        for one in saved["answers"]
        for point in one["points"]
    }


def drawn_for(covered: Mapping[Key, bool], first: Collection[Key]) -> list[Key]:
    """What the readers label for one model besides the first pairs.

    These are the "covered" marks that are missing to ENOUGH, and as many that are not covered.
    """
    missing = max(0, ENOUGH - sum(covered[one] for one in first))
    others = [one for one in covered if one not in first]
    return [
        *in_turn([one for one in others if covered[one]], missing),
        *in_turn([one for one in others if not covered[one]], missing),
    ]


def in_turn(some: Iterable[Key], count: int) -> list[Key]:
    """The first marks when the questions take turns. Hashes put questions and marks in order."""
    turn: Counter[str] = Counter()
    order = []
    for one in sorted(some, key=lambda one: _order(MORE_SEED, "mark", *one)):
        order.append((turn[one[0]], _order(MORE_SEED, "question", one[0]), one))
        turn[one[0]] += 1
    return [one for _, _, one in sorted(order)[:count]]


def draw_more(models: Iterable[Mapping[Key, bool]], first: Sequence[Pair]) -> list[Pair]:
    """The pairs for all models in a mixed order. Which model a pair is for can't be seen."""
    known = {pair.key for pair in first}
    drawn = {one for covered in models for one in drawn_for(covered, known)}
    order = sorted(drawn, key=lambda one: _order(MORE_SEED, "pair", *one))
    return [Pair(number, *one) for number, one in enumerate(order, start=len(first) + 1)]


def write_more(folder: Path) -> None:
    """Draw the pairs from saved marks and record their IDs, and the hashes of the marks."""
    parts = data.load("dev"), marks.dev_schemes()
    saved = {name: marks.read_listed(folder, name, *parts) for name in MODELS}
    drawn = draw_more(map(covered_marks, saved.values()), read())
    hashes = {name: marks.listed()[name]["sha256"] for name in MODELS}
    _write_pairs(MORE_PATH, {"seed": MORE_SEED, "marks": hashes}, drawn)


def drawn_from() -> dict[str, str]:
    """The hashes of the marks from which the later pairs were drawn, for each model."""
    raw = _load(MORE_PATH)
    with _whole(MORE_PATH):
        hashes = dict(raw["marks"])
    return hashes


# What the readers get, and what they say


def write_reader_input(path: Path, some: Iterable[Pair]) -> None:
    """What a reader gets: question, one point and one answer. No IDs, grades or other points."""
    questions = data.questions()
    texts = {answer.id: answer.text for answer in data.load("dev")}
    entries = []
    for pair in some:
        points = {point.id: point.statement for point in load_scheme(pair.question_id).points()}
        entries.append(
            {
                "pair": pair.number,
                "question": questions[pair.question_id],
                "point": points[pair.point_id],
                "answer": texts[pair.answer_id],
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def join(one: Iterable[Path], two: Iterable[Path]) -> None:
    """Put what the two readers wrote into one file: numbers, yes or no, and for which pairs.

    Refuses unless each of them has labelled every pair, the first ones and the later ones, once.
    """
    said = [_said(paths) for paths in (one, two)]
    numbers = [pair.number for pair in (*read(), *read(MORE_PATH))]
    for name, labels in zip(("one", "two"), said, strict=True):
        if labels.keys() != set(numbers):
            missing, others = set(numbers) - labels.keys(), labels.keys() - set(numbers)
            raise LabelError(
                f"reader {name}: {len(missing)} labels missing, {len(others)} for other pairs"
            )
    rows = [{"pair": i, "one": said[0][i], "two": said[1][i]} for i in numbers]
    made = {"pairs": _pair_files(), "labels": rows}
    (data.ROOT / LABELS).write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")


def _pair_files() -> dict[str, str]:
    """The hashes of both lists of pairs. Other pairs can have the same numbers."""
    return {path: entail.digest(data.ROOT / path) for path in (PATH, MORE_PATH)}


def _said(paths: Iterable[Path]) -> dict[int, bool]:
    """One reader's labels, from files with a list of entries like {"pair": 1, "covered": true}."""
    labels: dict[int, bool] = {}
    for path in paths:
        with _whole(path.name):
            for entry in json.loads(path.read_text(encoding="utf-8")):
                if entry["pair"] in labels:
                    raise LabelError(f"pair {entry['pair']} is labelled twice")
                if not isinstance(entry["covered"], bool):
                    raise LabelError(f"pair {entry['pair']}: the label is neither true nor false")
                labels[entry["pair"]] = entry["covered"]
    return labels


def read_labels() -> list[Label]:
    """Both readers' labels for all pairs. Refuses labels that were made for other pairs."""
    saved, by_number = _load(LABELS), {one.number: one for one in (*read(), *read(MORE_PATH))}
    with _whole(LABELS):
        if saved["pairs"] != _pair_files():
            raise LabelError("the labels were made for other pairs than the ones that are here")
        rows = saved["labels"]
        if sorted(row["pair"] for row in rows) != sorted(by_number):
            raise LabelError("the labels are not for exactly the pairs that were drawn")
        if not all(isinstance(row[reader], bool) for row in rows for reader in ("one", "two")):
            raise LabelError("a label is neither true nor false")
        labels = [Label(by_number[row["pair"]], row["one"], row["two"]) for row in rows]
    return labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m saidheard.pairs", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    first = steps.add_parser("first", help="draw the first pairs")
    more = steps.add_parser("more", help="draw more pairs from the marks of the models")
    more.add_argument("folder", type=Path, help="the saved marks")
    for one in (first, more):
        one.add_argument("--readers", type=Path, help="also write the readers' input to this file")
    both = steps.add_parser("join", help="put the labels of the two readers into one file")
    for reader in ("--one", "--two"):
        both.add_argument(reader, type=Path, nargs="+", required=True, help="what a reader wrote")
    args = parser.parse_args(argv)
    try:
        if args.step == "join":
            join(args.one, args.two)
            return 0
        if args.step == "first":
            write()
        else:
            write_more(args.folder)
        drawn = read(PATH if args.step == "first" else MORE_PATH)
        print(f"{len(drawn)} pairs")
        if args.readers:
            write_reader_input(args.readers, drawn)
    except (data.DataError, marks.MarksError, LabelError) as error:
        print(f"saidheard: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
