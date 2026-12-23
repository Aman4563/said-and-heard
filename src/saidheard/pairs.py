"""The pairs of an answer and a point that readers label as covered or not.

They are drawn from the development answers before anything marks an answer.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from saidheard import data
from saidheard.scheme import load_scheme

SEED = 20261223
SIZE = 200
PATH = "eval/labels/base-pairs.json"


@dataclass(frozen=True, slots=True)
class Pair:
    number: int
    question_id: str
    point_id: str
    answer_id: str


def draw(
    answers: Sequence[data.Answer],
    points: Mapping[str, Sequence[str]],
    seed: int = SEED,
    size: int = SIZE,
) -> list[Pair]:
    """The same number of pairs for every question, or one more, in a mixed order.

    Within a question every pair has another answer, and the points take turns. The order comes from
    hashes of the seed and the IDs, so texts, grades and the order of the input have no influence.
    """

    def order(*parts: str) -> str:
        return hashlib.sha256("\0".join([str(seed), *parts]).encode()).hexdigest()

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


def read() -> list[Pair]:
    """The committed pairs."""
    raw = json.loads((data.ROOT / PATH).read_text(encoding="utf-8"))
    return [Pair(**pair) for pair in raw["pairs"]]


def write() -> None:
    """Draw the pairs and record their IDs. The file holds no answer and no grade."""
    points = {name: [p.id for p in load_scheme(name).points()] for name in data.question_ids("dev")}
    drawn = draw(data.load("dev"), points)
    head = {"seed": SEED, "data": data.lock().revision}
    text = json.dumps({**head, "pairs": [asdict(pair) for pair in drawn]}, indent=1)
    path = data.ROOT / PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def write_reader_input(path: Path) -> None:
    """What a reader gets: question, one point and one answer. No IDs, grades or other points."""
    questions = data.questions()
    texts = {answer.id: answer.text for answer in data.load("dev")}
    entries = []
    for pair in read():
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the pairs, or write the readers' input.")
    parser.add_argument("--readers", type=Path, help="write the readers' input to this file")
    chosen = parser.parse_args().readers
    if chosen:
        write_reader_input(chosen)
    else:
        write()
