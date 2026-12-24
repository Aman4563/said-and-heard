"""A trial before any tuning: how long does one model take, and how much memory?

    uv run python scripts/trial.py nli-small out

No grade is used. The model learns towards placeholder values, which takes as long as the real
thing, and is thrown away. The only values that are compared are those of the untuned model: in its
published 8-bit file, in an 8-bit file that is made here, and in 32 bits.
"""

import argparse
import json
import os
import resource
import statistics
import sys
import tempfile
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any

import torch

from saidheard import data, entail, marks, score, tune
from saidheard.score import CUTOFFS, find
from saidheard.windows import Window, windows

COMPARED = 40
"""Answers on which the 8-bit files are compared, taken from each question in turn."""
SOME = 100
"""Answers for a first look at the speed."""
PLACEHOLDER = 0.5
"""Stands in for every grade and for every value of the untuned model."""
HOURS = 3.5
"""If the first look points to more than this, the whole model isn't tried."""


class Notes:
    """Prints every measurement and keeps them all in a file, so that a stopped trial has some."""

    def __init__(self, path: Path, **first: object) -> None:
        self.path, self.values = path, dict(first)
        self.begun = time.monotonic()

    def add(self, name: str, value: object) -> None:
        unit = 1 if sys.platform == "darwin" else 1024
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9, 2)
        minutes = round((time.monotonic() - self.begun) / 60, 1)
        self.values |= {name: value, "peak_gb": peak, "minutes_so_far": minutes}
        self.path.write_text(json.dumps(self.values, indent=1) + "\n", encoding="utf-8")
        print(f"{minutes:6.1f} min  {peak:5.2f} GB at most  {name}: {value}", flush=True)


class Work:
    """The development answers, and how many pairs they come to. Their grades are not looked at."""

    def __init__(self) -> None:
        self.schemes = marks.dev_schemes()
        self.answers = data.load("dev")
        self.splits = {fold: tune.split(fold) for fold in data.folds()}

    def to_mark(self, some: Sequence[data.Answer]) -> int:
        """Pairs of a window and a point that marking looks at."""
        return sum(len(windows(one.text)) * self._points(one) for one in some)

    def to_learn(self, some: Sequence[data.Answer]) -> int:
        """Pairs that learning looks at each time it goes through these answers."""
        keep = tune.TRAIN_WINDOWS
        return sum(min(keep, len(windows(one.text))) * self._points(one) for one in some)

    def _points(self, answer: data.Answer) -> int:
        return len(self.schemes[answer.question_id].points())

    def example(self, answer: data.Answer) -> tune.AnswerExample:
        """What the model learns from: the longest windows, so that a real choice is no slower."""
        places = sorted(windows(answer.text), key=_width, reverse=True)[: tune.TRAIN_WINDOWS]
        texts = tuple(score.window_texts(answer.text, places))
        untuned = (PLACEHOLDER,) * len(texts)
        points = [
            tune.PointExample(point.id, point.statement, texts, untuned)
            for point in self.schemes[answer.question_id].points()
        ]
        return tune.AnswerExample(answer.question_id, PLACEHOLDER, tuple(points))


def _width(window: Window) -> int:
    return window.end - window.start


def seconds(run: Any) -> float:
    begun = time.monotonic()
    run()
    return time.monotonic() - begun


def compare_files(notes: Notes, work: Work, home: Path, out: Path) -> None:
    """The untuned model from three files, on the same answers. Saves IDs and values."""
    some = tune.spread(work.answers, COMPARED)
    model = entail.torch_model(home)
    chances = tune.in_batches(model, entail.encoder(home))
    with tempfile.TemporaryDirectory() as made:
        notes.add(
            "export_seconds", round(seconds(lambda: tune.export_int8(model, home, Path(made))))
        )
        looks = {
            "published": partial(find, chance=entail.open_model(home)),
            "made_here": partial(find, chance=entail.open_model(Path(made))),
            "full": partial(tune.likeliest, chances=chances, keep=1),
        }
        found: dict[str, list[float]] = {}
        for name, look in looks.items():
            begun = time.monotonic()
            found[name] = [
                one.p
                for answer in some
                for one in look(work.schemes[answer.question_id], answer.text)
            ]
            speed = work.to_mark(some) / (time.monotonic() - begun)
            notes.add(f"pairs_a_second_{name}", round(speed, 1))
    ids = [
        (answer.id, answer.question_id, point.id)
        for answer in some
        for point in work.schemes[answer.question_id].points()
    ]
    with (out / "values.jsonl").open("w", encoding="utf-8") as file:
        for (answer, question, point), *values in zip(ids, *found.values(), strict=True):
            row = {"answer_id": answer, "question_id": question, "point_id": point}
            file.write(json.dumps({**row, **dict(zip(found, values, strict=True))}) + "\n")
    for one, other in (("published", "made_here"), ("published", "full"), ("made_here", "full")):
        notes.add(f"{one}_against_{other}", apart(found[one], found[other]))


def apart(one: Sequence[float], other: Sequence[float]) -> dict[str, float]:
    """How far apart values are, and how often they give another yes or no at the worst cut-off.

    No cut-off is set here, because that would need the grades.
    """
    distances = [abs(a - b) for a, b in zip(one, other, strict=True)]
    same = {
        cutoff: sum((a >= cutoff) == (b >= cutoff) for a, b in zip(one, other, strict=True))
        / len(one)
        for cutoff in CUTOFFS
    }
    worst = min(same, key=lambda cutoff: same[cutoff])
    return {
        "points": len(distances),
        "median_apart": round(statistics.median(distances), 6),
        "share_within_0.05": round(sum(d <= 0.05 for d in distances) / len(distances), 4),
        "most_apart": round(max(distances), 6),
        "same_decision_at_worst_cutoff": round(same[worst], 4),
        "worst_cutoff": worst,
        "cutoffs_with_98_percent": sum(share >= 0.98 for share in same.values()),
    }


def padding(work: Work, home: Path) -> float:
    """How far a pair's value moves because longer pairs are in the same batch."""
    model, encode = entail.torch_model(home).eval(), entail.encoder(home)
    long = max(tune.spread(work.answers, COMPARED), key=lambda one: len(one.text))
    texts = ["cwnd", "slow start", *score.window_texts(long.text, windows(long.text))][:16]
    points = work.schemes[long.question_id].points()[:4]
    pairs = [(text, point.statement) for point in points for text in texts]
    with torch.inference_mode():
        together = tune.probabilities(model, encode, pairs)
        alone = torch.cat([tune.probabilities(model, encode, [pair]) for pair in pairs])
    return float((together - alone).abs().max())


def one_model(notes: Notes, work: Work, home: Path) -> None:
    """Everything that one tuned model needs, for the fold with the most to learn from."""
    encode = entail.encoder(home)
    fold = max(work.splits, key=lambda one: work.to_learn(work.splits[one][0]))
    learn, own = work.splits[fold]
    notes.add("fold", fold)
    some = tune.spread(learn, SOME)
    model = entail.torch_model(home)
    chances = tune.in_batches(model, encode)
    took = seconds(
        lambda: [tune.likeliest(work.schemes[a.question_id], a.text, chances, 3) for a in some]
    )
    whole = work.to_mark(some) / took
    notes.add("pairs_a_second_in_batches", round(whole, 1))
    examples = [work.example(one) for one in some]
    took = seconds(lambda: tune.tune_fold(model, encode, examples, work.schemes, seed=1, epochs=1))
    learning = work.to_learn(some) / took
    notes.add("pairs_a_second_learning_first_look", round(learning, 1))
    expected = tune.EPOCHS * work.to_learn(learn) / learning / 3600
    notes.add("hours_of_learning_expected", round(expected, 2))
    if expected > HOURS:
        notes.add("whole_model", "not tried, because it would take too long")
        return

    model = entail.torch_model(home)
    examples = [work.example(one) for one in learn]
    took = seconds(lambda: tune.tune_fold(model, encode, examples, work.schemes, seed=1))
    learning = tune.EPOCHS * work.to_learn(learn) / took
    notes.add("learning_seconds", round(took))
    notes.add("pairs_a_second_learning", round(learning, 1))
    with tempfile.TemporaryDirectory() as made:
        export = seconds(lambda: tune.export_int8(model, home, Path(made)))
        notes.add("export_after_learning_seconds", round(export))
        look = partial(find, chance=entail.open_model(Path(made)))
        took = seconds(lambda: [look(work.schemes[a.question_id], a.text) for a in own])
    small = work.to_mark(own) / took
    notes.add("looking_seconds", round(took))
    notes.add("pairs_a_second_in_8_bits", round(small, 1))

    hours = {}
    for name, (others, mine) in work.splits.items():
        parts = (
            tune.EPOCHS * work.to_learn(others) / learning,
            work.to_mark(marks.sample(mine)) / whole,
            export,
            work.to_mark(mine) / small,
        )
        hours[name] = round(sum(parts) / 3600, 2)
    notes.add("expected_hours_by_fold", hours)
    notes.add("expected_hours_for_all_seeds", round(len(tune.SEEDS) * sum(hours.values()), 1))
    notes.add(
        "expected_hours_untuned_in_batches", round(work.to_mark(work.answers) / whole / 3600, 2)
    )
    notes.add(
        "expected_hours_untuned_in_8_bits", round(work.to_mark(work.answers) / small / 3600, 2)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=list(entail.models()))
    parser.add_argument("out", type=Path, help="a folder for the measurements")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for weights in (entail.SMALL, entail.FULL):
        entail.check(args.model, weights)
    work, home = Work(), entail.folder(args.model)
    notes = Notes(
        args.out / "trial.json",
        model=args.model,
        commit=marks.commit(),
        run=os.environ.get("GITHUB_RUN_ID"),
        attempt=os.environ.get("GITHUB_RUN_ATTEMPT"),
        machine=marks.machine(),
        libraries=marks.libraries(tune.LIBRARIES),
        threads=entail.THREADS,
    )
    notes.add("pairs_to_mark", work.to_mark(work.answers))
    notes.add("pairs_to_learn_by_fold", {f: work.to_learn(s[0]) for f, s in work.splits.items()})
    compare_files(notes, work, home, args.out)
    notes.add("padding_moves_a_value_by", padding(work, home))
    one_model(notes, work, home)
    notes.add("finished", True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
