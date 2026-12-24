"""Compare the scorers with the grades that people gave, in an order that was fixed beforehand.

    uv run python -m saidheard.results some-folder

This is run once, and it refuses to start before all marks and all labels are there. An interval
always stands before the figure it belongs to, and the checks right after the main figures. What a
model has to reach stands at the end. Whether one has reached it is not said.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy
from numpy.typing import NDArray

from saidheard import data, marks, pairs, tune
from saidheard.pairs import Key, Label
from saidheard.scheme import Scheme, combine
from saidheard.stats import rank_agreement, spearman, weighted_kappa

SIMPLE = ("length", "overlap")
TUNED = {tune.TUNED: tune.START}
"""Each tuned model that the goal is for, and the untuned one that it comes from."""
SCORERS = (
    *marks.SCORERS,
    *marks.COMPARISONS,
    tune.EXPORTED,
    *(f"{tune.TUNED}-s{seed}" for seed in tune.SEEDS),
    tune.TUNED,
)
"""All that have to be there."""

MORE = 0.10
"""How much higher the rank agreement has to be than that of each simple scorer."""
SHARE = 0.80
"""How many of its "covered" marks both readers have to accept."""
LABELLED = pairs.ENOUGH
"""How many "covered" marks need labels before a share is given."""
KAPPA = 0.6
"""Below this agreement between the readers, their labels are too weak to use."""
LEVELS = (0.95, 0.983)
RESAMPLES = 10_000
SEED = 20261223

READERS = "two AI readers from the same maker"
LIMIT = (
    "Limit: a tuned model's cut-offs can depend indirectly on the grades of the answers that they "
    "are used for."
)

Array = NDArray[numpy.float64]
Values = Mapping[str, Sequence[float]]
"""For every question, one value for each of its answers, in the order of the answers' IDs."""


class ResultsError(Exception):
    """The files are not the listed ones, or don't fit together."""


# Resampling


def resampled(
    scorers: Mapping[str, Values], grades: Values, units: Sequence[Sequence[str]], times: int
) -> dict[str, Array]:
    """The rank agreement of every scorer in the same resamples.

    A resample draws units with replacement and then, afresh for each of these draws, answers
    within its questions. All scorers get the same draws, so their differences can be compared.
    """
    chance = numpy.random.default_rng(SEED)
    drawn = chance.integers(len(units), size=(times, len(units)))
    sums = {name: numpy.zeros(times) for name in scorers}
    for place, unit in enumerate(units):
        rows = numpy.nonzero(drawn == place)[0]
        for question in unit:
            size = len(grades[question])
            counts = chance.multinomial(size, numpy.full(size, 1 / size), size=len(rows))
            people = _centred_ranks(counts, grades[question])
            for name, values in scorers.items():
                own = _centred_ranks(counts, values[question])
                both = (counts * own * people).sum(1)
                spread = (counts * own**2).sum(1) * (counts * people**2).sum(1)
                same = numpy.zeros(len(rows))
                numpy.divide(both, numpy.sqrt(spread), out=same, where=spread > 0)
                numpy.add.at(sums[name], rows, same / len(unit))
    return {name: total / len(units) for name, total in sums.items()}


def _centred_ranks(counts: NDArray[numpy.int64], values: Sequence[float]) -> Array:
    """Each answer's rank in each resample, minus the mean rank. Equal values share a rank."""
    levels, level = numpy.unique(numpy.asarray(values, dtype=float), return_inverse=True)
    held = counts @ numpy.eye(len(levels))[level]
    ranks = held.cumsum(1) - held / 2 + 0.5
    centred: Array = ranks[:, level] - (counts.shape[1] + 1) / 2
    return centred


def resampled_share(units: Sequence[Sequence[Sequence[bool]]], times: int) -> Array:
    """The share of yes in resamples of units and then of the answers to each of their questions."""
    chance = numpy.random.default_rng(SEED)
    drawn = chance.integers(len(units), size=(times, len(units)))
    yes, every = numpy.zeros(times), numpy.zeros(times)
    for place, unit in enumerate(units):
        rows = numpy.nonzero(drawn == place)[0]
        for said in unit:
            found = chance.binomial(len(said), sum(said) / len(said), size=len(rows))
            numpy.add.at(yes, rows, found)
            numpy.add.at(every, rows, len(said))
    share: Array = yes / every
    return share


def interval(samples: Array, level: float) -> str:
    low, high = numpy.quantile(samples, [(1 - level) / 2, (1 + level) / 2])
    return f"[{low:.3f}, {high:.3f}]"


def both_intervals(samples: Array) -> str:
    """The one that decides, and the wider one."""
    return "  ".join(interval(samples, level) for level in LEVELS)


# What is compared


@dataclass(frozen=True)
class Scorer:
    """A scorer's saved marks."""

    name: str
    made: Mapping[str, Any]
    """All that the file says about where the marks come from."""
    cutoffs: Mapping[str, float]
    """By fold. Empty if it has none."""
    marks: Mapping[str, float]
    """By answer. The number of words for length."""
    chances: Mapping[str, Mapping[str, float]]
    """By answer and point, before the cut-off. Empty for length."""
    covered: Mapping[Key, bool]
    """For every point of every answer. Empty for length."""


def read_scorer(
    folder: Path, name: str, answers: Sequence[data.Answer], schemes: Mapping[str, Scheme]
) -> Scorer:
    saved = marks.read_listed(folder, name, answers, schemes)
    entries, cutoffs = saved.pop("answers"), saved.pop("cutoffs", {})
    with_points = [one for one in entries if "points" in one]
    return Scorer(
        name,
        saved,
        cutoffs,
        {one["answer_id"]: one.get("mark", one.get("words")) for one in entries},
        {
            one["answer_id"]: {point["point_id"]: point["p"] for point in one["points"]}
            for one in with_points
        },
        pairs.covered_marks({"answers": with_points}),
    )


def read_all(
    folder: Path, answers: Sequence[data.Answer], schemes: Mapping[str, Scheme]
) -> list[Scorer]:
    """The marks of every scorer. Refuses if one is missing or they weren't made alike."""
    missing = [name for name in SCORERS if name not in marks.listed()]
    if missing:
        raise ResultsError(f"no marks yet for {', '.join(missing)}")
    scorers = [read_scorer(folder, name, answers, schemes) for name in SCORERS]
    marks.check_setup(one.made for one in scorers)
    return scorers


@dataclass(frozen=True, slots=True)
class Check:
    """A second look at a tuned model, because of the limit of its cut-offs."""

    label: str
    model: str
    """Under this name, the model's marks for the check are in the comparison's values."""
    simple: tuple[str, ...]
    """The same for the simple scorers that they are compared with."""
    cutoffs: Mapping[str, float] | None


class Comparison:
    """All scorers and the grades, with every figure from the same resamples."""

    def __init__(
        self,
        scorers: Sequence[Scorer],
        answers: Sequence[data.Answer],
        schemes: Mapping[str, Scheme],
        labels: Sequence[Label],
        first: Collection[Key],
        times: int = RESAMPLES,
    ) -> None:
        """`first` are the pairs that were drawn before any scorer existed."""
        self.scorers = {one.name: one for one in scorers}
        self.answers = sorted(answers, key=lambda one: (one.question_id, one.id))
        self.schemes, self.labels, self.times = schemes, labels, times
        self.fold_of = {name: str(fold) for fold, some in data.folds().items() for name in some}
        for name in (*SIMPLE, *pairs.MODELS):
            if self.scorers[name].made["comparison_only"]:
                raise ResultsError(f"{name} is listed as a comparison only")
        self.labels_of = {name: self._labels_of(name, first) for name in pairs.MODELS}
        self.grades = self._by_question(lambda answer: answer.grade)
        self.values = {one.name: self._own(one) for one in scorers}
        self.checks = {name: self._checks(name, start) for name, start in TUNED.items()}
        self.samples = resampled(self.values, self.grades, data.units("dev"), times)

    def _labels_of(self, name: str, first: Collection[Key]) -> list[Label]:
        """The first pairs and those that were drawn for this model. Others don't count for it."""
        own = {*first, *pairs.drawn_for(self.scorers[name].covered, first)}
        labels = [one for one in self.labels if one.pair.key in own]
        if len(labels) != len(own):
            raise ResultsError(f"{name}: {len(own) - len(labels)} pairs have no label")
        return labels

    def _by_question(self, value: Callable[[data.Answer], float]) -> Values:
        found: dict[str, list[float]] = {}
        for answer in self.answers:
            found.setdefault(answer.question_id, []).append(value(answer))
        return found

    def _own(self, scorer: Scorer) -> Values:
        return self._by_question(lambda answer: scorer.marks[answer.id])

    def _soft(self, scorer: Scorer) -> Values:
        """The points' values summed without turning them into yes or no."""
        return self._by_question(
            lambda answer: combine(
                self.schemes[answer.question_id], dict(scorer.chances[answer.id])
            )
        )

    def _at(self, scorer: Scorer, cutoffs: Mapping[str, float]) -> Values:
        def mark(answer: data.Answer) -> float:
            cutoff = cutoffs[self.fold_of[answer.question_id]]
            chances = scorer.chances[answer.id].items()
            covered = {point: float(p >= cutoff) for point, p in chances}
            return combine(self.schemes[answer.question_id], covered)

        return self._by_question(mark)

    def _checks(self, name: str, start: str) -> list[Check]:
        """Adds the marks that the checks need, and says where they are."""
        model, own = self.scorers[name], self.scorers[name].cutoffs
        soft, soft_overlap = f"{name} without a cut-off", "overlap without a cut-off"
        self.values[soft] = self._soft(model)
        self.values[soft_overlap] = self._soft(self.scorers["overlap"])
        checks = [Check("without a cut-off", soft, ("length", soft_overlap), None)]
        low, high = min(own.values()), max(own.values())
        for label, cutoffs in {
            f"at the cut-offs of {start}": self.scorers[start].cutoffs,
            f"at its lowest cut-off, {low:.2f}": dict.fromkeys(own, low),
            f"at its highest cut-off, {high:.2f}": dict.fromkeys(own, high),
        }.items():
            self.values[f"{name} {label}"] = self._at(model, cutoffs)
            checks.append(Check(label, f"{name} {label}", SIMPLE, cutoffs))
        return checks

    # Figures, each with its interval in front

    def more(self, one: str, other: str) -> str:
        """How much higher the rank agreement of one is than that of the other."""
        samples = self.samples[one] - self.samples[other]
        point = self.agreement(one) - self.agreement(other)
        return f"{both_intervals(samples)}  {point:.3f}"

    def agreement(self, name: str) -> float:
        return rank_agreement(self.values[name], self.grades, data.units("dev"))

    def accepted(self, name: str, cutoffs: Mapping[str, float]) -> tuple[int, str]:
        """How many of its labelled "covered" marks the readers accept, and how many there are."""
        chances = self.scorers[name].chances
        covered = [
            one
            for one in self.labels_of[name]
            if chances[one.pair.answer_id][one.pair.point_id]
            >= cutoffs[self.fold_of[one.pair.question_id]]
        ]
        agreed = [one for one in covered if one.one == one.two]
        text = f"{self._share(covered)}, or where the readers agree {self._share(agreed)}"
        return len(covered), text

    def _share(self, some: Sequence[Label]) -> str:
        if not some:
            return "no labelled mark"
        units: dict[str, dict[str, list[bool]]] = {}
        for one in some:
            questions = units.setdefault(data.unit_of(one.pair.question_id), {})
            questions.setdefault(one.pair.question_id, []).append(one.accepted)
        samples = resampled_share([list(unit.values()) for unit in units.values()], self.times)
        yes = sum(one.accepted for one in some)
        return f"{both_intervals(samples)}  {yes / len(some):.3f} ({yes} of {len(some)})"


# The text


def report(comparison: Comparison) -> str:
    lines = [
        f"{len(comparison.answers)} answers, {len(data.units('dev'))} units of ranked questions, "
        f"{comparison.times} resamples.",
        *_machines(comparison),
        f"In parts 1 and 2, the {LEVELS[0]:.0%} and the {LEVELS[1]:.1%} interval stand before each "
        "figure.",
    ]
    lines += ["", "1. Rank agreement with people: each model minus each simple scorer", LIMIT]
    for name in pairs.MODELS:
        lines += [f"{name} minus {simple}: {comparison.more(name, simple)}" for simple in SIMPLE]
    for name, checks in comparison.checks.items():
        lines += ["", f"Checks for {name}"]
        lines += [
            f"{check.label}, minus {simple}: {comparison.more(check.model, simple)}"
            for check in checks
            for simple in check.simple
        ]
        lines += ["", "What tuning changes"]
        lines += [
            f"{name} minus {start}: {comparison.more(name, start)}"
            for start in (TUNED[name], tune.EXPORTED)
        ]
    lines += ["", f'2. "Covered" marks that {READERS} both accept', LIMIT, *_accepted(comparison)]
    lines += ["", f"3. How far {READERS} agree", *_readers(comparison)]
    lines += ["", "4. All scorers, by question", LIMIT, *_table(comparison)]
    lines += ["", "5. What a model has to reach", *_goal()]
    return "\n".join(lines) + "\n"


def _machines(comparison: Comparison) -> list[str]:
    """How many tuned models and other scorers each processor made. The type is the same for all."""
    tuned = [one["machine"] for one in comparison.scorers[tune.TUNED].made["fits"].values()]
    others = [one.made["machine"] for one in comparison.scorers.values() if "fits" not in one.made]
    lines = []
    for text, machines in (("Tuned models", tuned), ("Other scorers", others)):
        counts = sorted(Counter(machines).items())
        lines.append(f"{text} by machine: {', '.join(f'{n} on {name}' for name, n in counts)}.")
    return lines


def _accepted(comparison: Comparison) -> list[str]:
    lines = []
    for name in pairs.MODELS:
        count, text = comparison.accepted(name, comparison.scorers[name].cutoffs)
        if count < LABELLED:
            lines.append(
                f"{name}: no share, as only {count} of {LABELLED} labelled marks are there"
            )
            continue
        lines.append(f"{name}: {text}")
        lines += [
            f"Check, {check.label}: {comparison.accepted(name, check.cutoffs)[1]}"
            for check in comparison.checks.get(name, [])
            if check.cutoffs
        ]
    return lines


def _readers(comparison: Comparison) -> list[str]:
    one, two = ([float(getattr(x, who)) for x in comparison.labels] for who in ("one", "two"))
    same = sum(a == b for a, b in zip(one, two, strict=True))
    kappa = weighted_kappa(one, two)
    return [f"The same label for {same} of {len(one)} pairs, kappa {kappa:.3f}"]


def _table(comparison: Comparison) -> list[str]:
    questions = data.ranked("dev")
    lines = [f"Q{i} is {name}" for i, name in enumerate(questions, start=1)]
    head = [f"Q{i}" for i in range(1, len(questions) + 1)]
    lines.append(" | ".join(["scorer", *head, "95% interval and mean", "weighted kappa"]))
    grades = [grade for some in comparison.grades.values() for grade in some]
    for name, scorer in comparison.scorers.items():
        values = comparison.values[name]
        each = [f"{spearman(values[q], comparison.grades[q]):.3f}" for q in questions]
        mean = f"{interval(comparison.samples[name], 0.95)} {comparison.agreement(name):.3f}"
        flat = [value for q in comparison.grades for value in values[q]]
        kappa = f"{weighted_kappa(flat, grades):.3f}" if scorer.chances else "-"
        label = f"{name} (comparison only)" if scorer.made["comparison_only"] else name
        lines.append(" | ".join([label, *each, mean, kappa]))
    return lines


def _goal() -> list[str]:
    return [
        f"Rank agreement at least {MORE:.2f} higher than that of length and of overlap, with the "
        f"{LEVELS[0]:.0%} interval of each difference above zero.",
        f'At least {SHARE:.0%} of its "covered" marks accepted by both of {READERS}, among at '
        f"least {LABELLED} that they labelled. The share itself counts, not its interval. The "
        f"labels are too weak for this if the kappa between the readers is under {KAPPA}.",
        "For a tuned model, every check has to point the same way. If one doesn't, the result is "
        "undecided. No check can rescue a main figure that is too low.",
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m saidheard.results", description=__doc__)
    parser.add_argument("folder", type=Path, help="the saved marks")
    args = parser.parse_args(argv)
    try:
        first = {pair.key for pair in pairs.read()}
        answers, schemes = data.load("dev"), marks.dev_schemes()
        scorers, labels = read_all(args.folder, answers, schemes), pairs.read_labels()
        print(report(Comparison(scorers, answers, schemes, labels, first)), end="")
    except (data.DataError, marks.MarksError, pairs.LabelError, ResultsError) as error:
        print(f"saidheard: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
