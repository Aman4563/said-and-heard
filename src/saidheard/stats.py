"""Agreement between marks and the grades that people gave."""

from collections.abc import Callable, Mapping, Sequence
from statistics import fmean


def spearman(one: Sequence[float], other: Sequence[float]) -> float:
    """Rank correlation, with tied values sharing a rank. 0 if either side is constant."""
    a, b = _ranks(one), _ranks(other)
    mean_a, mean_b = fmean(a), fmean(b)
    both = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    spread = sum((x - mean_a) ** 2 for x in a) * sum((y - mean_b) ** 2 for y in b)
    return both / spread**0.5 if spread else 0.0


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for place in order[start : end + 1]:
            ranks[place] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def weighted_kappa(one: Sequence[float], other: Sequence[float]) -> float:
    """Cohen's kappa with squared differences as weights. 0 if neither side varies and they agree.

    The weights come from the values themselves. Marks and grades lie on different steps between 0
    and 1, and this way neither has to be rounded to the other's.
    """
    mean_a, mean_b = fmean(one), fmean(other)
    seen = fmean((x - y) ** 2 for x, y in zip(one, other, strict=True))
    chance = fmean((x - mean_a) ** 2 for x in one) + fmean((y - mean_b) ** 2 for y in other)
    chance += (mean_a - mean_b) ** 2
    return 1 - seen / chance if chance else 0.0


def rank_agreement(
    values: Mapping[str, Sequence[float]],
    grades: Mapping[str, Sequence[float]],
    units: Sequence[Sequence[str]],
) -> float:
    """Spearman within each question, averaged within each unit and then over the units."""
    return fmean(fmean(spearman(values[q], grades[q]) for q in unit) for unit in units)


def _unit_agreement(
    values: Mapping[str, Sequence[float]],
    grades: Mapping[str, Sequence[float]],
    unit: Sequence[str],
    draw: "Callable[[int], Sequence[int]] | None",
) -> float:
    """Mean Spearman over a unit's questions. `draw` resamples answer positions when it is given."""
    scores = []
    for question in unit:
        rows = range(len(values[question]))
        taken = draw(len(values[question])) if draw else rows
        scores.append(
            spearman([values[question][i] for i in taken], [grades[question][i] for i in taken])
        )
    return fmean(scores)


def rank_agreement_interval(
    values: Mapping[str, Sequence[float]],
    grades: Mapping[str, Sequence[float]],
    units: Sequence[Sequence[str]],
    *,
    reps: int = 10_000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """The point estimate and a two-level bootstrap interval for rank agreement.

    Each resample draws units with replacement, then answers within each chosen question with
    replacement, as the plan asks. Returns (low, point, high); the point estimate is not resampled.
    """
    import random

    point = rank_agreement(values, grades, units)
    rng = random.Random(seed)  # noqa: S311  statistical resampling, not security
    spread = []
    for _ in range(reps):
        chosen = [units[rng.randrange(len(units))] for _ in units]
        draw = lambda size: [rng.randrange(size) for _ in range(size)]  # noqa: E731
        spread.append(fmean(_unit_agreement(values, grades, unit, draw) for unit in chosen))
    spread.sort()
    tail = (1 - level) / 2
    low = spread[max(0, round(tail * reps) - 1)]
    high = spread[min(reps - 1, round((1 - tail) * reps) - 1)]
    return low, point, high
