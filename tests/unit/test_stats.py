"""Agreement figures against sums worked out by hand."""

import pytest

from saidheard import data
from saidheard.stats import (
    rank_agreement,
    rank_agreement_interval,
    spearman,
    weighted_kappa,
)


def test_spearman_with_ties() -> None:
    # Ranks 1, 2.5, 2.5, 4 and 1, 2, 3, 4: covariance 4.5, sums of squares 4.5 and 5.
    assert spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(4.5 / (4.5 * 5) ** 0.5)
    assert spearman([1, 2, 3], [10, 20, 90]) == pytest.approx(1)
    assert spearman([1, 2, 3], [9, 5, 1]) == pytest.approx(-1)


def test_spearman_of_a_constant_is_zero() -> None:
    assert spearman([1, 1, 1], [1, 2, 3]) == 0


def test_weighted_kappa() -> None:
    assert weighted_kappa([0, 0.5, 1], [0, 0.5, 1]) == pytest.approx(1)
    assert weighted_kappa([0, 1], [1, 0]) == pytest.approx(-1)
    # Observed (0 + 0 + 1 + 0) / 4. By chance: 0 or 1 at one half each against 1/4 and 3/4 is 1/2.
    assert weighted_kappa([0, 1, 0, 1], [0, 1, 1, 1]) == pytest.approx(1 - 0.25 / 0.5)
    assert weighted_kappa([1, 1], [1, 1]) == 0


def test_the_two_tcp_questions_count_as_one() -> None:
    units = data.units("dev")
    assert len(units) == 9
    assert ["tcp-phases-a", "tcp-phases-b"] in units
    assert sorted(name for unit in units for name in unit) == sorted(data.ranked("dev"))


def test_rank_agreement_averages_units() -> None:
    values = {"a": [1.0, 2.0, 3.0], "b": [1.0, 2.0, 3.0], "c": [1.0, 2.0, 3.0]}
    grades = {"a": [1.0, 2.0, 3.0], "b": [3.0, 2.0, 1.0], "c": [1.0, 2.0, 3.0]}
    assert rank_agreement(values, grades, [["a", "b"], ["c"]]) == pytest.approx(0.5)


def test_a_planted_effect_has_an_interval_above_zero() -> None:
    values = {"a": [float(i) for i in range(30)], "b": [float(i) for i in range(30)]}
    grades = {"a": [float(i) for i in range(30)], "b": [float(i) for i in range(30)]}
    low, point, high = rank_agreement_interval(values, grades, [["a"], ["b"]], reps=500, seed=1)
    assert point == pytest.approx(1.0)
    assert 0 < low <= point <= high


def test_pure_noise_has_an_interval_that_includes_zero() -> None:
    import random

    rng = random.Random(7)
    values = {q: [rng.random() for _ in range(40)] for q in ("a", "b", "c")}
    grades = {q: [rng.random() for _ in range(40)] for q in ("a", "b", "c")}
    units = [["a"], ["b"], ["c"]]
    low, _point, high = rank_agreement_interval(values, grades, units, reps=800, seed=2)
    assert low < 0 < high


def test_the_interval_brackets_the_point_estimate() -> None:
    values = {"a": [1.0, 2, 3, 4, 2], "b": [5.0, 4, 3, 2, 1]}
    grades = {"a": [1.0, 2, 2, 4, 3], "b": [1.0, 2, 3, 4, 5]}
    units = [["a"], ["b"]]
    low, point, high = rank_agreement_interval(values, grades, units, reps=400, seed=3)
    assert low <= point <= high


def test_a_wider_level_is_at_least_as_wide() -> None:
    values = {"a": [float(i % 5) for i in range(40)]}
    grades = {"a": [float((i + 1) % 5) for i in range(40)]}
    narrow = rank_agreement_interval(values, grades, [["a"]], reps=600, level=0.95, seed=4)
    wide = rank_agreement_interval(values, grades, [["a"]], reps=600, level=0.983, seed=4)
    assert wide[0] <= narrow[0] and wide[2] >= narrow[2]


def test_the_interval_is_the_same_with_the_same_seed() -> None:
    values = {"a": [float(i % 7) for i in range(30)], "b": [float(i % 3) for i in range(30)]}
    grades = {"a": [float(i % 4) for i in range(30)], "b": [float(i % 5) for i in range(30)]}
    units = [["a", "b"]]
    first = rank_agreement_interval(values, grades, units, reps=300, seed=9)
    again = rank_agreement_interval(values, grades, units, reps=300, seed=9)
    assert first == again
