"""Agreement figures against sums worked out by hand."""

import pytest

from saidheard import data
from saidheard.stats import (
    rank_agreement,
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
    # Half a step apart counts a quarter. Observed (1/4 + 1/4) / 4. By chance, the 16 pairs of a
    # left and a right value are 6.5 apart in all: 6.5 / 16.
    assert weighted_kappa([0, 0.5, 1, 0], [0, 1, 1, 0.5]) == pytest.approx(
        1 - (0.5 / 4) / (6.5 / 16)
    )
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
