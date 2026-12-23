"""Shared fixtures."""

import pytest

from saidheard import data


@pytest.fixture(scope="session")
def saf() -> None:
    """The real graded answers, downloaded if they are not here yet."""
    data.fetch()
