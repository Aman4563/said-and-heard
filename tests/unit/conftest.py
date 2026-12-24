"""Fixtures for tests of the saved evidence and marks."""

import subprocess
from pathlib import Path

import pytest
from made_up import SCHEMES, answers, commit

from saidheard import data, entail, marks

entail.THREADS = 1
"""The models in these tests are very small. More threads would only take processors from others."""


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository of its own, with the schemes' hashes and the made-up answers."""
    frozen = (data.ROOT / data.FROZEN).read_bytes()
    for folder in ("schemes", "eval"):
        (tmp_path / folder).mkdir()
    (tmp_path / data.FROZEN).write_bytes(frozen)
    (tmp_path / ".gitignore").write_text(".cache/\n")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, timeout=60)
    commit(tmp_path)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "load", lambda side: answers())
    monkeypatch.setattr(marks, "dev_schemes", lambda: SCHEMES)
    return tmp_path
