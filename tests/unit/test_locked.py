"""When the locked side opens. Uses made-up schemes in a new repository, never real answers."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from saidheard import data

USED = [*data.question_ids("dev"), *data.question_ids("locked")]


def git(root: Path, *args: str) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    quiet = ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false"]
    command = ["git", "-C", str(root), *identity, *quiet, *args]
    subprocess.run(command, check=True, capture_output=True, timeout=60)


def commit(root: Path) -> None:
    git(root, "add", "-A")
    git(root, "commit", "-qm", "Change")


def write_plan(root: Path, schemes: object) -> None:
    (root / data.PREREG).write_text(yaml.safe_dump({"schemes": schemes}))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repository in which everything needed to open the locked side is committed."""
    (tmp_path / "schemes").mkdir()
    (tmp_path / "eval").mkdir()
    frozen = {}
    for name in USED:
        body = json.dumps({"question": name}).encode()
        (tmp_path / f"schemes/{name}.json").write_bytes(body)
        frozen[name] = hashlib.sha256(body).hexdigest()
    (tmp_path / data.FROZEN).write_text(json.dumps(frozen))
    write_plan(tmp_path, frozen)
    git(tmp_path, "init", "-q")
    commit(tmp_path)
    return tmp_path


def refused(root: Path, reason: str) -> None:
    with pytest.raises(data.LockedError, match=reason):
        data._require_prereg(root)


def test_opens_when_the_plan_is_committed(root: Path) -> None:
    data._require_prereg(root)


def test_opening_reads_the_locked_side(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data, "ROOT", root)
    asked: list[str] = []
    monkeypatch.setattr(data, "_answers", lambda side: asked.append(side) or [])
    assert data.load("locked") == []
    assert asked == ["locked"]


@pytest.mark.parametrize("name", [data.PREREG, data.FROZEN, "schemes/dhcp.json"])
def test_shut_when_a_file_is_missing(root: Path, name: str) -> None:
    (root / name).unlink()
    refused(root, "not committed")
    commit(root)
    refused(root, "not committed")


def test_shut_when_the_plan_was_never_committed(root: Path) -> None:
    git(root, "rm", "-q", "--cached", data.PREREG)
    git(root, "commit", "-qm", "Untrack")
    refused(root, "not committed")
    git(root, "add", "-A")
    refused(root, "not committed")


@pytest.mark.parametrize("name", [data.PREREG, data.FROZEN, "schemes/dhcp.json"])
def test_shut_when_a_file_is_edited(root: Path, name: str) -> None:
    with (root / name).open("a") as file:
        file.write("\n")
    refused(root, "changes that are not committed")
    git(root, "add", "-A")
    refused(root, "changes that are not committed")


def test_shut_when_a_scheme_changed_after_the_freeze(root: Path) -> None:
    (root / "schemes/dhcp.json").write_text("{}")
    commit(root)
    refused(root, "dhcp.json has changed")


@pytest.mark.parametrize("schemes", [None, {}, {"dhcp": "0" * 64}])
def test_shut_when_the_plan_lacks_the_hashes(root: Path, schemes: object) -> None:
    write_plan(root, schemes)
    commit(root)
    refused(root, "doesn't hold the hashes")


def test_shut_when_a_question_has_no_frozen_scheme(root: Path) -> None:
    frozen = json.loads((root / data.FROZEN).read_text())
    del frozen["dhcp"]
    (root / data.FROZEN).write_text(json.dumps(frozen))
    write_plan(root, frozen)
    commit(root)
    refused(root, "doesn't cover")


@pytest.mark.parametrize("text", ["", "[", "just words", "- 1\n"])
def test_shut_when_the_plan_is_not_readable(root: Path, text: str) -> None:
    (root / data.PREREG).write_text(text)
    commit(root)
    refused(root, "can't be read|wrong form")


def test_shut_outside_a_repository(tmp_path: Path) -> None:
    refused(tmp_path, "not committed")


def test_a_git_variable_cannot_point_elsewhere(
    root: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GIT_DIR", str(root / ".git"))
    refused(tmp_path_factory.mktemp("elsewhere"), "not committed")
