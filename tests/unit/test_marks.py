"""Saving evidence and marks, with made-up answers and a made-up model."""

import hashlib
import json
import subprocess
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from saidheard import data, entail, marks
from saidheard.scheme import load_scheme
from saidheard.score import find, overlap

SCHEMES = {name: load_scheme(name) for name in data.question_ids("dev")}
HEAD = {"scorer": "made-up", "commit": "abc"}


def answers() -> list[data.Answer]:
    """For each question, 4 answers that say from none to all of its points."""
    made = []
    for name, scheme in SCHEMES.items():
        statements = [point.statement for point in scheme.points()]
        for i in range(4):
            said = statements[: len(statements) * i // 3]
            text = " ".join(["Well, let me think.", *said])
            made.append(
                data.Answer(hashlib.sha256(f"{name}{i}".encode()).hexdigest(), name, text, i / 3)
            )
    return made


def ready() -> Callable[[], marks.Look]:
    return lambda: partial(find, chance=overlap)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository of its own, with the schemes' hashes and the made-up answers."""
    frozen = (data.ROOT / data.FROZEN).read_bytes()
    for folder in ("schemes", "eval"):
        (tmp_path / folder).mkdir()
    (tmp_path / data.FROZEN).write_bytes(frozen)
    (tmp_path / ".gitignore").write_text(".cache/\n")
    who = [
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.com",
        "-c",
        "commit.gpgsign=false",
    ]
    for args in (["init", "-q"], ["add", "-A"], [*who, "commit", "-qm", "Start"]):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, timeout=60)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    monkeypatch.setattr(data, "load", lambda side: answers())
    monkeypatch.setattr(marks, "dev_schemes", lambda: SCHEMES)
    return tmp_path


def test_a_stopped_run_goes_on_where_it_was(tmp_path: Path) -> None:
    whole, parts = tmp_path / "whole.jsonl", tmp_path / "parts.jsonl"
    assert marks.collect(whole, HEAD, answers(), SCHEMES, ready(), 60) == 0
    assert marks.collect(parts, HEAD, answers()[:7], SCHEMES, ready(), 60) == 0
    with parts.open("a") as file:
        file.write('{"answer_id": "cut o')
    assert len(list(marks.read(parts, HEAD))) == 7
    assert marks.collect(parts, HEAD, answers(), SCHEMES, ready(), 60) == 0
    assert parts.read_text() == whole.read_text()


def test_the_time_limit_stops_a_run(tmp_path: Path) -> None:
    path = tmp_path / "some.jsonl"
    count = len(answers())
    assert marks.collect(path, HEAD, answers(), SCHEMES, ready(), 0) == count
    assert marks.collect(path, HEAD, answers(), SCHEMES, ready(), 60) == 0
    assert len(list(marks.read(path, HEAD))) == count


def test_a_finished_run_loads_no_model(tmp_path: Path) -> None:
    path = tmp_path / "some.jsonl"
    marks.collect(path, HEAD, answers(), SCHEMES, ready(), 60)

    def fail() -> marks.Look:
        raise AssertionError("the model was loaded")

    assert marks.collect(path, HEAD, answers(), SCHEMES, fail, 60) == 0


def test_evidence_from_other_code_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "some.jsonl"
    marks.collect(path, HEAD, answers(), SCHEMES, ready(), 60)
    with pytest.raises(marks.MarksError, match="other code"):
        marks.collect(path, {**HEAD, "commit": "def"}, answers(), SCHEMES, ready(), 60)


def test_marks_need_every_answer(tmp_path: Path) -> None:
    path = tmp_path / "some.jsonl"
    marks.collect(path, HEAD, answers()[:-1], SCHEMES, ready(), 60)
    with pytest.raises(marks.MarksError, match="exactly"):
        marks.window_marks(list(marks.read(path)), answers(), SCHEMES)


def run_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entail, "load", lambda name, weights=entail.SMALL: overlap)
    assert marks.main(["evidence", "overlap"]) == 0
    for name in entail.models():
        assert marks.main(["evidence", name]) == 0
        assert marks.main(["evidence", f"{name}-typed"]) == 0
        assert marks.main(["evidence", name, "--full"]) == 0


def test_the_whole_run(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    out = root / ".cache/out"
    capsys.readouterr()
    assert marks.main(["save", str(out)]) == 0
    printed = capsys.readouterr().out
    seal: dict[str, Any] = json.loads((root / marks.SEAL).read_text())
    assert list(seal) == [*marks.SCORERS, "nli-xsmall-typed", "nli-small-typed"]
    assert printed.splitlines() == [f"{name}  {entry['sha256']}" for name, entry in seal.items()]
    for name, entry in seal.items():
        body = (out / f"{name}.json").read_bytes()
        assert hashlib.sha256(body).hexdigest() == entry["sha256"]
        saved = json.loads(body)
        assert saved["commit"] == entry["commit"]
        assert len(saved["answers"]) == len(answers())
        assert entry["model"] == marks.model_hash(name)
        typed = name.endswith("-typed")
        assert (entry["comparison_only"], entry["reads"] == "the text as typed") == (typed, typed)
        assert not {"cutoffs", "answers"} & set(entry)
        assert "let me think" not in body.decode()
        assert "grade" not in body.decode()
    full = json.loads((out / "overlap.json").read_text())
    assert set(full["cutoffs"]) == {str(fold) for fold in data.folds()}
    assert max(entry["mark"] for entry in full["answers"]) == 1


def test_the_two_files_of_a_model_are_compared(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    every = sum(4 * len(scheme.points()) for scheme in SCHEMES.values())
    assert marks.same_points("nli-xsmall") == (every, every)
    path = marks.evidence_path("nli-xsmall-full")
    path.unlink()
    monkeypatch.setattr(entail, "load", lambda name, weights: lambda window, statement: 0.0)
    marks.main(["evidence", "nli-xsmall", "--full"])
    same, count = marks.same_points("nli-xsmall")
    assert same < count == every


def test_uncommitted_changes_are_refused(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "new.py").write_text("")
    assert marks.main(["evidence", "overlap"]) == 1
    assert "commit" in capsys.readouterr().err
    assert not marks.evidence_path("overlap").exists()


def test_the_sample_is_even_and_fixed() -> None:
    many = [data.Answer(f"{i:03}", name, "", i % 2) for name in ("a", "b") for i in range(50)]
    chosen = marks.sample(many)
    assert [one.id for one in chosen if one.question_id == "a"] == [f"{i:03}" for i in range(20)]
    assert len(chosen) == 2 * marks.SAMPLE
