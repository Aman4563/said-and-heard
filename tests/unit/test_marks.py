"""Saving evidence and marks, with made-up answers and a made-up model."""

import hashlib
import json
import math
import re
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from made_up import SCHEMES, commit

from saidheard import data, entail, marks
from saidheard.score import Chance, find, overlap

FOLD_OF = {name: fold for fold, names in data.folds().items() for name in names}
HEAD = {"scorer": "made-up", "commit": "abc"}

LEVELS = {"alpha": 0.2, "bravo": 0.4, "charlie": 0.6, "delta": 0.8}
"""What a made-up model says about every point if a window has this word."""
SMALL_MODEL, TYPED_TEXT, FULL_WEIGHTS = 0.01, 0.005, 0.002
"""Added to it, so that a saved value shows which model and file it came from, and what it read."""
FILES = {
    "nli-xsmall": "ef41fe8474f6070373f97fbe8362461d55108f387723280fcdb64f8015133db2",
    "nli-small": "a1da6815c8da542d16381c7d84892d409b4b6604d655bb3054ecb15dd8714e6e",
}
"""The SHA-256 of each model's published 8-bit file."""


def answers() -> list[data.Answer]:
    """Four answers to each question: one for each level, saying from none to all of its points.

    The grades fit a cut-off of 0.3 in folds 1 to 3, and one of 0.7 in folds 4 to 6.
    """
    made = []
    for name, scheme in SCHEMES.items():
        statements = [point.statement for point in scheme.points()]
        for i, (word, level) in enumerate(LEVELS.items()):
            said = statements[: len(statements) * i // 3]
            text = " ".join([f"{word.title()}, let me think: cwnd>=2.", *said])
            grade = float(level > (0.3 if FOLD_OF[name] <= 3 else 0.7))
            made.append(
                data.Answer(hashlib.sha256(f"{name}{i}".encode()).hexdigest(), name, text, grade)
            )
    return made


def made_up_model(name: str, weights: str = entail.SMALL) -> Chance:
    added = {"nli-xsmall": 0.0, "nli-small": SMALL_MODEL}[name]
    added += FULL_WEIGHTS if weights == entail.FULL else 0

    def chance(window: str, statement: str) -> float:
        typed = TYPED_TEXT if window != window.lower() else 0
        levels = [level for word, level in LEVELS.items() if word in window.lower()]
        return max(levels) + added + typed if levels else 0.0

    return chance


def ready() -> Callable[[], marks.Look]:
    return lambda: partial(find, chance=overlap)


@pytest.fixture
def root(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The repository of its own that all tests use, with the answers of this file."""
    monkeypatch.setattr(data, "load", lambda side: answers())
    return root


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


def use_made_up_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """They need none of the large libraries, which are not installed everywhere."""
    monkeypatch.setattr(entail, "load", made_up_model)
    monkeypatch.setitem(marks.LIBRARIES, entail.FULL, marks.LIBRARIES[entail.SMALL])


def run_all(monkeypatch: pytest.MonkeyPatch) -> None:
    use_made_up_models(monkeypatch)
    assert marks.main(["evidence", "overlap"]) == 0
    for name in entail.models():
        assert marks.main(["evidence", name]) == 0
        assert marks.main(["evidence", f"{name}-typed"]) == 0
        assert marks.main(["evidence", name, "--full"]) == 0


def read_marks(folder: Path, name: str) -> dict[str, Any]:
    saved: dict[str, Any] = json.loads((folder / f"{name}.json").read_text())
    return saved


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
        assert {**entry, "sha256": None} == {
            "sha256": None,
            **{key: value for key, value in saved.items() if key not in ("cutoffs", "answers")},
        }
        assert len(saved["answers"]) == len(answers())
        assert entry["model"] == FILES.get(name.removesuffix("-typed"))
        typed = name.endswith("-typed")
        assert (entry["comparison_only"], entry["reads"] == "the text as typed") == (typed, typed)
        assert not {"cutoffs", "answers"} & set(entry)
        assert "let me think" not in body.decode()
        assert "grade" not in body.decode()
    full = read_marks(out, "overlap")
    assert set(full["cutoffs"]) == {str(fold) for fold in data.folds()}
    assert max(entry["mark"] for entry in full["answers"]) == 1


def test_every_scorer_has_its_own_model_text_and_cut_offs(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """All that is expected here can be worked out by hand from the made-up answers.

    Folds 1 to 3 get their cut-off mostly from folds 4 to 6, so only "delta" reaches it. It is the
    other way round for folds 4 to 6, where all but "alpha" do.
    """
    run_all(monkeypatch)
    out = root / ".cache/out"
    marks.save(out, marks.gather())
    level_of = {
        one.id: level for one, level in zip(answers(), [*LEVELS.values()] * 12, strict=True)
    }
    for name, added in {
        "nli-xsmall": 0.0,
        "nli-small": SMALL_MODEL,
        "nli-xsmall-typed": TYPED_TEXT,
        "nli-small-typed": SMALL_MODEL + TYPED_TEXT,
    }.items():
        saved = read_marks(out, name)
        for fold, cutoff in saved["cutoffs"].items():
            low = 0.6 if int(fold) <= 3 else 0.2
            assert low + added < cutoff <= low + 0.2 + added
        for entry in saved["answers"]:
            level = level_of[entry["answer_id"]]
            covered = level > (0.7 if FOLD_OF[entry["question_id"]] <= 3 else 0.3)
            found = {(point["p"], point["covered"]) for point in entry["points"]}
            assert found == {(round(level + added, 6), covered)}
            assert entry["mark"] == covered


def test_length_counts_the_words_that_scorers_read(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_all(monkeypatch)
    marks.save(root / ".cache/out", marks.gather())
    counts = {
        one["answer_id"]: one["words"]
        for one in read_marks(root / ".cache/out", "length")["answers"]
    }
    # "Alpha, let me think: cwnd>=2." has 5 parts, but it reads "alpha let me think cwnd greater
    # than or equal to two".
    assert {counts[one.id] for one in answers()[::4]} == {11}


def test_marks_record_the_evidence_and_the_machine(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    printed = capsys.readouterr().out
    seal = marks.save(root / ".cache/out", marks.gather())
    for name, entry in seal.items():
        path = marks.evidence_path(name)
        made = None if name == "length" else hashlib.sha256(path.read_bytes()).hexdigest()
        assert entry["evidence"] == made
        assert made is None or f"{path.name}  {made}\n" in printed
        assert entry["machine"] == marks.machine() != ""
        uses = [] if entry["model"] is None else ["numpy", "onnxruntime", "tokenizers"]
        assert list(entry["libraries"]) == ["python", *uses]
        assert all(re.match(r"\d+\.", version) for version in entry["libraries"].values())


def test_an_answer_that_is_there_twice_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    path = marks.evidence_path("nli-small")
    path.write_text(path.read_text() + path.read_text().splitlines()[-1] + "\n")
    assert marks.main(["save", str(root / ".cache/out")]) == 1
    assert "twice" in capsys.readouterr().err


@pytest.mark.parametrize("command", [["save", "some-folder"], ["compare", "nli-xsmall"]])
@pytest.mark.parametrize(
    "changed",
    [
        {"model": "0" * 64},
        {"reads": "the text as typed"},
        {"schemes": "0" * 64},
        {"data": {}},
        {"scorer": "nli-small"},
        {"comparison_only": True},
    ],
)
def test_evidence_with_another_origin_is_refused(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    changed: dict[str, Any],
    command: list[str],
) -> None:
    monkeypatch.chdir(root)
    run_all(monkeypatch)
    path = marks.evidence_path("nli-xsmall-full" if command[0] == "compare" else "nli-xsmall")
    head, rows = path.read_text().split("\n", 1)
    path.write_text(json.dumps({**json.loads(head), **changed}) + "\n" + rows)
    capsys.readouterr()
    assert marks.main(command) == 1
    captured = capsys.readouterr()
    assert "made from other" in captured.err
    assert captured.out == ""
    assert not (root / "some-folder").exists()
    assert not (root / marks.SEAL).exists()


def test_evidence_from_an_earlier_commit_needs_the_same_code(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    first = marks.commit()
    (root / "README.md").write_text("More text.")
    second = commit(root)
    seal = marks.save(root / ".cache/out", marks.gather())
    assert {entry["marked_by"] for entry in seal.values()} == {second}
    assert {name: entry["commit"] for name, entry in seal.items()} == {
        name: second if name == "length" else first for name in seal
    }
    sealed = (root / marks.SEAL).read_text()
    for name in ("src/saidheard/words.py", "schemes/another.yaml", "src/saidheard/models.lock"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("changed")
        commit(root)
        for command in (["save", str(root / ".cache/out")], ["compare", "nli-xsmall"]):
            assert marks.main(command) == 1
            assert f"{name} has changed since" in capsys.readouterr().err
        (root / name).unlink()
        commit(root)
    assert (root / marks.SEAL).read_text() == sealed
    assert marks.main(["save", str(root / ".cache/out")]) == 0


def edit_head(name: str, **new: object) -> None:
    path = marks.evidence_path(name)
    head, rows = path.read_text().split("\n", 1)
    path.write_text(json.dumps({**json.loads(head), **new}) + "\n" + rows)


def test_marks_from_two_types_of_machine_do_not_mix(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Another processor in the same type of machine is fine, and the marks name it."""
    run_all(monkeypatch)
    out = root / ".cache/out"
    kind = marks.machine().split(",")[0]
    edit_head("nli-small", machine=f"{kind}, Another processor")
    seal = marks.save(out, marks.gather())
    assert seal["nli-small"]["machine"] == f"{kind}, Another processor"
    assert seal["nli-xsmall"]["machine"] == marks.machine()
    commit(root)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    edit_head("nli-small", machine="Another system, Another processor")
    assert marks.main(["save", str(out)]) == 1
    assert f"different types of machine: Another system, {kind}" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_marks_from_two_versions_of_a_library_do_not_mix(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    edit_head("overlap", libraries={"python": "3.0.0"})
    assert marks.main(["save", str(root / ".cache/out")]) == 1
    assert "different versions of a library" in capsys.readouterr().err


def new_head(**new: object) -> Callable[[str], str]:
    def change(text: str) -> str:
        head, rows = text.split("\n", 1)
        return json.dumps({**json.loads(head), **new}) + "\n" + rows

    return change


def new_row(change: Callable[[dict[str, Any]], object]) -> Callable[[str], str]:
    """Changes the last row of evidence."""

    def changed(text: str) -> str:
        lines = text.splitlines()
        row = json.loads(lines[-1])
        change(row)
        return "\n".join([*lines[:-1], json.dumps(row)]) + "\n"

    return changed


def moved(text: str) -> str:
    """Gives the last answer the question of the first, with points that fit this question."""
    lines = text.splitlines()
    first, last = json.loads(lines[1]), json.loads(lines[-1])
    assert first["question_id"] != last["question_id"]
    return "\n".join([*lines[:-1], json.dumps({**first, "answer_id": last["answer_id"]})]) + "\n"


def one_more(text: str) -> str:
    """Adds an answer that nobody gave, with points that fit its question."""
    row = json.loads(text.splitlines()[-1])
    return text + json.dumps({**row, "answer_id": "0" * 64}) + "\n"


ODD = "doesn't fit its answer or scheme"
DAMAGE: dict[str, tuple[Callable[[str], str], str]] = {
    "no header": (lambda text: "not json\n" + text.split("\n", 1)[1], "is damaged"),
    "a list as header": (lambda text: "[]\n" + text.split("\n", 1)[1], "made from other"),
    "a line that ends early": (lambda text: text[:-40] + "\n", "is damaged"),
    "a line without what was found": (lambda text: text + '{"answer_id": "a"}\n', "is damaged"),
    "a branch as commit": (new_head(commit="HEAD"), "doesn't name its commit in full"),
    "a short commit": (new_head(commit="abc1234"), "doesn't name its commit in full"),
    "no commit": (new_head(commit=None), "doesn't name its commit in full"),
    "an option as commit": (new_head(commit="--output=x"), "doesn't name its commit in full"),
    "no machine": (new_head(machine=None), "doesn't name its machine"),
    "no processor": (new_head(machine="Linux aarch64"), "doesn't name its machine"),
    "no libraries": (new_head(libraries=None), "is damaged"),
    "one library missing": (new_head(libraries={"python": "3"}), "doesn't name its libraries"),
    "cut off within a row": (lambda text: text[:-40], "1 answers are missing"),
    "cut off between rows": (
        lambda text: "\n".join(text.splitlines()[:-3]) + "\n",
        "3 answers are missing",
    ),
    "a row twice": (lambda text: text + text.splitlines()[-1] + "\n", "has an answer twice"),
    "a point twice": (new_row(lambda row: row["found"].append(row["found"][-1])), ODD),
    "every point twice": (new_row(lambda row: row["found"].extend(row["found"])), ODD),
    "a point missing": (new_row(lambda row: row["found"].pop()), ODD),
    "no points": (new_row(lambda row: row["found"].clear()), ODD),
    "two points swapped": (new_row(lambda row: row["found"].reverse()), ODD),
    "a point of another scheme": (new_row(lambda row: row["found"][0].update(point_id="x")), ODD),
    "another question": (new_row(lambda row: row.update(question_id="bridge-table")), ODD),
    "an unknown question": (new_row(lambda row: row.update(question_id="x")), ODD),
    "another question with its points": (moved, ODD),
    "an answer too many": (one_more, ODD),
    "a value above 1": (new_row(lambda row: row["found"][0].update(p=1.5)), ODD),
    "a value that is no number": (new_row(lambda row: row["found"][0].update(p=math.nan)), ODD),
    "a value in words": (new_row(lambda row: row["found"][0].update(p="0.5")), "is damaged"),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_damaged_evidence_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    """With a clear sentence. It never crashes, and never goes on with fewer answers or points."""
    monkeypatch.chdir(root)
    run_all(monkeypatch)
    change, message = DAMAGE[damage]
    path = marks.evidence_path("nli-small")
    path.write_text(change(path.read_text()))
    assert marks.main(["save", str(root / ".cache/out")]) == 1
    said = capsys.readouterr().err
    assert said.startswith("saidheard: ")
    assert "nli-small" in said
    assert message in said
    assert "emove it" not in said.replace(marks.KEEP, "")
    assert {one.name for one in root.iterdir()} == {
        ".cache",
        ".git",
        ".gitignore",
        "eval",
        "schemes",
    }


def test_evidence_behind_saved_marks_is_not_to_be_removed(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """New code refuses it. It is still the only thing from which those marks can be repeated."""
    run_all(monkeypatch)
    (root / "README.md").write_text("More text.")
    commit(root)
    assert marks.main(["evidence", "nli-small"]) == 1
    assert "If saved marks came from it, keep it" in capsys.readouterr().err


def test_evidence_names_the_run_that_made_it(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for number, attempt, name in ((None, None, None), ("12", "3", "12/3")):
        for variable, value in (("GITHUB_RUN_ID", number), ("GITHUB_RUN_ATTEMPT", attempt)):
            if value is None:
                monkeypatch.delenv(variable, raising=False)
            else:
                monkeypatch.setenv(variable, value)
        assert marks.origin("overlap", entail.SMALL, "")["run"] == name


def test_all_that_decides_the_evidence_is_watched() -> None:
    """Every module that marks.py loads. Only the agreement figures come after the evidence."""
    code = "import sys, saidheard.marks; print(*(m for m in sys.modules if 'saidheard.' in m))"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True, timeout=60)
    loaded = {f"src/{name.replace('.', '/')}.py" for name in done.stdout.decode().split()}
    assert "src/saidheard/words.py" in loaded
    assert loaded - set(marks.DECIDES) == {"src/saidheard/stats.py"}
    assert all((data.ROOT / name).exists() for name in marks.DECIDES)


def test_evidence_that_names_an_unknown_commit_is_refused(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    edit_head("overlap", commit="0" * 40)
    assert marks.main(["save", str(root / ".cache/out")]) == 1
    assert "a commit that is not here" in capsys.readouterr().err


def test_marks_can_go_to_any_folder(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also to one inside the repository that git doesn't ignore."""
    run_all(monkeypatch)
    monkeypatch.chdir(root)
    assert marks.main(["save", "some-folder"]) == 0
    assert len(list((root / "some-folder").iterdir())) == 6


def test_a_refused_save_leaves_the_old_marks_alone(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    out = root / ".cache/out"
    marks.save(out, marks.gather())
    commit(root)
    before = {path.name: path.read_bytes() for path in out.iterdir()}
    marks.evidence_path("nli-small-typed").write_text("")
    (root / "README.md").write_text("More text.")
    commit(root)
    assert marks.main(["save", str(out)]) == 1
    assert "nli-small-typed: no evidence yet" in capsys.readouterr().err
    assert {path.name: path.read_bytes() for path in out.iterdir()} == before


def test_the_documented_folder_is_ignored_by_git() -> None:
    """So that saving marks doesn't count as a change, and nobody commits them by accident."""
    method = (data.ROOT / "docs/method.md").read_text(encoding="utf-8")
    folders = re.findall(r"saidheard\.(?:marks|tune) save (\S+)", method)
    assert len(folders) == 2
    for folder in folders:
        command = ["git", "-C", str(data.ROOT), "check-ignore", "-q", f"{folder}/length.json"]
        assert subprocess.run(command, timeout=60).returncode == 0


def test_evidence_says_what_was_read_with_the_full_weights_too(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_made_up_models(monkeypatch)
    for name, typed in (("nli-small", False), ("nli-small-typed", True)):
        assert marks.main(["evidence", name, "--full"]) == 0
        path = marks.evidence_path(f"{name}-full")
        head = json.loads(path.read_text().splitlines()[0])
        assert head["scorer"] == f"{name}-full"
        assert (head["comparison_only"], head["reads"] == "the text as typed") == (typed, typed)
        found = [point.p for one in marks.read(path) for point in one.found]
        added = SMALL_MODEL + FULL_WEIGHTS + (TYPED_TEXT if typed else 0)
        assert set(found) == {round(level + added, 6) for level in LEVELS.values()}


def test_the_two_files_of_a_model_are_compared(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run_all(monkeypatch)
    every = sum(4 * len(scheme.points()) for scheme in SCHEMES.values())
    assert marks.same_points("nli-xsmall") == (every, every)
    path = marks.evidence_path("nli-xsmall-full")
    path.unlink()
    with pytest.raises(marks.MarksError, match="no evidence yet"):
        marks.same_points("nli-xsmall")
    monkeypatch.setattr(entail, "load", lambda name, weights: lambda window, statement: 0.0)
    marks.main(["evidence", "nli-xsmall", "--full"])
    same, count = marks.same_points("nli-xsmall")
    assert same < count == every


def test_uncommitted_changes_are_refused(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "new.py").write_text("")
    assert marks.main(["evidence", "overlap"]) == 1
    assert "commit" in capsys.readouterr().err
    assert not marks.evidence_path("overlap").exists()


def test_a_library_that_is_missing_is_named(
    root: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(marks.LIBRARIES, entail.FULL, ("not-a-library",))
    assert marks.main(["evidence", "nli-xsmall", "--full"]) == 1
    assert "not-a-library is not installed" in capsys.readouterr().err


def test_all_models_or_one_can_be_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[tuple[str, str]] = []
    monkeypatch.setattr(entail, "fetch", lambda name, weights: fetched.append((name, weights)))
    assert marks.main(["fetch"]) == 0
    assert fetched == [("nli-xsmall", entail.SMALL), ("nli-small", entail.SMALL)]
    fetched.clear()
    assert marks.main(["fetch", "nli-small", "--full"]) == 0
    assert fetched == [("nli-small", entail.SMALL), ("nli-small", entail.FULL)]
    with pytest.raises(SystemExit):
        marks.main(["fetch", "another-model"])


def test_overlap_has_no_full_weights() -> None:
    with pytest.raises(SystemExit):
        marks.main(["evidence", "overlap", "--full"])


def test_the_sample_is_even_and_fixed() -> None:
    many = [data.Answer(f"{i:03}", name, "", i % 2) for name in ("a", "b") for i in range(50)]
    chosen = marks.sample(many)
    assert [one.id for one in chosen if one.question_id == "a"] == [f"{i:03}" for i in range(20)]
    assert len(chosen) == 2 * marks.SAMPLE
