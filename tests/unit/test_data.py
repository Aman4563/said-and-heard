"""Reading and checking the data, on made-up answers."""

import hashlib
import io
import subprocess
import sys
import traceback
import urllib.error
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from saidheard import cli, data

MARKER = "zebra-hidden-answer"
MARKER_SCORE = 0.8125
Row = tuple[str, str, float]


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def question(text: str, side: str, answers: int, ranked: bool, top: float = 1.0) -> data.Question:
    fold = 1 if side == "dev" else None
    return data.Question(side, digest(text), fold, None, answers, top, ranked)


def rows() -> list[Row]:
    """An easy development question marked out of 2, and a locked question that is ranked."""
    dev = [("Open?", f"open {i}", 2.0) for i in range(3)] + [("Open?", "open half", 1.0)]
    locked = [("Shut?", f"{MARKER} {i}", MARKER_SCORE) for i in range(10)]
    return [*dev, *locked, ("Shut?", f"{MARKER} full", 1.0), ("Out?", "left out", 0.5)]


def parquet(table: list[Row]) -> bytes:
    names = ("question", "provided_answer", "score")
    out = io.BytesIO()
    columns: dict[str, list[object]] = {n: [r[i] for r in table] for i, n in enumerate(names)}
    columns["reference_answer"] = [f"Reference to {r[0]}" for r in table]
    columns["answer_feedback"] = [f"{MARKER} feedback" for _ in table]
    pq.write_table(pa.table(columns), out)
    return out.getvalue()


@pytest.fixture
def use(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[list[Row]], data.Lock]:
    """Point the package at a small made-up data set in an empty folder."""

    def install(table: list[Row]) -> data.Lock:
        body = parquet(table)
        lock = data.Lock(
            dataset="made/up",
            revision="abc",
            files={"data/one.parquet": hashlib.sha256(body).hexdigest()},
            questions={
                "open": question("Open?", "dev", 4, False, 2.0),
                "shut": question("Shut?", "locked", 11, True),
                "out": data.Question("left-out", digest("Out?")),
            },
        )
        monkeypatch.setattr(data, "lock", lambda: lock)
        monkeypatch.setattr(data, "ROOT", tmp_path)
        monkeypatch.setattr(data, "_download", lambda url: body)
        data.fetch()
        return lock

    return install


def test_grades_are_shares_of_the_questions_maximum(use: Callable[[list[Row]], data.Lock]) -> None:
    use(rows())
    assert {a.text: a.grade for a in data.load("dev")}["open half"] == 0.5
    assert max(a.grade for a in data.load("dev")) == 1.0


def test_references_read_two_columns_only(
    use: Callable[[list[Row]], data.Lock], monkeypatch: pytest.MonkeyPatch
) -> None:
    use(rows())
    read: list[list[str]] = []
    real = pq.read_table

    def spy(source: object, columns: list[str]) -> object:
        read.append(columns)
        return real(source, columns=columns)

    monkeypatch.setattr(pq, "read_table", spy)
    assert data.references() == {"open": "Reference to Open?", "shut": "Reference to Shut?"}
    assert read == [["question", "reference_answer"]]
    with pytest.raises(TypeError):
        data.references("provided_answer")  # type: ignore[call-arg]


def test_exact_repeats_are_removed(use: Callable[[list[Row]], data.Lock]) -> None:
    use([*rows(), ("Open?", "open 1", 2.0)])
    assert len(data.load("dev")) == 4
    assert data.build() == {"open": 4, "shut": 11}


def test_an_answer_does_not_show_its_text_or_grade() -> None:
    shown = repr(data.Answer("id", "shut", MARKER, MARKER_SCORE))
    assert MARKER not in shown
    assert str(MARKER_SCORE) not in shown


def test_unknown_side_is_an_error() -> None:
    with pytest.raises(ValueError, match="side"):
        data.load("test")  # type: ignore[arg-type]


BROKEN: dict[str, list[Row]] = {
    "changed question": [("Shut now?" if q == "Shut?" else q, a, s) for q, a, s in rows()],
    "missing question": [r for r in rows() if r[0] != "Shut?"],
    "missing left-out question": [r for r in rows() if r[0] != "Out?"],
    "too few answers": rows()[:-2] + rows()[-1:],
    "score above the maximum": [*rows()[:-2], ("Shut?", f"{MARKER} full", 7.8125), rows()[-1]],
    "score is not a number": [*rows()[:-2], ("Shut?", f"{MARKER} full", float("nan")), rows()[-1]],
    "no full marks": [*rows()[:-2], ("Shut?", f"{MARKER} full", MARKER_SCORE), rows()[-1]],
    "wrong ranked flag": [
        *rows()[:4],
        *[(q, a, 1.0 if i < 5 else s) for i, (q, a, s) in enumerate(rows()[4:-1])],
        rows()[-1],
    ],
    "repeat with another grade": [*rows(), ("Shut?", f"{MARKER} 1", 0.3125)],
    "same answer on both sides": [
        (q, f"{MARKER} 1" if a == "open 1" else a, s) for q, a, s in rows()
    ],
    "same answer, other capitals": [
        (q, f"{MARKER.upper()}  1." if a == "open 1" else a, s) for q, a, s in rows()
    ],
}


@pytest.mark.parametrize("name", BROKEN)
def test_broken_data_is_refused_without_showing_it(
    name: str, use: Callable[[list[Row]], data.Lock], capsys: pytest.CaptureFixture[str]
) -> None:
    use(BROKEN[name])
    with pytest.raises(data.DataError) as caught:
        data.build()
    assert cli.main(["data"]) == 1
    out = capsys.readouterr()
    # The message and the whole chain of causes, without the source lines of this test.
    chain: list[str] = []
    error: BaseException | None = caught.value
    while error is not None:
        chain.append(f"{error!r} {error}")
        error = error.__cause__ or error.__context__
    shown = " ".join([*chain, out.out, out.err]).casefold()
    assert MARKER not in shown
    assert "8125" not in shown
    assert "3125" not in shown
    assert out.err.count("\n") == 1


def test_command_shows_counts_only(
    use: Callable[[list[Row]], data.Lock], capsys: pytest.CaptureFixture[str]
) -> None:
    use(rows())
    assert cli.main(["data"]) == 0
    out = capsys.readouterr().out
    assert "shut" in out
    assert "11" in out
    assert MARKER not in out
    assert "8125" not in out


def test_locked_side_is_refused_before_any_row_is_read(
    use: Callable[[list[Row]], data.Lock], monkeypatch: pytest.MonkeyPatch
) -> None:
    use(rows())

    def read() -> None:
        raise AssertionError("rows were read")

    monkeypatch.setattr(data, "_rows", read)
    with pytest.raises(data.LockedError) as caught:
        data.load("locked")
    assert MARKER not in "".join(traceback.format_exception(caught.value))


def test_a_changed_file_is_refused(use: Callable[[list[Row]], data.Lock]) -> None:
    use(rows())
    path = data.cache() / "one.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(data.DataError, match="hash"):
        data.load("dev")


def test_fetch_repairs_a_changed_file(use: Callable[[list[Row]], data.Lock]) -> None:
    use(rows())
    (data.cache() / "one.parquet").write_bytes(b"x")
    data.fetch()
    assert len(data.load("dev")) == 4


def test_missing_files_name_the_command(use: Callable[[list[Row]], data.Lock]) -> None:
    use(rows())
    (data.cache() / "one.parquet").unlink()
    with pytest.raises(data.DataError, match="saidheard data"):
        data.load("dev")


def test_another_revisions_file_is_not_kept(
    use: Callable[[list[Row]], data.Lock], monkeypatch: pytest.MonkeyPatch
) -> None:
    use(rows())
    (data.cache() / "one.parquet").unlink()
    monkeypatch.setattr(data, "_download", lambda url: parquet(rows()[:3]))
    with pytest.raises(data.DataError, match="hash"):
        data.fetch()
    assert list(data.cache().iterdir()) == []


def test_unknown_revision_is_an_error(
    use: Callable[[list[Row]], data.Lock], monkeypatch: pytest.MonkeyPatch
) -> None:
    use(rows())
    (data.cache() / "one.parquet").unlink()
    asked = []

    def missing(url: str) -> bytes:
        asked.append(url)
        raise urllib.error.URLError("not found")

    monkeypatch.setattr(data, "_download", missing)
    with pytest.raises(data.DataError, match="download"):
        data.fetch()
    assert asked == ["https://huggingface.co/datasets/made/up/resolve/abc/data/one.parquet"]


def test_real_lock_is_pinned() -> None:
    lock = data.lock()
    assert lock.revision == "9358d6f0f87371c0a5f150502b14cb16e382195f"
    assert len(lock.files) == 4
    assert len({q.sha256 for q in lock.questions.values()}) == 31


def test_command_line_help_runs() -> None:
    done = subprocess.run(
        [sys.executable, "-m", "saidheard.cli", "--help"], capture_output=True, timeout=60
    )
    assert done.returncode == 0
