"""The marks that are published are the ones that the lists name."""

import hashlib
import json
from pathlib import Path

import pytest

EVAL = Path(__file__).parents[2] / "eval"
RUNS = {"51662440922": "marks.lock.json", "51702668687": "marks-further.lock.json"}


def test_every_folder_of_marks_has_a_list() -> None:
    assert {path.name for path in (EVAL / "marks").iterdir()} == RUNS.keys()


@pytest.mark.parametrize(("run", "listed_in"), RUNS.items())
def test_the_published_marks_are_the_listed_ones(run: str, listed_in: str) -> None:
    listed = json.loads((EVAL / listed_in).read_text(encoding="utf-8"))
    files = (EVAL / "marks" / run).iterdir()
    found = {path.stem: hashlib.sha256(path.read_bytes()).hexdigest() for path in files}
    assert found == {name: one["sha256"] for name, one in listed.items()}


@pytest.mark.parametrize("run", RUNS)
def test_the_published_marks_hold_no_text_of_an_answer(run: str) -> None:
    allowed = {"answer_id", "question_id", "words", "mark", "points"}
    of_a_point = {"point_id", "p", "covered", "start", "end"}
    for path in (EVAL / "marks" / run).iterdir():
        for answer in json.loads(path.read_text(encoding="utf-8"))["answers"]:
            assert answer.keys() <= allowed, path.name
            for point in answer.get("points", []):
                assert point.keys() <= of_a_point, path.name
