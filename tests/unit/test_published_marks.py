"""The marks that are published are the ones that the list names."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).parents[2]
FOLDER = ROOT / "eval" / "marks" / "51662440922"


def test_the_published_marks_are_the_listed_ones() -> None:
    listed = json.loads((ROOT / "eval" / "marks.lock.json").read_text(encoding="utf-8"))
    found = {path.stem: hashlib.sha256(path.read_bytes()).hexdigest() for path in FOLDER.iterdir()}
    assert found == {name: one["sha256"] for name, one in listed.items()}


def test_the_published_marks_hold_no_text_of_an_answer() -> None:
    allowed = {"answer_id", "question_id", "words", "mark", "points"}
    of_a_point = {"point_id", "p", "covered", "start", "end"}
    for path in FOLDER.iterdir():
        for answer in json.loads(path.read_text(encoding="utf-8"))["answers"]:
            assert answer.keys() <= allowed, path.name
            for point in answer.get("points", []):
                assert point.keys() <= of_a_point, path.name
