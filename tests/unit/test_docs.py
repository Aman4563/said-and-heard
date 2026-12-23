"""The question list that people read must match the one the code uses."""

import re

from saidheard import data

TEXT = (data.ROOT / "docs/questions.md").read_text(encoding="utf-8")


def section(title: str) -> str:
    return TEXT.split(f"\n## {title}\n")[1].split("\n## ")[0]


def table(title: str) -> list[list[str]]:
    lines = [line for line in section(title).splitlines() if line.startswith("| `")]
    return [[cell.strip(" `") for cell in line.strip("|").split("|")] for line in lines]


def test_development_table() -> None:
    questions = data.lock().questions
    assert table("Development questions") == [
        [name, row[1], str(q.fold), str(q.answers), "yes" if q.ranked else "no"]
        for (name, q), row in zip(
            ((n, questions[n]) for n in data.question_ids("dev")),
            table("Development questions"),
            strict=True,
        )
    ]


def test_locked_table() -> None:
    questions = data.lock().questions
    assert table("Locked questions") == [
        [name, row[1], str(q.answers), "yes" if q.ranked else "no"]
        for (name, q), row in zip(
            ((n, questions[n]) for n in data.question_ids("locked")),
            table("Locked questions"),
            strict=True,
        )
    ]


def test_every_question_left_out_has_a_reason() -> None:
    rows = table("Questions left out")
    assert [row[0] for row in rows] == data.question_ids("left-out")
    assert all(len(row) == 3 and len(row[2].split()) >= 5 for row in rows)


def test_what_was_seen_is_stated() -> None:
    seen = re.sub(r"\s+", " ", section("What was seen before the split"))
    assert "The grade distributions of all 31 questions had been seen" in seen
    assert "length against grade" in seen


def test_the_data_is_credited() -> None:
    terms = (data.ROOT / "docs/DATA_TERMS.md").read_text(encoding="utf-8")
    for part in ("Filighera", "creativecommons.org/licenses/by/4.0", data.lock().revision):
        assert part in terms
