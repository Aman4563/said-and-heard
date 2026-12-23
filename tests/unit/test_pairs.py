"""The answer-point pairs that readers label."""

import json
from collections import Counter
from dataclasses import replace
from itertools import pairwise
from pathlib import Path

import pytest

from saidheard import data, pairs
from saidheard.scheme import load_scheme

POINTS = {name: [p.id for p in load_scheme(name).points()] for name in data.question_ids("dev")}


def made_up(per_question: int = 30) -> list[data.Answer]:
    return [
        data.Answer(f"{name}-{i}", name, f"text {i}", 0.5)
        for name in data.question_ids("dev")
        for i in range(per_question)
    ]


def test_pairs_are_spread_evenly() -> None:
    drawn = pairs.draw(made_up(), POINTS)
    assert len(drawn) == 200
    assert [pair.number for pair in drawn] == list(range(1, 201))
    questions = Counter(pair.question_id for pair in drawn)
    assert sorted(questions.values()) == [16] * 4 + [17] * 8
    assert questions.keys() == POINTS.keys()
    for name, points in POINTS.items():
        uses = Counter(pair.point_id for pair in drawn if pair.question_id == name)
        counts = [uses[point] for point in points]
        assert max(counts) - min(counts) <= 1
        assert sum(counts) == questions[name]


def test_no_answer_is_used_twice() -> None:
    drawn = pairs.draw(made_up(), POINTS)
    assert len({pair.answer_id for pair in drawn}) == 200


def test_order_is_mixed() -> None:
    drawn = pairs.draw(made_up(), POINTS)
    neighbours = sum(a.question_id == b.question_id for a, b in pairwise(drawn))
    assert neighbours < 40


def test_draw_depends_only_on_the_ids() -> None:
    answers = made_up()
    drawn = pairs.draw(answers, POINTS)
    changed = [replace(answer, grade=1.0, text="other") for answer in reversed(answers)]
    assert pairs.draw(changed, POINTS) == drawn
    assert pairs.draw(answers, POINTS, seed=1) != drawn


def test_too_few_answers_is_an_error() -> None:
    with pytest.raises(ValueError, match="too few answers"):
        pairs.draw(made_up(16), POINTS)


@pytest.mark.usefixtures("saf")
def test_the_committed_pairs_are_the_drawn_ones() -> None:
    assert pairs.read() == pairs.draw(data.load("dev"), POINTS)


@pytest.mark.usefixtures("saf")
def test_readers_see_only_what_they_need(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    pairs.write_reader_input(path)
    entries = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["pair"] for entry in entries] == list(range(1, 201))
    assert {tuple(entry) for entry in entries} == {("pair", "question", "point", "answer")}
    texts = {answer.id: answer.text for answer in data.load("dev")}
    for entry, pair in zip(entries, pairs.read(), strict=True):
        statements = {p.id: p.statement for p in load_scheme(pair.question_id).points()}
        assert entry["answer"] == texts[pair.answer_id]
        assert entry["point"] == statements[pair.point_id]
