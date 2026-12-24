"""The answer-point pairs that readers label."""

import hashlib
import json
import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from saidheard import data, marks, pairs, tune
from saidheard.pairs import Key
from saidheard.scheme import load_scheme
from saidheard.score import Evidence, Found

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
    pairs.write_reader_input(path, pairs.read())
    entries = json.loads(path.read_text(encoding="utf-8"))
    assert [entry["pair"] for entry in entries] == list(range(1, 201))
    assert {tuple(entry) for entry in entries} == {("pair", "question", "point", "answer")}
    texts = {answer.id: answer.text for answer in data.load("dev")}
    for entry, pair in zip(entries, pairs.read(), strict=True):
        statements = {p.id: p.statement for p in load_scheme(pair.question_id).points()}
        assert entry["answer"] == texts[pair.answer_id]
        assert entry["point"] == statements[pair.point_id]


# More pairs, from the marks of the models

FIRST = pairs.draw(made_up(), POINTS)
KNOWN = {pair.key for pair in FIRST}


def every_mark() -> list[Key]:
    return [
        (one.question_id, point, one.id) for one in made_up() for point in POINTS[one.question_id]
    ]


def covers(share: float, seed: int, first: int | None = None) -> dict[Key, bool]:
    """Marks of a made-up model, with a given number of the first pairs among the covered ones."""
    luck = random.Random(seed)
    covered = {one: luck.random() < share for one in every_mark()}
    if first is not None:
        covered |= {pair.key: place < first for place, pair in enumerate(FIRST)}
    return covered


@pytest.mark.parametrize(("first", "missing"), [(0, 100), (63, 37), (99, 1), (100, 0), (140, 0)])
def test_each_model_gets_100_covered_marks(first: int, missing: int) -> None:
    covered = covers(0.4, seed=1, first=first)
    drawn = pairs.drawn_for(covered, KNOWN)
    assert Counter(covered[one] for one in drawn) == Counter({True: missing, False: missing})
    assert len(set(drawn)) == len(drawn)
    assert not set(drawn) & KNOWN
    for kind in (True, False):
        there = Counter(
            q for q, *rest in covered if covered[q, *rest] is kind and (q, *rest) not in KNOWN
        )
        questions = Counter(one[0] for one in drawn if covered[one] is kind)
        most = max(questions.values(), default=0)
        # A question has as many as any other, or one less, unless it has no more.
        assert all(questions[q] >= min(most - 1, there[q]) for q in POINTS)


def test_a_model_with_few_covered_marks_gets_all_of_them() -> None:
    covered = covers(0.0, seed=1)
    some = [one for one in every_mark() if one not in KNOWN][:7]
    covered |= dict.fromkeys(some, True)
    drawn = pairs.drawn_for(covered, KNOWN)
    assert {one for one in drawn if covered[one]} == set(some)
    assert len(drawn) == 7 + 100


def test_the_draw_for_a_model_depends_only_on_its_own_marks_and_the_ids() -> None:
    """What other models do, or the order of the input, has no effect."""
    covered = covers(0.4, seed=1, first=50)
    turned = dict(reversed(covered.items()))
    assert pairs.drawn_for(turned, KNOWN) == pairs.drawn_for(covered, KNOWN)
    alone = {pair.key for pair in pairs.draw_more([covered], FIRST)}
    assert alone == set(pairs.drawn_for(covered, KNOWN))
    other = covers(0.6, seed=2, first=80)
    together = {pair.key for pair in pairs.draw_more([other, covered], FIRST)}
    assert together == alone | set(pairs.drawn_for(other, KNOWN))


def test_later_pairs_go_on_from_the_first_ones_in_a_mixed_order() -> None:
    models = [covers(0.4, seed, first=40) for seed in (1, 2, 3)]
    drawn = pairs.draw_more(models, FIRST)
    assert [pair.number for pair in drawn] == list(range(201, 201 + len(drawn)))
    assert len({pair.key for pair in drawn}) == len(drawn)
    assert drawn == pairs.draw_more(reversed(models), FIRST)
    # A reader can't tell from the place of a pair whether a model marks it as covered.
    for covered in models:
        own = [covered[pair.key] for pair in drawn]
        half = len(own) // 2
        assert abs(sum(own[:half]) - sum(own[half:])) < len(own) / 5


def write_marks(folder: Path, models: Mapping[str, Mapping[Key, bool]]) -> None:
    """Files of marks as `marks` writes them. A covered point has the value 0.9, others 0.1."""
    folder.mkdir(parents=True)
    schemes = marks.dev_schemes()
    cutoffs = dict.fromkeys(data.folds(), 0.5)
    seal = {}
    for name, covered in models.items():
        found: dict[tuple[str, str], list[Found]] = {}
        for (question, point, answer), yes in covered.items():
            one = Found(point, 0.9 if yes else 0.1, 0, 1)
            found.setdefault((answer, question), []).append(one)
        evidence = [Evidence(*ids, tuple(some)) for ids, some in found.items()]
        body = {
            "cutoffs": {str(fold): one for fold, one in cutoffs.items()},
            "answers": marks.marked(evidence, cutoffs, schemes),
        }
        seal[name] = marks.write(folder, name, {}, body)
    (data.ROOT / marks.SEAL).write_text(json.dumps(seal))


@pytest.fixture
def drawn(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository with the first pairs and the marks of three models. Returns their folder."""
    monkeypatch.setattr(data, "load", lambda side: made_up())
    monkeypatch.setattr(data, "questions", lambda: {name: f"What is {name}?" for name in POINTS})
    pairs._write_pairs(pairs.PATH, {}, FIRST)
    folder = root / ".cache/marks"
    write_marks(folder, {name: covers(0.4, seed=i) for i, name in enumerate(pairs.MODELS)})
    return folder


def test_pairs_are_drawn_from_the_listed_marks(
    drawn: Path, root: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    readers = root / ".cache/input.json"
    assert pairs.main(["more", str(drawn), "--readers", str(readers)]) == 0
    text = (root / pairs.MORE_PATH).read_text()
    more = pairs.read(pairs.MORE_PATH)
    assert more == pairs.draw_more([covers(0.4, seed=i) for i in range(3)], FIRST)
    assert capsys.readouterr().out == f"{len(more)} pairs\n"
    raw = json.loads(text)
    assert set(raw) == {"seed", "marks", "data", "pairs"}
    assert raw["marks"] == {name: marks.listed()[name]["sha256"] for name in pairs.MODELS}
    # Neither the list nor the readers' input says which model a pair is for, or what it marked.
    assert {tuple(one) for one in raw["pairs"]} == {
        ("number", "question_id", "point_id", "answer_id")
    }
    entries = json.loads(readers.read_text())
    assert [entry["pair"] for entry in entries] == [pair.number for pair in more]
    assert {tuple(entry) for entry in entries} == {("pair", "question", "point", "answer")}
    assert not [name for name in pairs.MODELS if name in readers.read_text()]

    path = drawn / f"{tune.TUNED}.json"
    path.write_text(path.read_text().replace("true", "false", 1))
    assert pairs.main(["more", str(drawn)]) == 1
    assert f"{tune.TUNED}: the file whose hash is listed" in capsys.readouterr().err
    assert (root / pairs.MORE_PATH).read_text() == text


def test_the_rule_for_the_pairs_is_the_published_one() -> None:
    method = " ".join((data.ROOT / "docs/method.md").read_text(encoding="utf-8").split())
    rule = method.split("**Which marks the readers check.**")[1].split("**Two checks**")[0]
    assert f"the {pairs.SIZE} pairs that were drawn before any scorer existed" in rule
    assert f"with seed {pairs.SEED}" in rule
    assert f"fewer than {pairs.ENOUGH} of them" in rule
    assert f"the seed {pairs.MORE_SEED}" in rule


def test_what_the_readers_say_is_joined(
    drawn: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every pair needs a label from both. The joined file has numbers and yes or no, no words."""
    assert pairs.main(["more", str(drawn)]) == 0
    numbers = [pair.number for pair in (*pairs.read(), *pairs.read(pairs.MORE_PATH))]
    folder = root / ".cache/readers"
    folder.mkdir()

    def said(name: str, some: list[int], covered: Any) -> str:
        entries = [{"pair": i, "covered": covered, "words": "some words"} for i in some]
        (folder / name).write_text(json.dumps(entries))
        return str(folder / name)

    one = [said("one-first", numbers[:200], True), said("one-more", numbers[200:], False)]
    two = [said("two", numbers[::-1], True)]
    assert pairs.main(["join", "--one", *one, "--two", *two]) == 0
    text = (root / pairs.LABELS).read_text()
    assert "words" not in text
    # The file names both lists of pairs that it is for, by their hashes.
    lists = [(root / path).read_bytes() for path in (pairs.PATH, pairs.MORE_PATH)]
    hashes = [hashlib.sha256(raw).hexdigest() for raw in lists]
    assert list(json.loads(text)["pairs"].values()) == hashes
    labels = pairs.read_labels()
    assert [label.pair.number for label in labels] == numbers
    assert [label.one for label in labels] == [i <= 200 for i in numbers]
    assert all(label.two for label in labels)
    capsys.readouterr()
    cut_off = folder / "cut-off.json"
    cut_off.write_text(Path(one[1]).read_text()[:-9])
    for paths, message in (
        (one[:1], f"reader one: {len(numbers) - 200} labels missing, 0 for other pairs"),
        ([*one, said("more", [9999], True)], "reader one: 0 labels missing, 1 for other pairs"),
        ([*one, one[0]], "pair 1 is labelled twice"),
        ([one[0], said("maybe", numbers[200:], "yes")], "neither true nor false"),
        ([one[0], str(cut_off)], "cut-off.json is damaged"),
    ):
        assert pairs.main(["join", "--one", *paths, "--two", *two]) == 1
        err = capsys.readouterr().err
        assert message in err
        assert err.count("\n") == 1
    assert (root / pairs.LABELS).read_text() == text
