"""The real split. Nothing here may print a locked answer or grade, so only counts are compared."""

import re
from itertools import combinations

import pytest

from saidheard import data

# Words that carry no networking content: grammar, and the wording of the instruction itself.
FUNCTION_WORDS = """a about all an and any are as at be been between both but by can could do does
each else every for from had has have how if in into is it its not of on one only or other our own
shall should so such than that the their them then there these they this those to two three was we
were what when where which while who why will with would you your"""
INSTRUCTION_WORDS = """answer describe discuss explain give least lecture list name please sentence
state summarize"""
STOP = set(FUNCTION_WORDS.split()) | set(INSTRUCTION_WORDS.split())


def content_words(text: str) -> set[str]:
    """Lower-case words without a plural "s", so that "difference" matches "differences"."""
    words = (re.sub(r"(?<=[^s])s$", "", w) for w in re.findall(r"[^\W\d_]+", text.casefold()))
    return {word for word in words if len(word) > 1 and word not in STOP}


def shared(one: str, other: str) -> float:
    """Shared content words, over those of the question with fewer. The stricter way to count."""
    a, b = content_words(one), content_words(other)
    return len(a & b) / min(len(a), len(b))


def test_question_counts() -> None:
    folds = data.folds()
    assert sorted(folds) == [1, 2, 3, 4, 5, 6]
    assert sum(len(ids) for ids in folds.values()) == 13
    assert len(data.question_ids("dev")) == 13
    assert len(data.question_ids("locked")) == 12
    assert len(data.question_ids("left-out")) == 6
    assert set(data.question_ids("dev")) == {q for ids in folds.values() for q in ids}


def test_ranked_counts() -> None:
    assert len(data.ranked("dev")) == 11
    assert len(data.ranked("locked")) == 10
    assert {"collision-diameter", "duplicate-why"}.isdisjoint(data.ranked("dev"))
    assert {"sync-async", "ipv6-goals"}.isdisjoint(data.ranked("locked"))


def test_same_topic_questions_stay_together() -> None:
    groups: dict[str, set[tuple[str, int | None]]] = {}
    sizes: dict[str, int] = {}
    for question in data.lock().questions.values():
        if question.group:
            groups.setdefault(question.group, set()).add((question.side, question.fold))
            sizes[question.group] = sizes.get(question.group, 0) + 1
    assert sizes == {"tcp-phases": 2, "duplicates": 2, "multicast-trees": 2, "ipv6": 2, "sdn": 4}
    assert all(len(places) == 1 for places in groups.values())


@pytest.mark.usefixtures("saf")
def test_answer_counts() -> None:
    counts = data.build()
    assert sum(counts[q] for q in data.question_ids("dev")) == 1259
    assert sum(counts[q] for q in data.question_ids("locked")) == 1066


@pytest.mark.usefixtures("saf")
def test_development_answers_load() -> None:
    answers = data.load("dev")
    assert len(answers) == 1259
    assert len({answer.id for answer in answers}) == 1259
    assert {answer.question_id for answer in answers} == set(data.question_ids("dev"))
    assert all(0 <= answer.grade <= 1 for answer in answers)
    assert data.load("dev") == answers


@pytest.mark.usefixtures("saf")
def test_locked_side_is_closed() -> None:
    with pytest.raises(data.LockedError):
        data.load("locked")


@pytest.mark.usefixtures("saf")
def test_no_question_has_a_near_copy_on_the_other_side() -> None:
    texts = data.questions()
    sides = {q: data.lock().questions[q].side for q in texts}
    pairs = [(a, b) for a, b in combinations(texts, 2) if sides[a] != sides[b]]
    assert len(pairs) == 13 * 12
    close = {pair: shared(texts[pair[0]], texts[pair[1]]) for pair in pairs}
    assert {pair: share for pair, share in close.items() if share > 0.6} == {}


@pytest.mark.usefixtures("saf")
def test_the_overlap_measure_finds_a_known_copy() -> None:
    texts = data.questions()
    assert shared(texts["tcp-phases-a"], texts["tcp-phases-b"]) > 0.9
