"""Finding points in answers, on made-up schemes and a made-up model."""

from saidheard.scheme import Group, Item, Point, Scheme
from saidheard.score import (
    Evidence,
    Found,
    Mark,
    WindowScorer,
    apply,
    content_words,
    find,
    length,
    out_of_fold,
    overlap,
    total,
)
from saidheard.windows import forms, quote


def scheme(name: str = "made-up", *statements: str) -> Scheme:
    texts = statements or ("The window doubles.", "The threshold halves.")
    points = tuple(Point(f"p{i}", text, 1, text) for i, text in enumerate(texts))
    items = tuple(Item((point,), False) for point in points)
    return Scheme(name, "What happens?", len(points), (Group("all", len(points), items),))


FILLER = " ".join(f"word{i}" for i in range(40))
ANSWER = f"{FILLER} so the Window doubles, {FILLER} the threshold is what halves! {FILLER}"


def test_the_best_window_is_found_and_quoted() -> None:
    marks = WindowScorer(overlap, 0.9).points(scheme(), ANSWER)
    assert [mark.covered for mark in marks] == [True, True]
    for mark, words in zip(marks, (["window", "doubles"], ["threshold", "halves"]), strict=True):
        cut = quote(ANSWER, mark.start, mark.end)
        assert cut in ANSWER
        assert forms(cut) == forms(ANSWER)[mark.start : mark.end]
        assert set(words) <= set(forms(cut))
        assert mark.end - mark.start == 16


def test_a_scorer_reads_normalised_words() -> None:
    seen: list[str] = []

    def chance(window: str, statement: str) -> float:
        seen.append(window)
        assert statement == "The CWND is halved, e.g. by 2."
        return 0.5

    made = scheme("made-up", "The CWND is halved, e.g. by 2.")
    typed = "1. ss_thresh = CWND/2 \u2013 it doesn\u2019t grow!"
    find(made, typed, chance)
    find(made, "SS thresh equals cwnd divided by two. It doesn't grow", chance)
    assert seen == ["ss thresh equals cwnd divided by two it doesn't grow"] * 2
    find(made, typed, chance, as_typed=True)
    assert seen[-1] == "ss_thresh = CWND/2 \u2013 it doesn\u2019t grow"


def test_repeated_runs_agree() -> None:
    scorer = WindowScorer(overlap, 0.5)
    assert scorer.points(scheme(), ANSWER) == scorer.points(scheme(), ANSWER)


def test_an_empty_answer_covers_nothing() -> None:
    marks = WindowScorer(lambda window, statement: 1.0, 0.01).points(scheme(), " ... ")
    assert marks == [Mark("p0", 0.0, False, 0, 0), Mark("p1", 0.0, False, 0, 0)]
    assert total(scheme(), marks) == 0


def test_equal_windows_give_the_earliest_short_one() -> None:
    found = find(scheme(), FILLER, lambda window, statement: 0.4)
    assert {(f.start, f.end) for f in found} == {(0, 16)}


def test_the_cut_off_itself_counts_as_covered() -> None:
    found = [Found("p0", 0.5, 0, 1), Found("p1", 0.499999, 0, 1)]
    assert [mark.covered for mark in apply(found, 0.5)] == [True, False]
    assert total(scheme(), apply(found, 0.5)) == 0.5


def test_overlap() -> None:
    assert content_words("The windows of a class") == {"window", "class"}
    assert content_words("It is on. This was how it has been, as does its") == set()
    assert overlap("a window that grows", "The windows double.") == 0.5
    assert overlap("anything", "It is on.") == 0
    assert overlap("window", "THE WINDOW") == 1


def test_length_counts_words() -> None:
    assert length("Slow-start, doesn't it?") == 4


def planted() -> tuple[list[Evidence], dict[str, float], dict[str, Scheme], dict[int, list[str]]]:
    """Fold 1's grades fit a cut-off of about 0.3, those of folds 2 and 3 one of about 0.7."""
    folds = {1: ["a"], 2: ["b"], 3: ["c"]}
    evidence, grades = [], {}
    for names in folds.values():
        for i in range(40):
            p = (0.1, 0.4, 0.6, 0.9)[i % 4]
            one = Evidence(f"{names[0]}{i}", names[0], (Found("p0", p, 0, 1),))
            evidence.append(one)
            grades[one.answer_id] = float(p >= (0.3 if names[0] == "a" else 0.7))
    return evidence, grades, {name: scheme(name, "Says it.") for name in "abc"}, folds


def test_cut_offs_fit_the_other_folds() -> None:
    evidence, grades, schemes, folds = planted()
    cutoffs = out_of_fold(evidence, grades, schemes, folds)
    assert 0.6 < cutoffs[1] < 0.9
    only_a = {1: ["a"], 2: ["b"]}
    some = [one for one in evidence if one.question_id != "c"]
    assert 0.1 < out_of_fold(some, grades, schemes, only_a)[2] <= 0.4


def test_a_folds_own_grades_never_reach_its_cut_off() -> None:
    """Folds 1 and 2 pull two ways, so a fold's own grades would decide if they were looked at."""
    evidence, grades, schemes, _ = planted()
    evidence = [one for one in evidence if one.question_id != "c"]
    folds = {1: ["a"], 2: ["b"], 3: []}
    other = {key: float(i % 4 == 3) for i, key in enumerate(grades) if key.startswith("a")}
    before = out_of_fold(evidence, grades, schemes, folds)
    after = out_of_fold(evidence, {**grades, **other}, schemes, folds)
    assert after[1] == before[1]
    # An empty fold learns from all answers. There, the new grades do move the cut-off.
    assert after[3] != before[3]


def test_tied_cut_offs_give_the_middle_one() -> None:
    found = [(name, i, (Found("p0", i % 2, 0, 1),)) for name in "ab" for i in range(10)]
    evidence = [Evidence(f"{name}{i}", name, one) for name, i, one in found]
    grades = {f"{name}{i}": float(i % 2) for name, i, _ in found}
    schemes = {name: scheme(name, "Says it.") for name in "ab"}
    assert out_of_fold(evidence, grades, schemes, {1: ["a"], 2: ["b"]}) == {1: 0.5, 2: 0.5}
