"""The comparison of scorers, on made-up answers, marks and labels."""

import hashlib
import json
import random
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import pytest
from made_up import SCHEMES

from saidheard import data, marks, pairs, results, tune
from saidheard.scheme import combine
from saidheard.score import Evidence, Found
from saidheard.stats import rank_agreement, spearman

EACH = 24
"""Made-up answers to every question."""


def answers() -> list[data.Answer]:
    """Their length has nothing to do with their grade."""
    luck = random.Random(0)
    return [
        data.Answer(
            hashlib.sha256(f"{name}{i}".encode()).hexdigest(),
            name,
            "word " * luck.randrange(5, 90),
            i % 4 / 3,
        )
        for name in SCHEMES
        for i in range(EACH)
    ]


def evidence(skill: float, seed: int) -> list[Evidence]:
    """The chances of a scorer that knows the grade (skill 1), or nothing at all (skill 0)."""
    luck = random.Random(seed)
    return [
        Evidence(
            one.id,
            one.question_id,
            tuple(
                Found(point.id, round(skill * one.grade + (1 - skill) * luck.random(), 6), 0, 1)
                for point in SCHEMES[one.question_id].points()
            ),
        )
        for one in answers()
    ]


MADE: dict[str, tuple[float, int]] = {
    "overlap": (0.0, 1),
    "nli-xsmall": (0.1, 2),
    "nli-small": (0.0, 3),
    "nli-xsmall-typed": (0.1, 4),
    "nli-small-typed": (0.0, 5),
    tune.EXPORTED: (0.1, 2),
    f"{tune.TUNED}-s1": (0.7, 6),
    f"{tune.TUNED}-s2": (0.7, 7),
    f"{tune.TUNED}-s3": (0.7, 8),
    tune.TUNED: (0.8, 9),
}
MACHINE = "Linux aarch64, "
FITS = {f"f{i}": {"machine": f"{MACHINE}{'one' if i < 11 else 'two'}"} for i in range(18)}
FIRST = pairs.draw(answers(), {q: [p.id for p in one.points()] for q, one in SCHEMES.items()})


@pytest.fixture(scope="session")
def bodies() -> dict[str, dict[str, Any]]:
    """The marks of every made-up scorer."""
    made = {
        name: marks.window_marks(evidence(skill, seed), answers(), SCHEMES)
        for name, (skill, seed) in MADE.items()
    }
    return {"length": marks.length_marks(answers()), **made}


def head(name: str) -> dict[str, Any]:
    made = {"comparison_only": name not in (*marks.SCORERS, tune.TUNED), "machine": f"{MACHINE}one"}
    fits = {"fits": FITS} if name == tune.TUNED else {}
    return {**made, "libraries": {"python": "3.12.1"}, **fits}


@pytest.fixture
def saved(root: Path, bodies: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> Path:
    """All that has to be there: marks, the list of their hashes, all pairs and all labels."""
    monkeypatch.setattr(data, "load", lambda side: answers())
    folder = root / ".cache/marks"
    folder.mkdir(parents=True)
    seal = {name: marks.write(folder, name, head(name), body) for name, body in bodies.items()}
    (root / marks.SEAL).write_text(json.dumps(seal))
    pairs._write_pairs(pairs.PATH, {}, FIRST)
    pairs.write_more(folder)
    label(root)
    return folder


def label(root: Path, accepted: float = 1) -> None:
    """Labels for all pairs. The readers disagree on every tenth."""
    luck = random.Random(0)
    rows = []
    for pair in (*pairs.read(), *pairs.read(pairs.MORE_PATH)):
        yes = luck.random() < accepted
        rows.append({"pair": pair.number, "one": yes, "two": yes and pair.number % 10 != 0})
    (root / pairs.LABELS).write_text(json.dumps({"labels": rows}))


def compare(
    folder: Path, times: int = 400, cutoffs: dict[str, float] | None = None
) -> results.Comparison:
    """The whole comparison. `cutoffs` replace those of the tuned model."""
    first = {pair.key for pair in FIRST}
    scorers = results.read_all(folder, answers(), SCHEMES)
    if cutoffs:
        scorers = [
            replace(one, cutoffs=cutoffs) if one.name == tune.TUNED else one for one in scorers
        ]
    return results.Comparison(scorers, answers(), SCHEMES, pairs.read_labels(), first, times)


def ends(text: str) -> tuple[float, float]:
    """The ends of the interval that a text begins with."""
    low, high = re.match(r"\[(-?[\d.]+), (-?[\d.]+)\]", text).groups()  # type: ignore[union-attr]
    return float(low), float(high)


# Resampling


def test_ranks_in_a_resample_are_those_of_the_repeated_answers() -> None:
    luck = numpy.random.default_rng(1)
    values = [[0.0, 0.5, 0.5, 1.0, 0.25, 0.5], [3.0, 1.0, 2.0, 2.0, 9.0, 4.0], [1.0] * 6]
    counts = luck.multinomial(6, [1 / 6] * 6, size=200)
    centred = [results._centred_ranks(counts, one) for one in values]
    for row, drawn in enumerate(counts):
        repeated = [
            [v for v, n in zip(one, drawn, strict=True) for _ in range(n)] for one in values
        ]
        for a, b in ((0, 1), (0, 2), (1, 0)):
            both = (drawn * centred[a][row] * centred[b][row]).sum()
            spread = (drawn * centred[a][row] ** 2).sum() * (drawn * centred[b][row] ** 2).sum()
            fast = both / spread**0.5 if spread > 0 else 0
            assert fast == pytest.approx(spearman(repeated[a], repeated[b]))


def test_resamples_spread_around_the_figure_itself() -> None:
    luck = random.Random(3)
    grades = {name: [luck.random() for _ in range(80)] for name in "abcde"}
    noisy = {name: [one + luck.random() for one in some] for name, some in grades.items()}
    units = [["a", "b"], ["c"], ["d"], ["e"]]
    samples = results.resampled({"noisy": noisy}, grades, units, 2000)["noisy"]
    assert samples.mean() == pytest.approx(rank_agreement(noisy, grades, units), abs=0.02)
    assert 0.005 < samples.std() < 0.1


def test_an_interval_leaves_out_the_same_share_on_both_sides() -> None:
    samples = numpy.arange(1001) / 1000
    assert results.interval(samples, 0.95) == "[0.025, 0.975]"
    assert results.interval(samples, 0.98) == "[0.010, 0.990]"
    assert results.LEVELS == (0.95, 0.983)


def test_units_are_resampled_and_not_only_answers() -> None:
    """The scorer is right about one question and wrong about the other: each may be drawn twice."""
    grades = {name: [float(i) for i in range(30)] for name in "ab"}
    values = {"a": grades["a"], "b": grades["b"][::-1]}
    samples = results.resampled({"half": values}, grades, [["a"], ["b"]], 2000)["half"]
    for wanted, share in ((1, 0.25), (0, 0.5), (-1, 0.25)):
        assert (abs(samples - wanted) < 1e-9).mean() == pytest.approx(share, abs=0.05)


def test_all_scorers_get_the_same_resamples() -> None:
    """Only the order of a scorer's marks counts. With the same order there is no difference."""
    luck = random.Random(4)
    grades = {name: [luck.random() for _ in range(25)] for name in "ab"}
    one = {name: [luck.randrange(6) / 5 for _ in range(25)] for name in "ab"}
    same_order = {name: [3 * value**2 - 7 for value in values] for name, values in one.items()}
    samples = results.resampled({"one": one, "other": same_order}, grades, [["a"], ["b"]], 500)
    assert samples["one"].std() > 0.05
    assert (samples["one"] == samples["other"]).all()


def test_a_share_is_resampled_by_unit_and_answer() -> None:
    samples = results.resampled_share([[[True] * 10], [[False] * 10]], 2000)
    assert set(samples) == {0, 0.5, 1}
    even = results.resampled_share([[[True] * 8 + [False] * 2]] * 10, 4000)
    assert even.mean() == pytest.approx(0.8, abs=0.01)
    assert even.std() == pytest.approx((0.8 * 0.2 / 100) ** 0.5, abs=0.005)


# The comparison


def test_a_planted_effect_is_found_and_noise_is_not(saved: Path) -> None:
    made = compare(saved, times=1000)
    for simple in results.SIMPLE:
        low, _ = ends(made.more(tune.TUNED, simple))
        assert low > 0.3
        low, high = ends(made.more("nli-small", simple))
        assert low < 0 < high


def test_a_difference_uses_the_same_resamples_for_both(saved: Path) -> None:
    made = compare(saved)
    assert made.more("overlap", "overlap") == "[0.000, 0.000]  [0.000, 0.000]  0.000"
    again = compare(saved)
    assert made.more(tune.TUNED, "length") == again.more(tune.TUNED, "length")
    wide = made.more(tune.TUNED, "length").split("  ")
    assert ends(wide[1])[0] <= ends(wide[0])[0] <= ends(wide[0])[1] <= ends(wide[1])[1]


def test_the_checks_use_the_marks_they_name(saved: Path) -> None:
    made = compare(saved, times=20, cutoffs={str(fold): 0.1 + fold / 10 for fold in range(1, 7)})
    model, start = made.scorers[tune.TUNED], made.scorers["nli-xsmall"]
    checks = {check.label.split(",")[0]: check for check in made.checks[tune.TUNED]}
    assert list(checks) == [
        "without a cut-off",
        "at the cut-offs of nli-xsmall",
        "at its lowest cut-off",
        "at its highest cut-off",
    ]
    low, high = 0.2, 0.7

    def at(cutoff: float, one: data.Answer) -> float:
        chances = model.chances[one.id].items()
        return combine(
            SCHEMES[one.question_id], {point: float(p >= cutoff) for point, p in chances}
        )

    def soft(name: str, one: data.Answer) -> float:
        return combine(SCHEMES[one.question_id], dict(made.scorers[name].chances[one.id]))

    wanted = {
        "without a cut-off": lambda one: soft(tune.TUNED, one),
        "at the cut-offs of nli-xsmall": lambda one: at(
            start.cutoffs[made.fold_of[one.question_id]], one
        ),
        "at its lowest cut-off": lambda one: at(low, one),
        "at its highest cut-off": lambda one: at(high, one),
    }
    seen = []
    for name, mark in wanted.items():
        values = made.values[checks[name].model]
        expected = {q: [mark(a) for a in made.answers if a.question_id == q] for q in values}
        assert values == expected
        seen.append(expected)
    assert all(one != other for i, one in enumerate(seen) for other in seen[:i])
    assert f"{low:.2f}" in checks["at its lowest cut-off"].label
    assert f"{high:.2f}" in checks["at its highest cut-off"].label
    assert checks["without a cut-off"].simple == ("length", "overlap without a cut-off")
    overlap = made.values["overlap without a cut-off"]
    assert overlap == {
        q: [soft("overlap", a) for a in made.answers if a.question_id == q] for q in overlap
    }
    assert all(check.simple == results.SIMPLE for check in made.checks[tune.TUNED][1:])
    assert list(made.checks) == [tune.TUNED]


def test_at_its_own_cut_offs_the_marks_are_the_saved_ones(saved: Path) -> None:
    made = compare(saved)
    model = made.scorers[tune.TUNED]
    assert made._at(model, model.cutoffs) == made.values[tune.TUNED]


# The labels


def test_a_share_counts_what_both_readers_accept(saved: Path) -> None:
    made = compare(saved, times=20)
    cutoffs = made.scorers[tune.TUNED].cutoffs
    own = made.labels_of[tune.TUNED]
    count, text = made.accepted(tune.TUNED, dict.fromkeys(cutoffs, 0.0))
    assert count == len(own)
    # They disagree on every tenth pair.
    both = sum(one.pair.number % 10 != 0 for one in own)
    assert 0 < both < count
    assert f"{both / count:.3f} ({both} of {count})" in text
    low, high = map(float, re.findall(r"[\d.]+", text)[:2])
    assert low < both / count < high < 1
    assert text.endswith(f"1.000 ({both} of {both})")
    covered = [one for one in own if made.scorers[tune.TUNED].covered[one.pair.key]]
    assert made.accepted(tune.TUNED, cutoffs)[0] == len(covered) >= results.LABELLED
    assert made.accepted(tune.TUNED, dict.fromkeys(cutoffs, 2.0))[0] == 0


def test_pairs_that_were_drawn_for_another_model_do_not_count(
    saved: Path, root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first pairs have about 100 covered marks for each model. So ask for more than that.
    monkeypatch.setattr(pairs, "ENOUGH", 150)
    pairs.write_more(saved)
    label(root)
    made = compare(saved, times=20)
    first = {pair.key for pair in FIRST}
    for name in pairs.MODELS:
        own = {one.pair.key for one in made.labels_of[name]}
        assert own == first | set(pairs.drawn_for(made.scorers[name].covered, first))
        assert len(own) < len(made.labels)


def test_every_pair_needs_a_label(
    saved: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing is shown before all labels are there, and the pairs are the ones of these marks."""
    every = json.loads((root / pairs.LABELS).read_text())["labels"]
    more = json.loads((root / pairs.MORE_PATH).read_text())
    capsys.readouterr()

    def refused(message: str) -> bool:
        done = results.main([str(saved)])
        captured = capsys.readouterr()
        return done == 1 and captured.out == "" and message in captured.err

    (root / pairs.LABELS).write_text(json.dumps({"labels": every[:-1]}))
    assert refused("not for exactly the pairs that were drawn")
    fewer = {**more, "pairs": more["pairs"][:-1]}
    (root / pairs.MORE_PATH).write_text(json.dumps(fewer))
    assert refused("1 pairs have no label")
    (root / pairs.MORE_PATH).unlink()
    assert refused("more-pairs.json is not there yet")
    (root / pairs.MORE_PATH).write_text(json.dumps(more))
    (root / pairs.LABELS).unlink()
    assert refused("labels.json is not there yet")


def test_too_few_labelled_marks_give_no_share(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = compare(saved, times=20)
    monkeypatch.setattr(results, "LABELLED", 10_000)
    section = results.report(made).split("\n2. ")[1].split("\n3. ")[0]
    assert re.search(rf"{tune.TUNED}: no share, as only \d+ of 10000 labelled marks", section)
    assert "Check" not in section
    assert "[" not in section


# The files and the text


def test_a_file_that_is_not_the_listed_one_is_refused(
    saved: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = saved / f"{tune.TUNED}.json"
    path.write_text(path.read_text().replace('"mark": 0', '"mark": 1', 1))
    assert results.main([str(saved)]) == 1
    captured = capsys.readouterr()
    assert f"{tune.TUNED}: the file whose hash is listed is not in" in captured.err
    assert captured.out == ""


def test_every_scorer_has_to_be_there(
    saved: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seal = json.loads((root / marks.SEAL).read_text())
    assert set(seal) == set(results.SCORERS)
    del seal["nli-small-typed"], seal[f"{tune.TUNED}-s3"]
    (root / marks.SEAL).write_text(json.dumps(seal))
    assert results.main([str(saved)]) == 1
    assert f"no marks yet for nli-small-typed, {tune.TUNED}-s3" in capsys.readouterr().err
    (root / marks.SEAL).unlink()
    assert results.main([str(saved)]) == 1
    assert "marks.lock.json is not there" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("changed", "message"),
    [
        ({"machine": "Darwin arm64, one"}, "different types of machine"),
        ({"libraries": {"python": "3.12.2"}}, "different versions of a library"),
        ({"comparison_only": True}, "listed as a comparison only"),
    ],
)
def test_marks_that_do_not_belong_together_are_refused(
    saved: Path,
    root: Path,
    bodies: dict[str, dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    changed: dict[str, Any],
    message: str,
) -> None:
    seal = json.loads((root / marks.SEAL).read_text())
    seal["overlap"] = marks.write(
        saved, "overlap", {**head("overlap"), **changed}, bodies["overlap"]
    )
    (root / marks.SEAL).write_text(json.dumps(seal))
    assert results.main([str(saved)]) == 1
    captured = capsys.readouterr()
    assert message in captured.err
    assert captured.out == ""


def last(body: dict[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = body["answers"][-1]
    return entry


def turn(point: dict[str, Any]) -> None:
    point["covered"] = not point["covered"]


FOLLOW, EVERY = "doesn't follow from", "not for every development answer, once each"
CHANGES: dict[str, tuple[Any, str]] = {
    "an answer missing": (lambda body: body["answers"].pop(), EVERY),
    "an answer twice": (lambda body: body["answers"].append(last(body)), EVERY),
    "one answer twice and one missing": (
        lambda body: body["answers"].__setitem__(0, last(body)),
        EVERY,
    ),
    "a point missing": (lambda body: last(body)["points"].pop(), "damaged"),
    "a point twice": (lambda body: last(body)["points"].append(last(body)["points"][0]), FOLLOW),
    "another question": (lambda body: last(body).update(question_id="bridge-table"), FOLLOW),
    "another mark": (lambda body: last(body).update(mark=0.123), FOLLOW),
    "another decision": (lambda body: turn(last(body)["points"][0]), FOLLOW),
    "another cut-off": (lambda body: body["cutoffs"].update({"1": 0.01}), FOLLOW),
    "a cut-off missing": (lambda body: body["cutoffs"].pop("3"), "damaged"),
    "no marks": (lambda body: body.pop("answers"), "damaged"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_listed_marks_have_to_be_whole(
    saved: Path,
    root: Path,
    bodies: dict[str, dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
    change: str,
) -> None:
    """The list comes from the same machine as the marks. So a matching hash is not enough."""
    make, message = CHANGES[change]
    body = json.loads(json.dumps(bodies[tune.TUNED]))
    make(body)
    seal = json.loads((root / marks.SEAL).read_text())
    seal[tune.TUNED] = marks.write(saved, tune.TUNED, head(tune.TUNED), body)
    (root / marks.SEAL).write_text(json.dumps(seal))
    capsys.readouterr()
    assert results.main([str(saved)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith(f"saidheard: {tune.TUNED}: ")
    assert message in captured.err
    assert captured.out == ""


@pytest.mark.parametrize("damage", ["missing", "cut off", "empty"])
def test_a_marks_file_that_is_not_whole_is_refused(
    saved: Path, capsys: pytest.CaptureFixture[str], damage: str
) -> None:
    path = saved / "length.json"
    if damage == "missing":
        path.unlink()
    else:
        path.write_text(path.read_text()[: 0 if damage == "empty" else 5000])
    assert results.main([str(saved)]) == 1
    captured = capsys.readouterr()
    assert "length: the file whose hash is listed is not in" in captured.err
    assert captured.out == ""


def test_the_number_of_words_has_to_be_that_of_the_answers(
    saved: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = marks.length_marks(answers())
    body["answers"][0]["words"] += 1
    seal = json.loads((root / marks.SEAL).read_text())
    seal["length"] = marks.write(saved, "length", head("length"), body)
    (root / marks.SEAL).write_text(json.dumps(seal))
    assert results.main([str(saved)]) == 1
    assert "length: a mark doesn't follow from its answer" in capsys.readouterr().err


ORDER = """
# answers, # units of ranked questions, # resamples.
Tuned models by machine: # on Linux aarch64, one, # on Linux aarch64, two.
Other scorers by machine: # on Linux aarch64, one.
In parts # and #, the #% and the #% interval stand before each figure.

#. Rank agreement with people: each model minus each simple scorer
LIMIT
nli-xsmall minus length: [#, #]  [#, #]  #
nli-xsmall minus overlap: [#, #]  [#, #]  #
nli-small minus length: [#, #]  [#, #]  #
nli-small minus overlap: [#, #]  [#, #]  #
nli-xsmall-tuned minus length: [#, #]  [#, #]  #
nli-xsmall-tuned minus overlap: [#, #]  [#, #]  #

Checks for nli-xsmall-tuned
without a cut-off, minus length: [#, #]  [#, #]  #
without a cut-off, minus overlap without a cut-off: [#, #]  [#, #]  #
at the cut-offs of nli-xsmall, minus length: [#, #]  [#, #]  #
at the cut-offs of nli-xsmall, minus overlap: [#, #]  [#, #]  #
at its lowest cut-off, #, minus length: [#, #]  [#, #]  #
at its lowest cut-off, #, minus overlap: [#, #]  [#, #]  #
at its highest cut-off, #, minus length: [#, #]  [#, #]  #
at its highest cut-off, #, minus overlap: [#, #]  [#, #]  #

What tuning changes
nli-xsmall-tuned minus nli-xsmall: [#, #]  [#, #]  #
nli-xsmall-tuned minus nli-xsmall-exported: [#, #]  [#, #]  #

#. "Covered" marks that two AI readers from the same maker both accept
LIMIT
nli-xsmall: SHARE
nli-small: SHARE
nli-xsmall-tuned: SHARE
Check, at the cut-offs of nli-xsmall: SHARE
Check, at its lowest cut-off, #: SHARE
Check, at its highest cut-off, #: SHARE

#. How far two AI readers from the same maker agree
The same label for # of # pairs, kappa #

#. All scorers, by question
LIMIT
"""
SHARE = "[#, #]  [#, #]  # (# of #), or where the readers agree [#, #]  [#, #]  # (# of #)"


def test_the_order_is_fixed(saved: Path, root: Path) -> None:
    """Intervals before figures, checks after the main figures, and the goal at the end."""
    label(root, accepted=0.9)
    text = results.report(compare(saved))
    assert "Tuned models by machine: 11 on Linux aarch64, one, 7 on Linux aarch64, two." in text
    shown = re.sub(r"(?<![\w-])-?\d+(\.\d+)?", "#", text).replace("aarch#", "aarch64")
    wanted = ORDER.strip().replace("SHARE", SHARE).replace("LIMIT", results.LIMIT)
    assert shown.startswith(wanted)
    order = [line for line in text.splitlines() if re.match(r"\d\. ", line)]
    assert [line[0] for line in order] == list("12345")
    assert order[-1] == "5. What a model has to reach"
    last = text.split("5. What a model has to reach\n")[1]
    assert "at least 0.10 higher" in last
    assert "At least 80%" in last
    assert "at least 100" in last
    assert not re.search(r"\b(pass|passes|passed|fail|fails|failed)\b", text, re.IGNORECASE)


def test_every_share_and_difference_has_its_interval_in_front(saved: Path, root: Path) -> None:
    label(root, accepted=0.9)
    text = results.report(compare(saved))
    first = text.split("\n4. ")[0]
    for line in first.splitlines():
        for figure in re.finditer(r"  (-?\d\.\d{3})\b(?! *[,\]])", line):
            assert re.search(r"\]  $", line[: figure.start(1)]), line
    table = text.split("\n4. ")[1].split("\n5. ")[0].splitlines()
    rows = [line for line in table if line.startswith(("length", "overlap", "nli-"))]
    assert len(rows) == len(results.SCORERS)
    assert all(re.search(r"\[-?\d\.\d+, -?\d\.\d+\] -?\d\.\d{3} \| ", row) for row in rows)
    assert sum("(comparison only)" in row for row in rows) == 6


def test_the_goal_is_the_published_one() -> None:
    method = (Path(__file__).resolve().parents[2] / "docs/method.md").read_text(encoding="utf-8")
    goal = method.split("#### What the tuned model has to reach")[1].split("\n#### ")[0]
    text = re.sub(r"\s+", " ", goal)
    assert text.count(f"at least {results.MORE:.2f} higher") == 2
    assert f"at least {results.SHARE:.0%} of its" in text
    assert f"at least {results.LABELLED} of these marks" in text
    assert all(f"{level:.1%}".replace(".0%", "%") in text for level in results.LEVELS)


def test_it_runs_from_the_command_line(
    saved: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    assert results.main([str(saved)]) == 0
    shown = capsys.readouterr().out
    assert shown == results.report(compare(saved, results.RESAMPLES))
    assert f"{results.RESAMPLES} resamples" in shown
