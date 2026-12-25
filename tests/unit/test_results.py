"""The comparison of scorers, on made-up answers, marks and labels."""

import hashlib
import json
import random
import re
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy
import pytest
from made_up import SCHEMES, commit

from saidheard import data, marks, pairs, results, tune
from saidheard.scheme import combine
from saidheard.score import Evidence, Found
from saidheard.stats import rank_agreement, spearman, weighted_kappa

EACH = 24
"""Made-up answers to every question."""
TCP = ("tcp-phases-a", "tcp-phases-b")
"""The two questions that count as one."""
RUN, MADE_BY = "51600000001", "c" * 40
"""The run on GitHub's machines and the commit that the marks say they come from."""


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
    tune.EXPORTED: (0.1, 10),
    f"{tune.TUNED}-s1": (0.7, 6),
    f"{tune.TUNED}-s2": (0.7, 7),
    f"{tune.TUNED}-s3": (0.7, 8),
    tune.TUNED: (0.8, 9),
}
MACHINE = "Linux aarch64, "
FITS = {
    f"f{1 + i % 6}-s{1 + i // 6}": {
        "machine": f"{MACHINE}{'one' if i < 11 else 'two'}",
        "run": f"{RUN}/{1 + i % 2}",
    }
    for i in range(18)
}
"""The 18 tuned models. A job that failed may have run again, in a second attempt."""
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
    """What a file says about where its marks come from."""
    made = {
        "comparison_only": name not in (*marks.SCORERS, tune.TUNED),
        "machine": f"{MACHINE}one",
        "libraries": {"python": "3.12.1"},
        "commit": MADE_BY,
        "marked_by": MADE_BY,
    }
    if not name.startswith(tune.TUNED):
        return {**made, "run": f"{RUN}/1"}
    seed = name.removeprefix(tune.TUNED)
    return {**made, "fits": {fit: one for fit, one in FITS.items() if fit.endswith(seed)}}


@pytest.fixture
def saved(root: Path, bodies: dict[str, dict[str, Any]], monkeypatch: pytest.MonkeyPatch) -> Path:
    """All that has to be there, committed: the list of the marks' hashes, all pairs, all labels."""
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
    """Labels for all pairs, joined and committed. The readers disagree on every tenth."""
    luck = random.Random(0)
    one, two = root / ".cache/one.json", root / ".cache/two.json"
    said = []
    for pair in (*pairs.read(), *pairs.read(pairs.MORE_PATH)):
        yes = luck.random() < accepted
        said.append((pair.number, yes, yes and pair.number % 10 != 0))
    one.write_text(json.dumps([{"pair": number, "covered": yes} for number, yes, _ in said]))
    two.write_text(json.dumps([{"pair": number, "covered": yes} for number, _, yes in said]))
    pairs.join([one], [two])
    commit(root)


def compare(
    folder: Path, times: int = 400, change: Mapping[str, dict[str, Any]] | None = None
) -> results.Comparison:
    """The whole comparison. `change` replaces parts of a scorer, by its name."""
    first = {pair.key for pair in FIRST}
    scorers = [
        replace(one, **(change or {}).get(one.name, {}))
        for one in results.read_all(folder, answers(), SCHEMES)
    ]
    return results.Comparison(scorers, answers(), SCHEMES, pairs.read_labels(), first, times)


def relist(folder: Path, name: str, made: dict[str, Any], body: dict[str, Any]) -> None:
    """Replaces a scorer's marks and their entry in the list, as if they had always been so."""
    path = data.ROOT / marks.SEAL
    seal = {**json.loads(path.read_text()), name: marks.write(folder, name, made, body)}
    path.write_text(json.dumps(seal))


@pytest.fixture
def refused(saved: Path, root: Path, capsys: pytest.CaptureFixture[str]) -> Callable[[str], None]:
    """Commits what is there and checks that the comparison says nothing but this one sentence."""

    def check(message: str) -> None:
        commit(root)
        capsys.readouterr()
        assert results.main([str(saved)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err.startswith("saidheard: ")
        assert captured.err.count("\n") == 1
        assert message in captured.err

    return check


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


def test_the_95_and_the_98_percent_interval_are_that_wide() -> None:
    samples = numpy.arange(1001.0)
    assert results.both_intervals(samples) == ("[25.000000, 975.000000]  [8.500000, 991.500000]")


def test_a_figure_just_under_a_limit_does_not_look_as_if_it_reached_it() -> None:
    assert results.shown(0.099698) == "0.099698"
    assert results.shown(0.100194) == "0.100194"
    assert results.shown(-0.0000004) == "-0.000000"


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


def test_a_question_that_is_drawn_twice_gets_new_answers_each_time() -> None:
    """Of two answers, a resample has both or one of them twice, each half the time."""
    grades = {name: [0.0, 1.0] for name in "ab"}
    samples = results.resampled({"right": grades}, grades, [["a"], ["b"]], 4000)["right"]
    # Both answers agree with the grades, 1, and one answer twice says nothing, 0. The mean of two
    # draws is a half in half of the resamples. If the draws were alike, only in a quarter.
    for wanted, share in ((0, 0.25), (0.5, 0.5), (1, 0.25)):
        assert (samples == wanted).mean() == pytest.approx(share, abs=0.04)
    # For a share: no "yes" in four draws. If a second draw were like the first, it would be 0.16.
    none = results.resampled_share([[[True, False]], [[True, False]]], 4000) == 0
    assert none.mean() == pytest.approx(1 / 16, abs=0.02)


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
    nothing = "[0.000000, 0.000000]"
    assert made.more("overlap", "overlap") == f"{nothing}  {nothing}  0.000000"
    again = compare(saved)
    assert made.more(tune.TUNED, "length") == again.more(tune.TUNED, "length")
    wide = made.more(tune.TUNED, "length").split("  ")
    assert ends(wide[1])[0] <= ends(wide[0])[0] <= ends(wide[0])[1] <= ends(wide[1])[1]


def test_the_checks_use_the_marks_they_name(saved: Path) -> None:
    cutoffs = {str(fold): 0.1 + fold / 10 for fold in range(1, 7)}
    made = compare(saved, times=20, change={tune.TUNED: {"cutoffs": cutoffs}})
    model, start = made.scorers[tune.TUNED], made.scorers[tune.START]
    checks = {check.label.split(",")[0]: check for check in made.checks[tune.TUNED]}
    assert list(checks) == [
        "without a cut-off",
        f"at the cut-offs of {tune.START}",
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
        f"at the cut-offs of {tune.START}": lambda one: at(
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
    assert f"{both / count:.6f} ({both} of {count})" in text
    low, high = map(float, re.findall(r"[\d.]+", text)[:2])
    assert low < both / count < high < 1
    assert text.endswith(f"1.000000 ({both} of {both})")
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


def test_every_pair_needs_a_label(saved: Path, root: Path, refused: Callable[[str], None]) -> None:
    """Nothing is shown before all labels are there."""
    path = root / pairs.LABELS
    whole = json.loads(path.read_text())
    path.write_text(json.dumps({**whole, "labels": whole["labels"][:-1]}))
    refused("the labels are not for exactly the pairs that were drawn")
    path.unlink()
    refused(f"{pairs.LABELS} is not there yet")
    (root / pairs.MORE_PATH).unlink()
    refused(f"{pairs.MORE_PATH} is not there yet")


def test_a_model_whose_pairs_have_no_label_is_refused(saved: Path) -> None:
    scorers, first = results.read_all(saved, answers(), SCHEMES), {pair.key for pair in FIRST}
    with pytest.raises(results.ResultsError, match="nli-xsmall: 2 pairs have no label"):
        results.Comparison(scorers, answers(), SCHEMES, pairs.read_labels()[2:], first, 20)


def test_too_few_labelled_marks_give_no_share(saved: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    made = compare(saved, times=20)
    monkeypatch.setattr(results, "LABELLED", 10_000)
    section = results.report(made).split("\n2. ")[1].split("\n3. ")[0]
    assert re.search(rf"{tune.TUNED}: no share, as only \d+ of 10000 labelled marks", section)
    assert "Check" not in section
    assert "[" not in section


# The files and the text


def test_a_file_that_is_not_the_listed_one_is_refused(
    saved: Path, refused: Callable[[str], None]
) -> None:
    path = saved / f"{tune.TUNED}.json"
    path.write_text(path.read_text().replace('"mark": 0', '"mark": 1', 1))
    refused(f"{tune.TUNED}: the file whose hash is listed is not in")


def test_every_scorer_has_to_be_there(
    saved: Path, root: Path, refused: Callable[[str], None]
) -> None:
    path = root / marks.SEAL
    seal = json.loads(path.read_text())
    assert set(seal) == set(results.SCORERS)
    del seal["nli-small-typed"], seal[f"{tune.TUNED}-s3"]
    path.write_text(json.dumps(seal))
    refused(f"no marks yet for nli-small-typed, {tune.TUNED}-s3")
    path.unlink()
    refused(f"{marks.SEAL} is not there")


OTHER_RUN, OTHER_COMMIT = "51600000002/1", "d" * 40
MIXED: dict[str, tuple[str, dict[str, Any], str]] = {
    "another machine": ("overlap", {"machine": "Darwin arm64, one"}, "different types of machine"),
    "another library": (
        "overlap",
        {"libraries": {"python": "3.12.2"}},
        "different versions of a library",
    ),
    "a comparison": ("overlap", {"comparison_only": True}, "listed as a comparison only"),
    "a scorer from another run": ("overlap", {"run": OTHER_RUN}, "one run and one commit"),
    "a tuned model from another run": (
        tune.TUNED,
        {"fits": {**FITS, "f4-s2": {**FITS["f4-s2"], "run": OTHER_RUN}}},
        "one run and one commit",
    ),
    "a scorer of the first attempt": (
        "nli-xsmall",
        {
            "run": "51662440922/1",
            "commit": "2c0340adc85efc46023b700c511920f416cb0bee",
            "marked_by": "2c0340adc85efc46023b700c511920f416cb0bee",
        },
        "one run and one commit",
    ),
    "a scorer that names no run": ("nli-small", {"run": None}, "one run and one commit"),
    "a scorer from another commit": ("length", {"commit": OTHER_COMMIT}, "one run and one commit"),
    "marks that were saved at another commit": (
        "nli-xsmall",
        {"marked_by": OTHER_COMMIT},
        "one run and one commit",
    ),
}


@pytest.mark.parametrize("change", MIXED)
def test_marks_that_do_not_belong_together_are_refused(
    saved: Path, bodies: dict[str, dict[str, Any]], refused: Callable[[str], None], change: str
) -> None:
    name, changed, message = MIXED[change]
    relist(saved, name, {**head(name), **changed}, bodies[name])
    refused(message)


def test_marks_from_no_run_at_all_are_refused(
    saved: Path, bodies: dict[str, dict[str, Any]], refused: Callable[[str], None]
) -> None:
    """The marks that count were made on GitHub's machines, not on somebody's own."""
    for name, body in bodies.items():
        own = head(name)
        if "fits" in own:
            own["fits"] = {fit: {**one, "run": None} for fit, one in own["fits"].items()}
        else:
            own["run"] = None
        relist(saved, name, own, body)
    pairs.write_more(saved)
    label(data.ROOT)
    refused("the marks name no run on GitHub's machines")


def test_only_committed_files_count(
    saved: Path, root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Otherwise nobody could see later which labels a result came from."""

    def says(message: str) -> bool:
        capsys.readouterr()
        done = results.main([str(saved)])
        captured = capsys.readouterr()
        return done == 1 and captured.out == "" and message in captured.err

    path = root / pairs.LABELS
    whole = path.read_text()
    path.write_text(whole.replace("true", "false", 1))
    assert says("commit or remove your changes")
    path.write_text(whole)
    (root / "notes.txt").write_text("a new file")
    assert says("commit or remove your changes")
    (root / "notes.txt").unlink()
    # Git doesn't report a file that it was told to ignore.
    (root / ".git/info/exclude").write_text(f"{pairs.LABELS}\n")
    subprocess.run(["git", "-C", root, "rm", "-q", "--cached", pairs.LABELS], check=True)
    commit(root)
    assert says(f"{pairs.LABELS} is not committed")
    # It says so before it reads any marks.
    (saved / "length.json").unlink()
    assert says(f"{pairs.LABELS} is not committed")


def test_labels_from_another_run_are_refused(
    saved: Path, root: Path, refused: Callable[[str], None]
) -> None:
    """A second run gives other marks and pairs, but its pairs have the same numbers."""
    before = [pair.number for pair in pairs.read(pairs.MORE_PATH)]
    other = marks.window_marks(evidence(0.8, 99), answers(), SCHEMES)
    relist(saved, tune.TUNED, head(tune.TUNED), other)
    refused("the pairs were drawn from other marks")
    pairs.write_more(saved)
    after = [pair.number for pair in pairs.read(pairs.MORE_PATH)]
    assert set(after) & set(before)
    refused("the labels were made for other pairs")
    label(root)
    assert results.main([str(saved)]) == 0


@pytest.mark.parametrize("path", [marks.SEAL, pairs.PATH, pairs.MORE_PATH, pairs.LABELS])
def test_a_committed_file_that_was_cut_off_is_refused_in_one_sentence(
    saved: Path, root: Path, refused: Callable[[str], None], path: str
) -> None:
    whole = (root / path).read_text()
    (root / path).write_text(whole[: len(whole) // 2])
    refused(f"{path} is damaged")


@pytest.mark.parametrize("said", ["yes", 1, None])
def test_a_label_is_yes_or_no(
    saved: Path, root: Path, refused: Callable[[str], None], said: object
) -> None:
    path = root / pairs.LABELS
    whole = json.loads(path.read_text())
    whole["labels"][3]["two"] = said
    path.write_text(json.dumps(whole))
    refused("a label is neither true nor false")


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
    saved: Path, bodies: dict[str, dict[str, Any]], refused: Callable[[str], None], change: str
) -> None:
    """The list comes from the same machine as the marks. So a matching hash is not enough."""
    make, message = CHANGES[change]
    body = json.loads(json.dumps(bodies[tune.TUNED]))
    make(body)
    relist(saved, tune.TUNED, head(tune.TUNED), body)
    refused(message)


@pytest.mark.parametrize("damage", ["missing", "cut off", "empty"])
def test_a_marks_file_that_is_not_whole_is_refused(
    saved: Path, refused: Callable[[str], None], damage: str
) -> None:
    path = saved / "length.json"
    if damage == "missing":
        path.unlink()
    else:
        path.write_text(path.read_text()[: 0 if damage == "empty" else 5000])
    refused("length: the file whose hash is listed is not in")


def test_the_number_of_words_has_to_be_that_of_the_answers(
    saved: Path, refused: Callable[[str], None]
) -> None:
    body = marks.length_marks(answers())
    body["answers"][0]["words"] += 1
    relist(saved, "length", head("length"), body)
    refused("length: a mark doesn't follow from its answer")


def test_only_the_newly_tuned_model_is_judged(saved: Path) -> None:
    """The untuned models are shown, as the differences are measured against them."""
    text = results.report(compare(saved, times=20))
    goal = text.split("5. What a model has to reach\n")[1].splitlines()
    assert goal[0] == (
        "Only nli-small-tuned is judged here. nli-xsmall and nli-small were judged by the first "
        "comparison, and that result stands; they are shown because differences are measured "
        "against them."
    )
    assert "nli-xsmall minus length:" in text


def test_the_further_attempt_has_files_of_its_own() -> None:
    """Only the first 200 pairs are shared. What the first attempt rests on is not written over."""
    first = {"eval/marks.lock.json", "eval/labels/more-pairs.json", "eval/labels/labels.json"}
    assert not first & set(results.USED)
    assert pairs.PATH == "eval/labels/base-pairs.json"
    assert set(results.USED) == {marks.SEAL, pairs.PATH, pairs.MORE_PATH, pairs.LABELS}


# Every figure again, worked out in another way

SPREAD = {tune.TUNED: {"cutoffs": {str(fold): fold / 10 for fold in range(1, 7)}}}
"""Another cut-off for every fold. So no two checks look at the same marks."""


def worked_out(values: results.Values, grades: results.Values) -> float:
    """The rank agreement. Eight questions count once, and the two about TCP half each."""
    each = {name: spearman(values[name], grades[name]) for name in data.ranked("dev")}
    return sum(one * (0.5 if name in TCP else 1) for name, one in each.items()) / 9


def section(comparison: results.Comparison, number: int) -> list[str]:
    """The lines of one part of the text, without its heading."""
    return re.split(r"\n\n(?=\d\. )", results.report(comparison))[number].splitlines()[1:]


def test_the_two_tcp_questions_count_as_one(saved: Path) -> None:
    """A scorer that is right about these two and says nothing else gets a ninth, not a fifth."""
    right = {one.id: one.grade if one.question_id in TCP else 0 for one in answers()}
    made = compare(saved, times=4000, change={"length": {"marks": right}})
    assert made.agreement("length") == pytest.approx(1 / 9)
    assert made.samples["length"].mean() == pytest.approx(1 / 9, abs=0.01)
    # The same for a share: one of the two questions always gets a yes, the other never.
    some = [pairs.Pair(i, TCP[i % 2], "a-point", f"answer {i}") for i in range(20)]
    labels = [pairs.Label(one, one.number % 2 == 0, one.number % 2 == 0) for one in some]
    assert made._share(labels).startswith("[0.500000, 0.500000]")


def test_every_difference_shows_its_own_figure_and_intervals(
    saved: Path, bodies: dict[str, dict[str, Any]]
) -> None:
    made = compare(saved, change=SPREAD)
    ids = {name: [one.id for one in made.answers if one.question_id == name] for name in SCHEMES}
    grade = {one.id: one.grade for one in answers()}
    assert made.grades == {name: [grade[one] for one in some] for name, some in ids.items()}
    for name, body in bodies.items():
        own = {one["answer_id"]: one.get("mark", one.get("words")) for one in body["answers"]}
        assert made.values[name] == {q: [own[one] for one in some] for q, some in ids.items()}
    wanted = {
        f"{name} minus {simple}": (name, simple)
        for name in pairs.MODELS
        for simple in ("length", "overlap")
    }
    for check, overlap in zip(
        made.checks[tune.TUNED], ["overlap without a cut-off", *["overlap"] * 3], strict=True
    ):
        for simple in ("length", overlap):
            wanted[f"{check.label}, minus {simple}"] = (check.model, simple)
    for start in (tune.START, tune.EXPORTED):
        wanted[f"{tune.TUNED} minus {start}"] = (tune.TUNED, start)

    shown = dict(line.split(": ") for line in section(made, 1) if ": [" in line)
    assert list(shown) == list(wanted)
    for label, (one, other) in wanted.items():
        samples = made.samples[one] - made.samples[other]
        figure = worked_out(made.values[one], made.grades)
        figure -= worked_out(made.values[other], made.grades)
        assert shown[label] == f"{results.both_intervals(samples)}  {figure:.6f}"
    assert len(set(shown.values())) == len(shown), "a mix-up of two equal lines would not show"


def test_every_share_counts_the_marks_at_its_own_cut_offs(saved: Path, root: Path) -> None:
    label(root, accepted=0.8)
    made = compare(saved, change=SPREAD)
    wanted = {name: (name, made.scorers[name].cutoffs) for name in pairs.MODELS}
    for text, own in (
        (f"at the cut-offs of {tune.START}", made.scorers[tune.START].cutoffs),
        ("at its lowest cut-off, 0.10", dict.fromkeys("123456", 0.1)),
        ("at its highest cut-off, 0.60", dict.fromkeys("123456", 0.6)),
    ):
        wanted[f"Check, {text}"] = (tune.TUNED, own)

    shown = dict(line.split(": ") for line in section(made, 2)[1:])
    assert list(shown) == list(wanted)
    first = {pair.key for pair in FIRST}
    fold_of = {name: str(fold) for fold, names in data.folds().items() for name in names}
    for text, (name, own) in wanted.items():
        model = made.scorers[name]
        drawn = {*first, *pairs.drawn_for(model.covered, first)}
        counted = [
            one
            for one in pairs.read_labels()
            if one.pair.key in drawn
            and model.chances[one.pair.answer_id][one.pair.point_id]
            >= own[fold_of[one.pair.question_id]]
        ]
        agreed = [one for one in counted if one.one == one.two]
        figures = [
            f"{sum(one.one and one.two for one in some) / len(some):.6f} "
            f"({sum(one.one and one.two for one in some)} of {len(some)})"
            for some in (counted, agreed)
        ]
        assert re.findall(r"\]  (\d\.\d+ \(\d+ of \d+\))", shown[text]) == figures
    assert len(set(shown.values())) == len(shown), "a mix-up of two equal lines would not show"


def test_a_check_without_a_labelled_mark_says_so(saved: Path) -> None:
    """It doesn't point the same way then, however good the other figures are."""
    made = compare(saved, times=20)
    checks = [
        replace(one, cutoffs=dict.fromkeys(one.cutoffs, 2.0)) if one.cutoffs else one
        for one in made.checks[tune.TUNED]
    ]
    made.checks[tune.TUNED] = checks
    lines = [line for line in section(made, 2) if line.startswith("Check, ")]
    nothing = "no labelled mark"
    assert [line.split(": ")[1] for line in lines] == [
        f"{nothing}, or where the readers agree {nothing}"
    ] * 3


def test_the_readers_agreement_is_cohens_kappa(saved: Path, root: Path) -> None:
    label(root, accepted=0.7)
    made = compare(saved, times=20)
    count = len(made.labels)
    same = sum(one.one == one.two for one in made.labels)
    one, two = (sum(getattr(x, who) for x in made.labels) / count for who in ("one", "two"))
    chance = one * two + (1 - one) * (1 - two)
    kappa = (same / count - chance) / (1 - chance)
    assert 0.5 < kappa < 0.95
    assert section(made, 3) == [
        f"The same label for {same} of {count} pairs, kappa {kappa:.6f}",
    ]


def test_the_table_shows_every_scorers_own_figures(saved: Path) -> None:
    made = compare(saved)
    rows = [line.split(" | ") for line in section(made, 4) if " | " in line][1:]
    assert [row[0].removesuffix(" (comparison only)") for row in rows] == list(results.SCORERS)
    grades = [grade for some in made.grades.values() for grade in some]
    for name, (_, *each, mean, kappa) in zip(results.SCORERS, rows, strict=True):
        own = made.values[name]
        assert each == [f"{spearman(own[q], made.grades[q]):.6f}" for q in data.ranked("dev")]
        interval = results.interval(made.samples[name], 0.95)
        assert mean == f"{interval} {worked_out(own, made.grades):.6f}"
        flat = [mark for name in made.grades for mark in own[name]]
        assert kappa == ("-" if name == "length" else f"{weighted_kappa(flat, grades):.6f}")


# The text


ORDER = """
All marks come from run # on GitHub's machines, at commit HASH.
SHA-256 of eval/labels/labels-further.json: HASH
This comparison was made at commit HASH.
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
nli-small-tuned minus length: [#, #]  [#, #]  #
nli-small-tuned minus overlap: [#, #]  [#, #]  #

Checks for nli-small-tuned
without a cut-off, minus length: [#, #]  [#, #]  #
without a cut-off, minus overlap without a cut-off: [#, #]  [#, #]  #
at the cut-offs of nli-small, minus length: [#, #]  [#, #]  #
at the cut-offs of nli-small, minus overlap: [#, #]  [#, #]  #
at its lowest cut-off, #, minus length: [#, #]  [#, #]  #
at its lowest cut-off, #, minus overlap: [#, #]  [#, #]  #
at its highest cut-off, #, minus length: [#, #]  [#, #]  #
at its highest cut-off, #, minus overlap: [#, #]  [#, #]  #

What tuning changes
nli-small-tuned minus nli-small: [#, #]  [#, #]  #
nli-small-tuned minus nli-small-exported: [#, #]  [#, #]  #

#. "Covered" marks that two AI readers from the same maker both accept
LIMIT
nli-xsmall: SHARE
nli-small: SHARE
nli-small-tuned: SHARE
Check, at the cut-offs of nli-small: SHARE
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
    shown = re.sub(r"\b([0-9a-f]{64}|[0-9a-f]{40})\b", "HASH", text)
    shown = re.sub(r"(?<![\w-])-?\d+(\.\d+)?", "#", shown).replace("aarch#", "aarch64")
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


def test_the_text_names_the_run_both_commits_and_the_labels(saved: Path, root: Path) -> None:
    text = results.report(compare(saved, times=20)).splitlines()
    labels = hashlib.sha256((root / pairs.LABELS).read_bytes()).hexdigest()
    assert text[:3] == [
        f"All marks come from run {RUN} on GitHub's machines, at commit {MADE_BY}.",
        f"SHA-256 of {pairs.LABELS}: {labels}",
        f"This comparison was made at commit {marks.commit()}.",
    ]


def test_every_share_and_difference_has_its_interval_in_front(saved: Path, root: Path) -> None:
    label(root, accepted=0.9)
    text = results.report(compare(saved))
    first = text.split("\n4. ")[0]
    for line in first.splitlines():
        for figure in re.finditer(r"  (-?\d\.\d+)\b(?! *[,\]])", line):
            assert re.search(r"\]  $", line[: figure.start(1)]), line
    table = text.split("\n4. ")[1].split("\n5. ")[0].splitlines()
    rows = [line for line in table if line.startswith(("length", "overlap", "nli-"))]
    assert len(rows) == len(results.SCORERS)
    assert all(re.search(r"\[-?\d\.\d+, -?\d\.\d+\] -?\d\.\d+ \| ", row) for row in rows)
    assert sum("(comparison only)" in row for row in rows) == 6


def test_the_goal_is_the_published_one() -> None:
    method = (Path(__file__).resolve().parents[2] / "docs/method.md").read_text(encoding="utf-8")
    goal = method.split("#### What the tuned model has to reach")[1].split("\n#### ")[0]
    text = re.sub(r"\s+", " ", goal)
    assert f"{results.RESAMPLES:,} resamples with the seed {results.SEED}" in text
    shown = " ".join(results._goal())
    for said in (
        f"both differences are at least {results.MORE:.2f}",
        f"both {results.LEVELS[0]:.0%} intervals lie above zero and, at other cut-offs",
        f'both accept at least {results.SHARE:.0%} of the "covered" marks that they',
        "however many are left. If none is left",
        "result is undecided",
    ):
        assert said.lower() in shown.lower()
        assert said.lower() in text.lower()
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
