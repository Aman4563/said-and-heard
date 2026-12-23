"""Combining points into a mark, and the marking schemes themselves."""

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from saidheard import data, scheme
from saidheard.scheme import Group, Item, Point, Scheme, SchemeError, combine, load_scheme

FOLDER = data.ROOT / "schemes"
IDS = [*data.question_ids("dev"), *data.question_ids("locked")]
NOT_SCHEMES = {"schema", "review", "frozen"}


def item(*names: str, lead: bool = False, units: int = 1) -> Item:
    return Item(tuple(Point(name, f"Says {name}.", units, name) for name in names), lead)


def made(*groups: Group, max_units: int) -> Scheme:
    return Scheme("made-up", "What is it?", max_units, groups)


def marked(made_scheme: Scheme, *names: str) -> float:
    return combine(made_scheme, {p.id: float(p.id in names) for p in made_scheme.points()})


ALL_OF_3 = made(Group("all", 3, (item("a"), item("b"), item("c"))), max_units=3)
ANY_4_OF_10 = made(Group("any", 4, tuple(item(name) for name in "abcdefghij")), max_units=4)
METHOD = made(Group("methods", 1, (item("method", "drawback", lead=True),)), max_units=2)
MIXED = made(
    Group("choice", 1, (item("a", "b", lead=True), item("c", units=2))),
    Group("rest", 1, (item("d"), item("e"))),
    max_units=2,
)
REASONS = made(
    Group("any 2", 1, tuple(item("choice", *two, lead=True) for two in ("ab", "ac", "bc"))),
    max_units=3,
)


# Combining


def test_all_of_three() -> None:
    assert marked(ALL_OF_3, "a", "b") == pytest.approx(2 / 3)


def test_any_four_of_ten() -> None:
    assert marked(ANY_4_OF_10, *"abcdef") == 1.0
    assert marked(ANY_4_OF_10, *"hij") == 0.75


def test_a_drawback_counts_only_with_its_method() -> None:
    assert marked(METHOD, "drawback") == 0.0
    assert marked(METHOD, "method") == 0.5
    assert marked(METHOD, "method", "drawback") == 1.0


def test_soft_values() -> None:
    assert combine(METHOD, {"method": 0.5, "drawback": 0.5}) == pytest.approx(0.375)


def test_a_group_takes_its_highest_items() -> None:
    two = made(Group("two", 1, (item("low"), item("high", units=3))), max_units=3)
    assert marked(two, "low") == pytest.approx(1 / 3)
    assert marked(two, "low", "high") == 1.0


def test_the_sum_is_capped() -> None:
    assert marked(MIXED, "c", "d") == 1.0


def test_one_lead_for_any_two_of_three_reasons() -> None:
    assert [point.id for point in REASONS.points()] == ["choice", "a", "b", "c"]
    assert marked(REASONS, "a", "b", "c") == 0.0
    assert marked(REASONS, "choice", "c") == pytest.approx(2 / 3)
    assert marked(REASONS, "choice", "b", "c") == 1.0
    assert marked(REASONS, "choice", "a", "b", "c") == 1.0


@pytest.mark.parametrize("made_scheme", [MIXED, REASONS])
def test_covering_more_never_lowers_a_mark(made_scheme: Scheme) -> None:
    names = [point.id for point in made_scheme.points()]
    for values in itertools.product((0.0, 0.5, 1.0), repeat=len(names)):
        covered = dict(zip(names, values, strict=True))
        mark = combine(made_scheme, covered)
        assert 0 <= mark <= 1
        for name in names:
            assert combine(made_scheme, covered | {name: 1.0}) >= mark


@pytest.mark.parametrize(
    "covered",
    [
        {"method": 1.0},
        {"method": 1.0, "drawback": 1.0, "other": 1.0},
        {"method": 1.0, "drawback": 1.1},
        {"method": -0.1, "drawback": 1.0},
        {"method": float("nan"), "drawback": 1.0},
    ],
)
def test_wrong_points_or_values_are_refused(covered: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        combine(METHOD, covered)


# Loading


def raw() -> dict[str, Any]:
    point = {"id": "a", "statement": "It is a.", "units": 1, "reference": "a"}
    group = {"about": "all", "need": 1, "items": [{"lead": False, "points": [point]}]}
    return {"question_id": "dhcp", "spoken": "What is it?", "max_units": 1, "groups": [group]}


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "schemes").mkdir()
    monkeypatch.setattr(scheme, "ROOT", tmp_path)
    return tmp_path


def put(root: Path, body: object, name: str = "dhcp") -> Path:
    path = root / f"schemes/{name}.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


def test_load(root: Path) -> None:
    put(root, raw() | {"note": "Why."})
    point = Point("a", "It is a.", 1, "a")
    groups = (Group("all", 1, (Item((point,), False),)),)
    assert load_scheme("dhcp") == Scheme("dhcp", "What is it?", 1, groups, "Why.")


def test_unknown_or_missing_scheme(root: Path) -> None:
    with pytest.raises(SchemeError, match="not a question"):
        load_scheme("../secrets")
    with pytest.raises(SchemeError, match="can't be read"):
        load_scheme("dhcp")


def broken(change: str) -> dict[str, Any]:
    body = raw()
    group = body["groups"][0]
    points = group["items"][0]["points"]
    if change == "need above the items":
        group["need"] = 2
    elif change == "need of 0":
        group["need"] = 0
    elif change == "repeated point counted twice":
        group["items"] *= 2
        group["need"] = 2
    elif change == "repeated point in another group":
        body["groups"] *= 2
    elif change == "repeated point in one item":
        points *= 2
    elif change == "one ID for two points":
        group["items"].append({"lead": False, "points": [points[0] | {"statement": "It is b."}]})
    elif change == "four points":
        points += [points[0] | {"id": name} for name in "bcd"]
    elif change == "no points":
        points.clear()
    elif change == "lead alone":
        group["items"][0]["lead"] = True
    elif change == "units not whole":
        points[0]["units"] = 0.5
    elif change == "units true":
        points[0]["units"] = True
    elif change == "empty statement":
        points[0]["statement"] = " "
    elif change == "extra key":
        points[0]["grade"] = 1
    elif change == "full marks out of reach":
        body["max_units"] = 2
    elif change == "another question":
        body["question_id"] = "udp-tcp"
    elif change == "no groups":
        body["groups"] = []
    return body


@pytest.mark.parametrize(
    "change",
    [
        "need above the items",
        "need of 0",
        "repeated point counted twice",
        "repeated point in another group",
        "repeated point in one item",
        "one ID for two points",
        "four points",
        "no points",
        "lead alone",
        "units not whole",
        "units true",
        "empty statement",
        "extra key",
        "full marks out of reach",
        "another question",
        "no groups",
    ],
)
def test_a_broken_scheme_is_refused(root: Path, change: str) -> None:
    assert json.dumps(broken(change)) != json.dumps(raw())
    put(root, broken(change))
    with pytest.raises(SchemeError, match="dhcp"):
        load_scheme("dhcp")


def test_a_scheme_changed_after_the_freeze_is_refused(root: Path) -> None:
    path = put(root, raw())
    put(root, {"dhcp": hashlib.sha256(path.read_bytes()).hexdigest()}, "frozen")
    load_scheme("dhcp")
    put(root, raw() | {"spoken": "What is DHCP?"})
    with pytest.raises(SchemeError, match="frozen"):
        load_scheme("dhcp")
    put(root, {}, "frozen")
    with pytest.raises(SchemeError, match="frozen"):
        load_scheme("dhcp")


# The schemes


def test_one_scheme_per_question() -> None:
    names = {path.stem for path in FOLDER.glob("*.json")} - NOT_SCHEMES
    assert names == set(IDS)


@pytest.mark.parametrize("name", IDS)
def test_scheme_follows_the_schema_and_layout(name: str) -> None:
    schema = json.loads((FOLDER / "schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    text = (FOLDER / f"{name}.json").read_text(encoding="utf-8")
    body = json.loads(text)
    jsonschema.Draft202012Validator(schema).validate(body)
    # The freeze is by hash, so there is one way to write a file.
    assert text == json.dumps(body, indent=2, ensure_ascii=False) + "\n"


@pytest.mark.parametrize("name", IDS)
def test_scheme_marks(name: str) -> None:
    loaded = load_scheme(name)
    names = [point.id for point in loaded.points()]
    for order in (names, names[::-1]):
        covered = dict.fromkeys(names, 0.0)
        marks = [combine(loaded, covered)]
        for point in order:
            covered[point] = 1.0
            marks.append(combine(loaded, covered))
        assert marks[0] == 0.0
        assert marks[-1] == 1.0
        assert marks == sorted(marks)


def test_every_reference_phrase_is_in_the_reference_answer(saf: None) -> None:
    references = {name: plain(text) for name, text in data.references().items()}
    assert list(references) == IDS
    missing = [
        f"{name}/{point.id}: {point.reference!r}"
        for name in IDS
        for point in load_scheme(name).points()
        if plain(point.reference) not in references[name]
    ]
    assert missing == []


def plain(text: str) -> str:
    """Runs of spaces and line breaks count as one space. Nothing else is changed."""
    return " ".join(text.split())


def test_frozen_schemes_are_unchanged() -> None:
    frozen = json.loads((FOLDER / "frozen.json").read_text(encoding="utf-8"))
    assert list(frozen) == IDS
    for name, digest in frozen.items():
        assert hashlib.sha256((FOLDER / f"{name}.json").read_bytes()).hexdigest() == digest


def test_every_scheme_is_reviewed() -> None:
    review = json.loads((FOLDER / "review.json").read_text(encoding="utf-8"))
    assert list(review) == IDS
    for name, entry in review.items():
        assert entry.keys() == {"differences", "reworded"}, name
        for difference in entry["differences"]:
            assert difference.keys() == {"about", "writer", "reader", "chosen", "why", "won"}, name
            assert difference["about"] in {"points", "need", "credits", "dependencies"}, name
            assert difference["won"] in {"writer", "reader", "both", "neither"}, name
            assert all(text.strip() for text in difference.values()), name
        for change in entry["reworded"]:
            assert change.keys() == {"point", "why"}, name
            assert change["point"] in {point.id for point in load_scheme(name).points()}, name
