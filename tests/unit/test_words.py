"""The words that scorers read. Each case is an input and exactly what comes out."""

import unicodedata
from itertools import pairwise

import pytest

from saidheard import data
from saidheard.windows import forms, quote, windows
from saidheard.words import normalise

CASES = {
    # Capitals and punctuation
    "Slow-Start: the CWND, (then) stops!": "slow start the cwnd then stops",
    "": "",
    " ... \u2013 ?!": "",
    # Apostrophes join, whichever sign is used; quotation marks don't
    "don't don\u2019t don\u00b4t don`t dont": "dont dont dont dont dont",
    "the packet's 'ack' stations'": "the packets ack stations",
    # Hyphens and underscores separate
    "a three-way hand-shake, ss_thresh": "a three way hand shake ss thresh",
    # Decimals and grouped numbers
    "1.5 802.3 192.168.0.1": "1.5 802.3 192.168.0.1",
    "only .5 bit": "only 0.5 bit",
    "0,5 bit and 0,00112s": "0.5 bit and 0.00112 s",
    "10,000 or 1,234,567 bytes": "10000 or 1234567 bytes",
    "segments 11,22,44": "segments eleven 22 44",
    "bits 0,1": "bits zero one",
    "It ends at 15. 20 more.": "it ends at 15 20 more",
    # Numbers and units
    "10Mb/s = 10 Mbit/s": "ten mb per s equals ten mbit per s",
    "3000m, 51.2\u00b5s, 5.12km": "3000 m 51.2 \u03bcs 5.12 km",
    "100 Mb / s and 0.5bit/Baud": "100 mb per s and 0.5 bit per baud",
    "IPv6, 802.11ac, 10x, B8ZS": "ipv6 802.11ac 10x b8zs",
    # Digits up to twelve sound like the word
    "Phase 1 of 2, 12 and 13, 0": "phase one of two twelve and 13 zero",
    "the 1st, 2nd and 3rd": "the first second and third",
    # Slashes
    "CSMA/CD and/or 50/50 0/1s": "csma cd and or 50 50 zero 1s",
    "cwnd / 2, ss_thresh/2": "cwnd divided by two ss thresh divided by two",
    "HTTP/2 and 10.0.0.0/24": "http two and 10.0.0.0 24",
    "to 1/2 cwnd, 1/10 of it": "to one half cwnd one tenth of it",
    "1/10th or 1/4th": "one tenth or one quarter",
    "phase 1/2 or 1/2/2020": "phase one two or one two 2020",
    # Symbols
    "cwnd=1 a == b": "cwnd equals one a equals b",
    "cwnd >= 5, a<=b, a \u2264 b": (
        "cwnd greater than or equal to five a less than or equal to b a less than or equal to b"
    ),
    "a != b, a \u2260 b": "a not equal to b a not equal to b",
    "cwnd < ss_thresh > 3": "cwnd less than ss thresh greater than three",
    "a -> b => c --> d \u2192 e": "a b c d e",
    "1->2->4": "one two four",
    "> quoted <b>bold</b>": "quoted b bold b",
    "cwnd + 1, i+1, (+1), cwnd++": "cwnd plus one i plus one plus one cwnd plus plus",
    "cwnd * 0.5, 2*RTT, 2 \u00d7 3": "cwnd times 0.5 two times rtt two times three",
    "wait * A is **bold**": "wait a is bold",
    "2^k, 10^-6, 6.4x10^7": (
        "two to the power of k ten to the power of minus six 6.4 times ten to the power of seven"
    ),
    "50% & more, 5 %": "50 percent and more five percent",
    "~10 | 20 \u00a7 3 \u2026 \u25cb": "ten 20 three",
    # Unicode
    "\U0001d413\U0001d402\U0001d40f \uff34\uff23\uff30": "tcp tcp",
    "gr\u00f6\u00dfe gro\u0308\u00dfe \u05de\u03b1": "gr\u00f6\u00dfe gr\u00f6\u00dfe \u05de\u03b1",
    "e\ufb03cient con\u00adnection\ufeff": "efficient connection",
    "10\u00b2 \u00bd 1\u00bd": "ten two one half one one half",
    # Line breaks, bullets and list marks
    "Phases:\n1. Slow start\n2) Avoid\n(3) End": "phases slow start avoid end",
    "* one\r\n- two\n+ three\n\u2022 four": "one two three four",
    "a) fast\nb. slow\n-1- begin": "fast slow begin",
    "-3-phased\n(1) and (2) can't": "three phased one and two cant",
    "They are 1) fast 2) cheap": "they are fast cheap",
    "(in phase 1 or 2) it": "in phase one or two it",
    "1.5 bits\n2.5 bits": "1.5 bits 2.5 bits",
    "tabs\tand\u00a0spaces": "tabs and spaces",
    "1.Unconfirmed": "unconfirmed",
    "1. 3 users": "three users",
    # Dotted abbreviations
    "e.g. this, i.e. that, E.g this": "eg this ie that eg this",
    "loss.Then": "loss then",
}


@pytest.mark.parametrize("text", CASES)
def test_rules(text: str) -> None:
    assert " ".join(forms(text)) == CASES[text]


READING = {
    "don't DOESN'T": "don't doesn't",
    "dont doesnt isnt wasnt wouldnt im": "don't doesn't isn't wasn't wouldn't i'm",
    "cant wont were well its id lets": "cant wont were well its id lets",
    "can't won't it's we're": "can't won't it's we're",
    "the packet's ack stations'": "the packets ack stations",
    "ss_thresh = cwnd/2": "ss thresh equals cwnd divided by two",
    "CSMA/CD doesn't": "csma cd doesn't",
}


@pytest.mark.parametrize("text", READING)
def test_reading_keeps_a_contractions_apostrophe(text: str) -> None:
    assert " ".join(word.read for word in normalise(text)) == READING[text]


@pytest.mark.parametrize("text", READING)
def test_matching_still_ignores_apostrophes(text: str) -> None:
    # The match form drops every apostrophe, so "dont" and "don't" are one word.
    read = READING[text]
    assert forms(text) == forms(read) == forms(read.replace("'", ""))


@pytest.mark.parametrize("text", CASES)
def test_doing_it_twice_changes_nothing(text: str) -> None:
    once = forms(text)
    assert forms(" ".join(once)) == once


@pytest.mark.parametrize("text", CASES)
def test_every_word_knows_its_place(text: str) -> None:
    words = normalise(text)
    for one, two in pairwise(words):
        assert one.end <= two.start or (one.start, one.end) == (two.start, two.end)
    assert all(text[w.start : w.end].strip() for w in words)


@pytest.mark.parametrize(
    ("text", "words", "originals"),
    [
        ("Don\u2019t STOP", ["dont", "stop"], ["Don\u2019t", "STOP"]),
        ("10Mb/s", ["ten", "mb", "per", "s"], ["10", "Mb", "/", "s"]),
        ("x\n2. e\ufb03cient", ["x", "efficient"], ["x", "e\ufb03cient"]),
        ("only .5", ["only", "0.5"], ["only", ".5"]),
        (
            "gro\u0308\u00dfe \U0001d413x",
            ["gr\u00f6\u00dfe", "tx"],
            ["gro\u0308\u00dfe", "\U0001d413x"],
        ),
        ("a >= 1,000", ["a", *["greater", "than", "or", "equal", "to"], "1000"], None),
    ],
)
def test_a_word_points_to_its_original(
    text: str, words: list[str], originals: list[str] | None
) -> None:
    found = normalise(text)
    assert [w.form for w in found] == words
    cut = [text[w.start : w.end] for w in found]
    assert cut == (originals or ["a", *[">="] * 5, "1,000"])


def test_quotes_are_cut_from_the_original() -> None:
    text = "1. Then ss_thresh = cwnd / 2, and\n2) it doesn\u2019t grow."
    assert forms(text) == [
        *["then", "ss", "thresh", "equals", "cwnd", "divided", "by", "two"],
        *["and", "it", "doesnt", "grow"],
    ]
    assert quote(text, 1, 8) == "ss_thresh = cwnd / 2"
    assert quote(text, 4, 6) == "cwnd /"
    assert quote(text, 8, 11) == "and\n2) it doesn\u2019t"


def spelling(piece: str) -> str:
    """The letters and digits of a piece of text, in lower case."""
    return "".join(c for c in unicodedata.normalize("NFKC", piece).lower() if c.isalnum())


@pytest.mark.usefixtures("saf")
def test_the_real_answers_keep_these_properties() -> None:
    """Counts only, so that a failure shows no answer."""
    count = {"quotes": 0}
    bad = {"twice": 0, "characters": 0, "order": 0, "place": 0, "quote": 0}
    for answer in data.load("dev"):
        text = answer.text
        words = normalise(text)
        read = " ".join(w.form for w in words)
        bad["twice"] += forms(read) != [w.form for w in words]
        bad["characters"] += any(not (c.isalnum() or c in " .") for c in read)
        spans = [(w.start, w.end) for w in words]
        bad["order"] += any(a != b and a[1] > b[0] for a, b in pairwise(spans))
        pieces = [text[w.start : w.end] for w in words]
        spelled = [spelling(piece) == w.form for piece, w in zip(pieces, words, strict=True)]
        # Only a number, a sign and the x in "3 x 10^4" are read as something else than is there.
        bad["place"] += any(
            not same and spelling(piece) not in ("", "x") and not any(map(str.isnumeric, piece))
            for same, piece in zip(spelled, pieces, strict=True)
        )
        for window in windows(text):
            first, last = window.start, window.end - 1
            cut = spelling(quote(text, window.start, window.end))
            bad["quote"] += spelled[first] and not cut.startswith(words[first].form)
            bad["quote"] += spelled[last] and not cut.endswith(words[last].form)
            count["quotes"] += spelled[first] and spelled[last]
    assert not any(bad.values()), bad
    assert count["quotes"] > 15_000
