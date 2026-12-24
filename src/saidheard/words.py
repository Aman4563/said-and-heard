"""The words of an answer as scorers read them, each with its place in the original text.

A typed answer goes in the way a perfect transcript of it would: lower case, no punctuation, one
space between words. Typed and heard answers use this same function. What a listener could not hear
is dropped. A symbol becomes a word only where its meaning is clear. docs/method.md lists the rules.
"""

import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

_SMALL = "zero one two three four five six seven eight nine ten eleven twelve"
SPOKEN = {str(number): word for number, word in enumerate(_SMALL.split())}
"""Digits that a transcript may just as well write as a word."""
SPOKEN |= {"1st": "first", "2nd": "second", "3rd": "third"}

UNITS = {f"{size}{unit}" for size in ("", "k", "m", "g", "t") for unit in ("b", "bit", "bits")}
UNITS |= {f"{size}{unit}" for size in ("", "k", "m", "g", "t") for unit in ("byte", "bytes", "bps")}
UNITS |= {"ms", "\u03bcs", "us", "ns", "m", "km", "cm", "mm", "hz", "khz", "mhz", "ghz"}
"""They are split from a number in front. So is "s" after a decimal, but "1s" may mean ones."""
COUNTED = UNITS | {"packets", "frames", "segments"}
"""What can come before a slash that means "per"."""
NAMES = {"http", "https", "tcp", "udp", "ip", "ssl", "tls"}
"""After these, a slash and a number is a version or a port, not a division."""
CHOICES = {"phase", "phases", "step", "steps", "layer", "layers", "level", "class", "option"}
"""After these, "1/2" means one or two."""

PARTS = {"2": "half", "3": "third", "4": "quarter", "10": "tenth"}
COMPARED = {
    "=": "equals",
    "==": "equals",
    "<=": "less than or equal to",
    "=<": "less than or equal to",
    "\u2264": "less than or equal to",
    ">=": "greater than or equal to",
    "\u2265": "greater than or equal to",
    "!=": "not equal to",
    "\u2260": "not equal to",
    "<": "less than",
    ">": "greater than",
}
APOSTROPHES = "'\u2019\u2018\u02bc\u00b4`\uff07"

_LETTER = r"[^\W_]"
_UNIT = "(?:" + "|".join(sorted(UNITS, key=len, reverse=True)) + ")"
_NUMBER_END = rf"(?={_UNIT}(?!{_LETTER})|\s*x\s*10\s*\^|(?!{_LETTER}|\.\d))"
_DECIMAL_END = rf"(?:{_NUMBER_END}|(?=s(?!{_LETTER})))"
_LIST_MARK = re.compile(
    r"^[^\w\n(]*(?:\(?(?:\d{1,2}|[a-z]|i{1,3}|iv)\)(?![^\S\n]*(?:and|or)\b)(?=[^\S\n]*\S)"
    r"|\d{1,2}\.(?=[^\S\n]*[^\s\d]|[^\S\n]+\d)|[a-z]\.(?=[^\S\n]+\S)|-\d{1,2}-(?=\s))",
    re.MULTILINE,
)
_INLINE_MARK = re.compile(r"(?<![\w(.,^])\d{1,2}\)(?=[^\S\n]*\w)")
_TOKEN = re.compile(
    rf"""
      (?P<part>(?<![\w/.,])1/(?:10|[234])(?:th)?(?![\w/]|[.,]\d))
    | (?P<point>(?<![\w.])\.\d+{_DECIMAL_END})
    | (?P<comma>(?<![\w.,])0,(?!1(?!\d))\d+(?!,\d|\.\d){_DECIMAL_END})
    | (?P<group>(?<![\w.,])[1-9]\d{{0,2}}(?:,\d{{3}})+(?!,\d){_NUMBER_END})
    | (?P<number>\d+(?:\.\d+)*{_NUMBER_END}|\d+\.\d+{_DECIMAL_END})
    | (?P<times>(?<=\d)x(?=\s*10\s*\^)|(?<=\d\s)x(?=\s*10\s*\^))
    | (?P<short>(?<!\w){_LETTER}(?:\.{_LETTER})+(?!\w)\.?)
    | (?P<word>{_LETTER}(?:{_LETTER}|(?<=\d)\.(?=\d)|'(?={_LETTER}))*)
    | (?P<sign>\+\+|[-=<>!]+|[/+*^%&\u2264\u2265\u2260\u00d7\u2212])
    """,
    re.VERBOSE,
)


CONTRACTIONS = {
    "dont": "don't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "hasnt": "hasn't",
    "havent": "haven't",
    "hadnt": "hadn't",
    "wouldnt": "wouldn't",
    "couldnt": "couldn't",
    "shouldnt": "shouldn't",
    "mustnt": "mustn't",
    "cant": "can't",
    "wont": "won't",
    "im": "i'm",
    "ive": "i've",
    "id": "i'd",
    "ill": "i'll",
    "youre": "you're",
    "youve": "you've",
    "youll": "you'll",
    "youd": "you'd",
    "theyre": "they're",
    "theyve": "they've",
    "theyll": "they'll",
    "theyd": "they'd",
    "were": "we're",
    "weve": "we've",
    "well": "we'll",
    "wed": "we'd",
    "thats": "that's",
    "whats": "what's",
    "theres": "there's",
    "heres": "here's",
    "its": "it's",
    "lets": "let's",
    "whos": "who's",
}
"""Contractions without their apostrophe, and their usual spelling, which a model reads."""
AMBIGUOUS = {"cant", "wont", "were", "well", "id", "ill", "its", "wed", "lets"}
"""Keys that are also ordinary words: expanded only when the answer itself wrote the apostrophe."""


def _reading(form: str, had_apostrophe: bool) -> str:
    """The reading form of one word: the canonical contraction when safe, else the word itself."""
    canon = CONTRACTIONS.get(form)
    if canon is not None and (had_apostrophe or form not in AMBIGUOUS):
        return canon
    return form


@dataclass(frozen=True, slots=True)
class Word:
    """A word as it is read, and the characters of the original text that it stands for.

    The words that replace one symbol all have that symbol's place.
    """

    form: str
    read: str
    """The reading form: the canonical apostrophe is kept, for a model to read well-formed text."""
    start: int
    end: int


@lru_cache(maxsize=4096)
def normalise(text: str) -> tuple[Word, ...]:
    plain, places = _plain(text)
    plain = _LIST_MARK.sub(_blank, plain)
    plain = _INLINE_MARK.sub(lambda m: m[0] if _is_open(plain, m.start()) else _blank(m), plain)
    found: list[Word] = []
    for match in _TOKEN.finditer(plain):
        start, end = places[match.start()][0], places[match.end() - 1][1]
        said = _said(match, plain, found[-1].form if found else "")
        had_apostrophe = match.lastgroup == "word" and "'" in match[0]
        found += [Word(form, _reading(form, had_apostrophe), start, end) for form in said.split()]
    return tuple(found)


def _plain(text: str) -> tuple[str, list[tuple[int, int]]]:
    """Lower case, NFKC, one kind of apostrophe, nothing invisible. With each character's origin.

    A letter changes together with the marks after it, so both ways to write an umlaut agree.
    """
    out: list[str] = []
    places: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = start + 1
        while end < len(text) and unicodedata.combining(text[end]):
            end += 1
        piece = text[start:end]
        if piece[0] in APOSTROPHES:
            new = "'"
        elif unicodedata.category(piece[0]) == "Cf":
            new = ""
        else:
            new = unicodedata.normalize("NFKC", piece).lower().replace("\u2044", "/")
            if unicodedata.category(piece[0]) == "No":
                new = f" {new} "
        out.append(new)
        places += [(start, end)] * len(new)
        start = end
    return "".join(out), places


def _blank(match: re.Match[str]) -> str:
    return " " * len(match[0])


def _is_open(plain: str, place: int) -> bool:
    """Whether a bracket that was opened on this line is still open."""
    line = plain[plain.rfind("\n", 0, place) + 1 : place]
    return line.count("(") > line.count(")")


def _said(match: re.Match[str], plain: str, before: str) -> str:
    """What is read for one token. Nothing for a sign without a clear meaning."""
    token = match[0]
    kind = match.lastgroup
    if kind == "sign":
        return _sign(token, plain[: match.start()], plain[match.end() :], before)
    if kind == "part":
        under = token[2:].removesuffix("th")
        return f"one {SPOKEN[under] if before in CHOICES else PARTS[under]}"
    simple: dict[str, Callable[[], str]] = {
        "point": lambda: "0" + token,
        "comma": lambda: token.replace(",", "."),
        "group": lambda: token.replace(",", ""),
        "times": lambda: "times",
        "short": lambda: token.replace(".", ""),
    }
    form = simple[kind]() if kind in simple else token.replace("'", "")
    return SPOKEN.get(form, form)


def _sign(sign: str, left: str, right: str, before: str) -> str:
    """`left` and `right` are the text around the sign, and `before` is the last word read."""
    left, near = left.rstrip(" \t\u00a0"), right.lstrip(" \t\u00a0")
    after = near.lstrip("(")
    follows = after[:1].isalnum() or re.match(r"[.-]\d", after) is not None
    led = left[-1:].isalnum() or left[-1:] in {")", "%"}
    number = re.match(rf"\d+(?!{_LETTER}|[/]|\.\d)", near)
    if sign == "/":
        if before in COUNTED and re.match(rf"(?:s|sec|second|baud)(?!{_LETTER})", near):
            return "per" if left[-1:].isalpha() else ""
        divides = left[-1:].isalpha() and before.isalpha() and before not in NAMES
        return "divided by" if divides and number else ""
    if sign in COMPARED:
        tag = sign in "<>" and not (led and follows and not _in_tag(sign, left, near))
        return COMPARED[sign] if follows and not tag else ""
    if sign == "++":
        return "plus plus" if led else ""
    if sign == "+":
        return "plus" if follows and (led or right[:1].isdigit()) else ""
    if sign in "*\u00d7":
        digits = left[-1:].isdigit() or after[:1].isdigit()
        return "times" if led and follows and (digits or sign == "\u00d7") else ""
    if sign == "^":
        return "to the power of" if led and follows else ""
    if sign == "%":
        return "percent" if left[-1:].isdigit() else ""
    if sign == "&":
        return "and" if led and follows else ""
    power = sign == "-" and re.search(r"\^\(?$", left)
    return "minus" if (power or sign == "\u2212") and right[:1].isdigit() else ""


def _in_tag(sign: str, left: str, near: str) -> bool:
    """Whether the sign is part of a tag such as <b> or </b>."""
    if sign == "<":
        return re.match(r"/?\w+>", near) is not None
    return re.search(r"</?\w+$", left) is not None


def reading(text: str) -> list[str]:
    """The words a scorer reads, with the canonical apostrophe of a contraction kept."""
    return [word.read for word in normalise(text)]
