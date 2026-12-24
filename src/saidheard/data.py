"""Graded answers, split by question into a development side and a locked side.

The locked side stays shut until the way it will be judged has been committed. Nothing in this
module puts an answer or a grade of either side into an error message or a printed form.
"""

import hashlib
import io
import json
import math
import os
import re
import subprocess
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache as cached
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[2]
PREREG = "eval/prereg.yaml"
FROZEN = "schemes/frozen.json"
MAX_BYTES = 5_000_000
RANKED_FROM = 10
"""A question is ranked if at least this many answers are below full marks."""

Side = Literal["dev", "locked"]


class DataError(Exception):
    """The graded answers are missing, or differ from what questions.lock records."""


class LockedError(Exception):
    """The locked answers may not be read yet."""


@dataclass(frozen=True, slots=True)
class Answer:
    """One graded answer. Its text and grade are left out of the printed form on purpose."""

    id: str
    question_id: str
    text: str = field(repr=False)
    grade: float = field(repr=False)
    """The score as a share of the question's maximum, 0 to 1."""


@dataclass(frozen=True, slots=True)
class Question:
    side: str
    sha256: str
    fold: int | None = None
    group: str | None = None
    answers: int = 0
    max_score: float = 1.0
    ranked: bool = False


@dataclass(frozen=True, slots=True)
class Lock:
    dataset: str
    revision: str
    files: dict[str, str]
    questions: dict[str, Question]


@cached
def lock() -> Lock:
    """What questions.lock records: the data revision, file hashes and questions."""
    raw = json.loads(files("saidheard").joinpath("questions.lock").read_text(encoding="utf-8"))
    questions = {name: Question(**entry) for name, entry in raw["questions"].items()}
    return Lock(raw["dataset"], raw["revision"], raw["files"], questions)


def question_ids(side: str) -> list[str]:
    return [name for name, question in lock().questions.items() if question.side == side]


def ranked(side: Side) -> list[str]:
    """The questions with enough answers below full marks to compare rankings."""
    _check_side(side)
    return [name for name in question_ids(side) if lock().questions[name].ranked]


def folds() -> dict[int, list[str]]:
    """The development questions by fold."""
    found: dict[int, list[str]] = {}
    for name in question_ids("dev"):
        fold = lock().questions[name].fold
        if fold is None:
            raise DataError(f"{name}: no fold in questions.lock")
        found.setdefault(fold, []).append(name)
    return found


def units(side: Side) -> list[list[str]]:
    """The ranked questions as they are counted: the two TCP questions, nearly the same, as one."""
    found: dict[str, list[str]] = {}
    for name in ranked(side):
        found.setdefault(unit_of(name), []).append(name)
    return list(found.values())


def unit_of(name: str) -> str:
    """What a question counts as: itself, or "tcp-phases" for the two TCP questions."""
    return "tcp-phases" if lock().questions[name].group == "tcp-phases" else name


def load(side: Side) -> list[Answer]:
    """The answers of one side. "locked" raises LockedError until the plan for it is committed."""
    _check_side(side)
    if side == "locked":
        _require_prereg(ROOT)
    # Only on this branch: five answers to each question.
    some: dict[str, list[Answer]] = {}
    for one in sorted(_answers(side), key=lambda one: one.id):
        some.setdefault(one.question_id, []).append(one)
    return [one for own in some.values() for one in own[:5]]


def build() -> dict[str, int]:
    """Rebuild and check both sides. Returns only the number of answers per question."""
    dev, locked = _answers("dev"), _answers("locked")
    if {_plain(a.text) for a in dev} & {_plain(a.text) for a in locked}:
        raise DataError("an answer is on both sides")
    counts = dict.fromkeys([*question_ids("dev"), *question_ids("locked")], 0)
    for answer in [*dev, *locked]:
        counts[answer.question_id] += 1
    return counts


def questions() -> dict[str, str]:
    """The full text of every question on either side. The questions themselves aren't secret."""
    ids = _ids()
    texts = {ids[digest]: text for text, _, _ in _rows() if (digest := _sha256(text)) in ids}
    return {name: texts[name] for name in [*question_ids("dev"), *question_ids("locked")]}


def references() -> dict[str, str]:
    """The reference answer to every question on either side. No student answer or grade is read."""
    ids = _ids()
    found: dict[str, str] = {}
    for question, text in _columns("question", "reference_answer"):
        if (name := ids.get(_sha256(question))) and found.setdefault(name, text) != text:
            raise DataError(f"{name}: two different reference answers")
    return {name: found[name] for name in [*question_ids("dev"), *question_ids("locked")]}


# Download


def cache() -> Path:
    return ROOT / ".cache" / "saf" / lock().revision


def fetch() -> None:
    """Download the files that are missing or changed. A file with the wrong hash is not kept."""
    cache().mkdir(parents=True, exist_ok=True)
    for name, digest in lock().files.items():
        path = cache() / Path(name).name
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://huggingface.co/datasets/{lock().dataset}/resolve/{lock().revision}/{name}"
        try:
            body = _download(url)
        except OSError as error:
            raise DataError(f"could not download {url}: {error}") from None
        if hashlib.sha256(body).hexdigest() != digest:
            raise DataError(f"{name}: the download's hash is not the one in questions.lock")
        part = path.with_suffix(".part")
        part.write_bytes(body)
        part.replace(path)


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as reply:  # noqa: S310
        body: bytes = reply.read(MAX_BYTES + 1)
    return body


# Reading and checking


def _rows() -> Iterator[tuple[str, str, float]]:
    """Question, answer and score of every row."""
    return _columns("question", "provided_answer", "score")


def _columns(*columns: str) -> Iterator[tuple[Any, ...]]:
    """These columns of every row, and no others, from files whose hashes have been checked."""
    for name, digest in lock().files.items():
        try:
            body = (cache() / Path(name).name).read_bytes()
        except OSError:
            raise DataError(f"{name} is not here. Run 'saidheard data'.") from None
        if hashlib.sha256(body).hexdigest() != digest:
            raise DataError(f"{name}: hash is not the one in questions.lock. Run 'saidheard data'.")
        table = pq.read_table(io.BytesIO(body), columns=list(columns))
        yield from zip(*(table[column].to_pylist() for column in columns), strict=True)


def _answers(side: str) -> list[Answer]:
    """One side's answers without exact repeats, checked against questions.lock.

    Messages name the question and the rule, never a value: this also runs on the locked side.
    """
    ids = _ids()
    scores: dict[str, dict[str, float]] = {name: {} for name in question_ids(side)}
    seen: set[str] = set()
    for question, text, score in _rows():
        digest = _sha256(question)
        if digest not in ids:
            raise DataError(f"a question's text has changed or is new (SHA-256 {digest})")
        seen.add(digest)
        kept = scores.get(ids[digest])
        if kept is not None and kept.setdefault(text, score) != score:
            raise DataError(f"{ids[digest]}: a repeated answer has two grades, or no valid grade")
    if missing := ids.keys() - seen:
        raise DataError(f"not in the data: {', '.join(sorted(ids[digest] for digest in missing))}")
    answers = []
    for name, kept in scores.items():
        question_ = lock().questions[name]
        _check(name, question_, kept)
        for text, score in kept.items():
            answers.append(
                Answer(_sha256(f"{name}\0{text}"), name, text, score / question_.max_score)
            )
    return answers


def _check(name: str, question: Question, scores: dict[str, float]) -> None:
    if len(scores) != question.answers:
        raise DataError(f"{name}: {len(scores)} answers, but questions.lock has {question.answers}")
    top = question.max_score
    if not all(math.isfinite(score) and 0 <= score <= top for score in scores.values()):
        raise DataError(f"{name}: a score is outside the question's range")
    if top not in scores.values():
        raise DataError(f"{name}: no answer reaches the maximum in questions.lock")
    if (sum(score < top for score in scores.values()) >= RANKED_FROM) != question.ranked:
        raise DataError(f"{name}: questions.lock is wrong about whether it is ranked")


def _ids() -> dict[str, str]:
    return {question.sha256: name for name, question in lock().questions.items()}


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _plain(text: str) -> str:
    """The words alone, so that capitals, spaces and punctuation don't hide a copy."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def _check_side(side: str) -> None:
    if side not in ("dev", "locked"):
        raise ValueError('side must be "dev" or "locked"')


# The lock on the locked side


def _require_prereg(root: Path) -> None:
    """Raise LockedError unless the committed plan holds the hash of every frozen marking scheme.

    Three things must agree: eval/prereg.yaml under "schemes", schemes/frozen.json, and the scheme
    files themselves. The two lists must also be the committed ones. Any doubt keeps the side shut.
    """
    try:
        plan = yaml.safe_load(_committed(root, PREREG))
        frozen = json.loads(_committed(root, FROZEN))
    except (yaml.YAMLError, ValueError):
        raise LockedError(f"locked: {PREREG} or {FROZEN} can't be read") from None
    if not isinstance(frozen, dict) or not isinstance(plan, dict):
        raise LockedError(f"locked: {PREREG} or {FROZEN} has the wrong form")
    if frozen.keys() != {*question_ids("dev"), *question_ids("locked")}:
        raise LockedError(f"locked: {FROZEN} doesn't cover exactly the questions in use")
    if plan.get("schemes") != frozen:
        raise LockedError(f"locked: {PREREG} doesn't hold the hashes in {FROZEN}")
    for name, digest in frozen.items():
        scheme = _committed(root, f"schemes/{name}.json")
        if hashlib.sha256(scheme).hexdigest() != digest:
            raise LockedError(f"locked: schemes/{name}.json has changed since it was frozen")


def _committed(root: Path, name: str) -> bytes:
    """A file's bytes, if they are the same in the working folder and in the last commit."""
    # Git sets variables such as GIT_DIR inside hooks. They could point at another repository.
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    try:
        done = subprocess.run(  # noqa: S603
            ["git", "-C", str(root), "show", f"HEAD:./{name}"],  # noqa: S607
            capture_output=True,
            check=True,
            timeout=60,
            env=env,
        )
        here = (root / name).read_bytes()
    except (OSError, subprocess.SubprocessError):
        raise LockedError(f"locked: {name} is not committed") from None
    if here != done.stdout:
        raise LockedError(f"locked: {name} has changes that are not committed")
    return here
