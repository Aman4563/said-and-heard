"""Run the scorers over the development answers and save their marks.

`evidence` looks for every point in every answer. It can stop at any time and go on later.
`save` sets the cut-offs and writes the marks. It prints file names and hashes, never a result.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from functools import cache as cached
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

from saidheard import data, entail
from saidheard.scheme import Scheme, load_scheme
from saidheard.score import (
    Evidence,
    Found,
    apply,
    find,
    length,
    out_of_fold,
    overlap,
    total,
)

SEAL = "eval/marks-further.lock.json"
TYPED = "-typed"
"""Ends the name of a comparison in which a model reads the answer as it was typed."""
SCORERS = ("length", "overlap", "nli-xsmall", "nli-small")
COMPARISONS = tuple(f"{name}{TYPED}" for name in SCORERS[2:])
SAMPLE = 20
"""Answers per question on which the full weights are compared with the 8-bit file."""
DECIDES = (
    "schemes",
    "src/saidheard/data.py",
    "src/saidheard/entail.py",
    "src/saidheard/marks.py",
    "src/saidheard/models.lock",
    "src/saidheard/questions.lock",
    "src/saidheard/scheme.py",
    "src/saidheard/score.py",
    "src/saidheard/windows.py",
    "src/saidheard/words.py",
)
"""What evidence depends on. If one of these changes, the evidence has to be made again. The library
versions are written into the evidence instead."""
LIBRARIES = {
    entail.SMALL: ("numpy", "onnxruntime", "tokenizers"),
    entail.FULL: ("tokenizers", "torch", "transformers"),
}
"""What runs each file of a model."""
OWN = ("commit", "machine", "libraries", "run", "file")
"""What evidence says about its own making. The file is an 8-bit one that was made on the way."""
KEEP = "If saved marks came from it, keep it in another folder. Otherwise remove it."
"""What to do with evidence that can't be used now."""

Look = Callable[[Scheme, str], Sequence[Found]]
"""Looks for a scheme's points in the text of an answer."""
Made = tuple[dict[str, Any], dict[str, Any]]
"""A scorer's marks: what they were made from, and the cut-offs with the marks themselves."""


class MarksError(Exception):
    """Saved work is incomplete, or was made from something else than what is here now."""


def evidence_path(name: str) -> Path:
    return data.ROOT / ".cache" / "evidence" / f"{name}.jsonl"


def label(name: str, weights: str) -> str:
    """What the evidence of a scorer is called. The full weights have evidence of their own."""
    return f"{name}-full" if weights == entail.FULL else name


def origin(name: str, weights: str, commit: str) -> dict[str, Any]:
    """What the evidence is made from and where: code, data, schemes, model, machine, libraries."""
    frozen = hashlib.sha256((data.ROOT / data.FROZEN).read_bytes()).hexdigest()
    model = model_hash(name, weights)
    return {
        "scorer": label(name, weights),
        "reads": "the text as typed" if name.endswith(TYPED) else "normalised words",
        "comparison_only": name.endswith(TYPED),
        "commit": commit,
        "data": {"revision": data.lock().revision, "files": data.lock().files},
        "schemes": frozen,
        "model": model,
        "machine": machine(),
        "libraries": libraries(LIBRARIES[weights] if model else ()),
        "run": github_run(),
    }


def commit() -> str:
    """The current commit. Refuses if a tracked or new file differs from it."""
    if _git("status", "--porcelain").strip():
        raise MarksError("commit or remove your changes, so that the marks name the code they use")
    return _git("rev-parse", "HEAD").strip()


@cached
def machine() -> str:
    """The system and the processor. The last digits of a model's values can depend on them."""
    if sys.platform == "darwin":
        processor = _run("sysctl", "-n", "machdep.cpu.brand_string").strip()
    else:
        names = re.findall(r"^Model name: *(.+)$", _run("lscpu"), re.MULTILINE)
        processor = names[0] if names else "unknown processor"
    return f"{platform.system()} {platform.machine()}, {processor}"


def libraries(names: Iterable[str]) -> dict[str, str]:
    """The versions of Python and of these libraries."""
    try:
        versions = {one: metadata.version(one) for one in names}
    except metadata.PackageNotFoundError as error:
        raise MarksError(f"{error.name} is not installed, and this step needs it") from None
    return {"python": platform.python_version(), **versions}


def github_run() -> str | None:
    """The number of the run on GitHub's machines and of the attempt. None anywhere else."""
    number = os.environ.get("GITHUB_RUN_ID")
    return f"{number}/{os.environ.get('GITHUB_RUN_ATTEMPT')}" if number else None


def _git(*args: str) -> str:
    return _run("git", "-C", str(data.ROOT), *args)


def _run(*command: str) -> str:
    done = subprocess.run(command, capture_output=True, check=True, timeout=60)  # noqa: S603
    return done.stdout.decode()


def collect(
    path: Path,
    head: dict[str, Any],
    answers: Sequence[data.Answer],
    schemes: dict[str, Scheme],
    start: Callable[[], Look],
    seconds: float,
) -> int:
    """Add evidence for answers that have none, until the time is up. Returns how many are left.

    `start` loads whatever is needed to look. It isn't called if nothing is left to do.
    """
    done = {one.answer_id for one in read(path, head)} if path.exists() else set()
    todo = [answer for answer in answers if answer.id not in done]
    if not todo:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    stop = time.monotonic() + seconds
    look = start()
    if path.exists():
        # A run that was cut off may have left half a line, which `read` leaves out.
        whole = path.read_bytes()
        path.write_bytes(whole[: whole.rfind(b"\n") + 1])
    with path.open("a", encoding="utf-8") as file:
        if file.tell() == 0:
            file.write(json.dumps(head) + "\n")
        for place, answer in enumerate(todo):
            if time.monotonic() >= stop:
                return len(todo) - place
            found = look(schemes[answer.question_id], answer.text)
            one = Evidence(answer.id, answer.question_id, tuple(found))
            file.write(json.dumps(asdict(one)) + "\n")
            file.flush()
    return 0


def read(path: Path, head: dict[str, Any] | None = None) -> Iterator[Evidence]:
    """Saved evidence. With `head`, refuses evidence that was made from anything else."""
    lines = path.read_text(encoding="utf-8").split("\n")[:-1]
    if head is not None and lines and json.loads(lines[0]) != head:
        raise MarksError(f"{path.name} was made from other code, data or files. {KEEP}")
    seen = set()
    for line in lines[1:]:
        raw = json.loads(line)
        if raw["answer_id"] in seen:
            raise MarksError(f"{path.name} has an answer twice. {KEEP}")
        seen.add(raw["answer_id"])
        found = tuple(Found(**one) for one in raw["found"])
        yield Evidence(raw["answer_id"], raw["question_id"], found)


def saved(name: str, weights: str = entail.SMALL) -> tuple[dict[str, Any], list[Evidence]]:
    """A scorer's evidence, with what it was made from and the file's own hash."""
    path = evidence_path(label(name, weights))
    return read_back(path, origin(name, weights, ""), looked_at(weights))


def looked_at(weights: str) -> list[data.Answer]:
    """All development answers, or the sample that a model's full weights look at."""
    answers = data.load("dev")
    return sample(answers) if weights == entail.FULL else answers


def read_back(
    path: Path,
    wanted: Mapping[str, Any],
    answers: Iterable[data.Answer],
    decides: Sequence[str] = DECIDES,
    most: int = 1,
) -> tuple[dict[str, Any], list[Evidence]]:
    """Finished evidence for exactly these answers, with what it was made from and its own hash.

    It may be from another commit or machine, which it names. But nothing that it depends on may
    have changed since that commit. A point may have up to `most` windows.
    """
    name = str(path.relative_to(data.ROOT / ".cache").with_suffix(""))
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if "\n" not in text:
        raise MarksError(f"{name}: no evidence yet")
    try:
        head = json.loads(text.split("\n", 1)[0])
        found = list(read(path, {**wanted, **{key: head[key] for key in OWN if key in head}}))
        _check_own(name, head, wanted)
        _check_rows(name, found, answers, most)
    except (ValueError, TypeError, KeyError, AttributeError):
        raise MarksError(f"{name} is damaged. {KEEP}") from None
    try:
        changed = _git("diff", "--name-only", head["commit"], "--", *decides).splitlines()
    except subprocess.CalledProcessError:
        raise MarksError(f"{name} was made from a commit that is not here") from None
    if changed:
        raise MarksError(f"{name}: {changed[0]} has changed since. Make the evidence again.")
    return {**head, "evidence": entail.digest(path)}, found


def _check_own(name: str, head: Mapping[str, Any], wanted: Mapping[str, Any]) -> None:
    """Raise MarksError unless evidence says in full by what it was made. Nothing else shows it."""

    def is_hash(text: object, digits: int) -> bool:
        return isinstance(text, str) and bool(re.fullmatch(f"[0-9a-f]{{{digits}}}", text))

    if not is_hash(head["commit"], 40):
        raise MarksError(f"{name} doesn't name its commit in full, with 40 characters")
    if not isinstance(head["machine"], str) or ", " not in head["machine"]:
        raise MarksError(f"{name} doesn't name its machine")
    versions = head["libraries"]
    if versions.keys() != wanted["libraries"].keys() or not all(
        isinstance(version, str) and version for version in versions.values()
    ):
        raise MarksError(f"{name} doesn't name its libraries")
    if "file" in wanted and not is_hash(head["file"], 64):
        raise MarksError(f"{name} doesn't name its 8-bit file")


def _check_rows(
    name: str, found: Iterable[Evidence], answers: Iterable[data.Answer], most: int
) -> None:
    """Raise MarksError unless every answer is there, and each row has the points of its scheme."""
    question_of = {one.id: one.question_id for one in answers}
    points = {name: [point.id for point in one.points()] for name, one in dev_schemes().items()}
    missing = question_of.keys() - {one.answer_id for one in found}
    if missing:
        raise MarksError(f"{name}: {len(missing)} answers are missing")
    for one in found:
        own = points.get(one.question_id, [])
        times = len(one.found) // len(own) if own else 0
        if (
            question_of.get(one.answer_id) != one.question_id
            or not 1 <= times <= most
            or [place.point_id for place in one.found] != [p for p in own for _ in range(times)]
            or not all(0 <= place.p <= 1 and 0 <= place.start <= place.end for place in one.found)
        ):
            raise MarksError(f"{name}: a row doesn't fit its answer or scheme. {KEEP}")


def check_setup(heads: Iterable[Mapping[str, Any]]) -> None:
    """Raise MarksError unless all of this was made on one type of machine, with the same libraries.

    The processors may differ within a type. Each file names its own.
    """
    machines, versions = set(), set()
    for head in heads:
        machines.add(head["machine"].split(",")[0])
        versions |= set(head["libraries"].items())
    if len(machines) > 1:
        raise MarksError(f"made on different types of machine: {', '.join(sorted(machines))}")
    if len(versions) > len({name for name, _ in versions}):
        raise MarksError("made with different versions of a library")


def sample(answers: Sequence[data.Answer]) -> list[data.Answer]:
    """The answers with the smallest IDs of each question. IDs are hashes, so this is blind."""
    taken: Counter[str] = Counter()
    chosen = []
    for answer in sorted(answers, key=lambda one: one.id):
        if taken[answer.question_id] < SAMPLE:
            taken[answer.question_id] += 1
            chosen.append(answer)
    return chosen


def window_marks(
    evidence: Sequence[Evidence], answers: Sequence[data.Answer], schemes: Mapping[str, Scheme]
) -> dict[str, Any]:
    """Every answer's mark and points, with the cut-off that the other folds gave."""
    if {one.answer_id for one in evidence} != {answer.id for answer in answers}:
        raise MarksError("the evidence doesn't cover exactly the development answers")
    cutoffs = out_of_fold(evidence, {a.id: a.grade for a in answers}, schemes, data.folds())
    return {
        "cutoffs": {str(fold): value for fold, value in cutoffs.items()},
        "answers": marked(evidence, cutoffs, schemes),
    }


def marked(
    evidence: Iterable[Evidence], cutoffs: Mapping[int, float], schemes: Mapping[str, Scheme]
) -> list[dict[str, Any]]:
    """One entry for every answer, with the points that reach the cut-off of its fold."""
    fold_of = {name: fold for fold, names in data.folds().items() for name in names}
    entries = []
    for one in sorted(evidence, key=lambda one: (one.question_id, one.answer_id)):
        marks = apply(one.found, cutoffs[fold_of[one.question_id]])
        mark = total(schemes[one.question_id], marks)
        entry = {"answer_id": one.answer_id, "question_id": one.question_id, "mark": mark}
        entries.append({**entry, "points": [asdict(point) for point in marks]})
    return entries


def length_marks(answers: Sequence[data.Answer]) -> dict[str, Any]:
    ordered = sorted(answers, key=lambda one: (one.question_id, one.id))
    entries = [
        {"answer_id": one.id, "question_id": one.question_id, "words": length(one.text)}
        for one in ordered
    ]
    return {"answers": entries}


def gather() -> dict[str, Made]:
    """The marks of all scorers that are not tuned. Refuses if one of them has no evidence."""
    answers, schemes = data.load("dev"), dev_schemes()
    head = {**origin("length", entail.SMALL, commit()), "evidence": None}
    made = {"length": (head, length_marks(answers))}
    for name in (*SCORERS[1:], *COMPARISONS):
        head, evidence = saved(name)
        made[name] = head, window_marks(evidence, answers, schemes)
    return made


def save(folder: Path, made: Mapping[str, Made]) -> dict[str, Any]:
    """Write one marks file per scorer to the folder, and their hashes to the repository."""
    now = commit()
    check_setup(head for head, _ in made.values())
    folder.mkdir(parents=True, exist_ok=True)
    seal = {
        name: write(folder, name, {**head, "marked_by": now}, body)
        for name, (head, body) in made.items()
    }
    (data.ROOT / SEAL).write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def write(folder: Path, name: str, head: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Save one marks file. Returns what the repository records about it: hashes, no marks."""
    path = folder / f"{name}.json"
    path.write_text(json.dumps({**head, **body}, indent=1) + "\n", encoding="utf-8")
    return {"sha256": entail.digest(path), **head}


def listed() -> dict[str, Any]:
    """What the repository records about every file of marks."""
    path = data.ROOT / SEAL
    if not path.exists():
        raise MarksError(f"{SEAL} is not there. It comes with the marks.")
    entries: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return entries


def read_listed(
    folder: Path, name: str, answers: Sequence[data.Answer], schemes: Mapping[str, Scheme]
) -> dict[str, Any]:
    """Saved marks, if they are the ones whose hash the repository lists.

    The list may come from the same machine as the marks. So their content is checked as well:
    every answer once, every point of its scheme once, and marks that follow from them.
    """
    path = folder / f"{name}.json"
    if not path.exists() or entail.digest(path) != listed().get(name, {}).get("sha256"):
        raise MarksError(f"{name}: the file whose hash is listed is not in {folder}")
    try:
        saved: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        ids = [entry["answer_id"] for entry in saved["answers"]]
        if sorted(ids) != sorted(answer.id for answer in answers):
            raise MarksError(f"{name}: the marks are not for every development answer, once each")
        if saved["answers"] != _worked_out(name, saved, answers, schemes):
            raise MarksError(f"{name}: a mark doesn't follow from its answer, points and cut-off")
    except (ValueError, TypeError, KeyError, AttributeError):
        raise MarksError(f"{name}: the marks are damaged") from None
    return saved


def _worked_out(
    name: str,
    saved: Mapping[str, Any],
    answers: Sequence[data.Answer],
    schemes: Mapping[str, Scheme],
) -> list[dict[str, Any]]:
    """What the entries have to be, given the answers, the values of the points and the cut-offs."""
    if name == "length":
        entries: list[dict[str, Any]] = length_marks(answers)["answers"]
        return entries
    values = {
        entry["answer_id"]: {point["point_id"]: point for point in entry["points"]}
        for entry in saved["answers"]
    }
    evidence = [
        Evidence(
            answer.id,
            answer.question_id,
            tuple(
                Found(
                    point.id, *(values[answer.id][point.id][key] for key in ("p", "start", "end"))
                )
                for point in schemes[answer.question_id].points()
            ),
        )
        for answer in answers
    ]
    return marked(evidence, {int(fold): one for fold, one in saved["cutoffs"].items()}, schemes)


def same_points(name: str) -> tuple[int, int]:
    """On the sample: points with the same yes or no from both files, and all points.

    Both use the cut-offs that were set with the 8-bit file.
    """
    some = sample(data.load("dev"))
    points = differences(saved(name)[1], saved(name, entail.FULL)[1], some)
    return sum(same for _, same in points), len(points)


def differences(
    whole: Sequence[Evidence], other: Sequence[Evidence], some: Sequence[data.Answer]
) -> list[tuple[float, bool]]:
    """For every point of these answers: how far apart the values of two scorers are, and whether
    both say yes or both say no. Both use the cut-offs that were set with the first one, which
    needs evidence for all answers.
    """
    first = window_marks(whole, data.load("dev"), dev_schemes())
    marked = {entry["answer_id"]: entry["points"] for entry in first["answers"]}
    fold_of = {question: fold for fold, names in data.folds().items() for question in names}
    found = {one.answer_id: one for one in other}
    if not {answer.id for answer in some} <= found.keys():
        raise MarksError("the second scorer's evidence doesn't cover these answers yet")
    points = []
    for answer in some:
        cutoff = first["cutoffs"][str(fold_of[answer.question_id])]
        marks = apply(found[answer.id].found, cutoff)
        for one, two in zip(marked[answer.id], marks, strict=True):
            points.append((abs(one["p"] - two.p), one["covered"] == two.covered))
    return points


def dev_schemes() -> dict[str, Scheme]:
    return {name: load_scheme(name) for name in data.question_ids("dev")}


def model_hash(name: str, weights: str = entail.SMALL) -> str | None:
    model = name.removesuffix(TYPED)
    if model not in entail.models():
        return None
    return str(entail.models()[model]["files"][weights]["sha256"])


def run_evidence(name: str, weights: str, minutes: float) -> int:
    """Look for points with one scorer. Returns how many answers are left."""

    def start() -> Look:
        model = name.removesuffix(TYPED)
        chance = overlap if name == "overlap" else entail.load(model, weights)
        return partial(find, chance=chance, as_typed=name.endswith(TYPED))

    path, head = evidence_path(label(name, weights)), origin(name, weights, commit())
    return collect(path, head, looked_at(weights), dev_schemes(), start, minutes * 60)


def peak() -> float:
    """The most memory that this process has used so far, in GB."""
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m saidheard.marks", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("evidence", help="look for the points with one scorer")
    one.add_argument("scorer", choices=[*SCORERS[1:], *COMPARISONS])
    one.add_argument("--full", action="store_true", help="full weights, on a sample of answers")
    one.add_argument("--minutes", type=float, default=40, help="stop after this long")
    fetch = commands.add_parser("fetch", help="download the models, or some of them")
    fetch.add_argument("models", nargs="*", metavar="model", help=", ".join(entail.models()))
    fetch.add_argument("--full", action="store_true", help="also the full weights")
    commands.add_parser("save", help="write the marks").add_argument("folder", type=Path)
    commands.add_parser("compare", help="8-bit file against full weights").add_argument(
        "scorer", choices=list(entail.models())
    )
    args = parser.parse_args(argv)
    if args.command == "evidence" and args.full and args.scorer == "overlap":
        parser.error("overlap has no weights")
    if args.command == "fetch" and not set(args.models) <= entail.models().keys():
        parser.error(f"the models are {', '.join(entail.models())}")
    try:
        if args.command == "fetch":
            for name in args.models or entail.models():
                for weights in (entail.SMALL, entail.FULL) if args.full else (entail.SMALL,):
                    entail.fetch(name, weights)
        elif args.command == "evidence":
            start = time.monotonic()
            weights = entail.FULL if args.full else entail.SMALL
            left = run_evidence(args.scorer, weights, args.minutes)
            print(f"{args.scorer}: {left} answers left, {time.monotonic() - start:.0f} s, ", end="")
            print(f"{peak():.2f} GB at most")
            if left:
                return 3
            path = evidence_path(label(args.scorer, weights))
            print(f"{path.name}  {entail.digest(path)}")
        elif args.command == "compare":
            same, every = same_points(args.scorer)
            print(f"{args.scorer}: {same} of {every} points the same")
        else:
            for name, entry in save(args.folder, gather()).items():
                print(f"{name}  {entry['sha256']}")
    except (data.DataError, entail.ModelError, MarksError) as error:
        print(f"saidheard: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
