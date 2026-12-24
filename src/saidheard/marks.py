"""Run the scorers over the development answers and save their marks.

`evidence` looks for every point in every answer. It can stop at any time and go on later.
`save` sets the cut-offs and writes the marks. It prints file names and hashes, never a result.
"""

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from functools import partial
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

SEAL = "eval/marks.lock.json"
TYPED = "-typed"
"""Ends the name of a comparison in which a model reads the answer as it was typed."""
SCORERS = ("length", "overlap", "nli-xsmall", "nli-small")
COMPARISONS = tuple(f"{name}{TYPED}" for name in SCORERS[2:])
SAMPLE = 20
"""Answers per question on which the full weights are compared with the 8-bit file."""

Look = Callable[[Scheme, str], Sequence[Found]]
"""Looks for a scheme's points in the text of an answer."""


class MarksError(Exception):
    """Saved work is incomplete, or was made from something else than what is here now."""


def evidence_path(name: str) -> Path:
    return data.ROOT / ".cache" / "evidence" / f"{name}.jsonl"


def origin(name: str, model: str | None) -> dict[str, Any]:
    """What the evidence is made from: the code, the data, the schemes and the model file."""
    frozen = hashlib.sha256((data.ROOT / data.FROZEN).read_bytes()).hexdigest()
    return {
        "scorer": name,
        "reads": "the text as typed" if name.endswith(TYPED) else "normalised words",
        "comparison_only": name.endswith(TYPED),
        "commit": commit(),
        "data": {"revision": data.lock().revision, "files": data.lock().files},
        "schemes": frozen,
        "model": model,
    }


def commit() -> str:
    """The current commit. Refuses if a tracked or new file differs from it."""
    if _git("status", "--porcelain").strip():
        raise MarksError("commit or remove your changes, so that the marks name the code they use")
    return _git("rev-parse", "HEAD").strip()


def _git(*args: str) -> str:
    command = ["git", "-C", str(data.ROOT), *args]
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
        raise MarksError(f"{path.name} was made from other code, data or files. Remove it.")
    for line in lines[1:]:
        raw = json.loads(line)
        found = tuple(Found(**one) for one in raw["found"])
        yield Evidence(raw["answer_id"], raw["question_id"], found)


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
    evidence: Sequence[Evidence], answers: Sequence[data.Answer], schemes: dict[str, Scheme]
) -> dict[str, Any]:
    """Every answer's mark and points, with the cut-off that the other folds gave."""
    folds = data.folds()
    if {one.answer_id for one in evidence} != {answer.id for answer in answers}:
        raise MarksError("the evidence doesn't cover exactly the development answers")
    cutoffs = out_of_fold(evidence, {a.id: a.grade for a in answers}, schemes, folds)
    fold_of = {name: fold for fold, names in folds.items() for name in names}
    entries = []
    for one in sorted(evidence, key=lambda one: (one.question_id, one.answer_id)):
        marks = apply(one.found, cutoffs[fold_of[one.question_id]])
        mark = total(schemes[one.question_id], marks)
        entry = {"answer_id": one.answer_id, "question_id": one.question_id, "mark": mark}
        entries.append({**entry, "points": [asdict(point) for point in marks]})
    return {"cutoffs": {str(fold): value for fold, value in cutoffs.items()}, "answers": entries}


def length_marks(answers: Sequence[data.Answer]) -> dict[str, Any]:
    ordered = sorted(answers, key=lambda one: (one.question_id, one.id))
    entries = [
        {"answer_id": one.id, "question_id": one.question_id, "words": length(one.text)}
        for one in ordered
    ]
    return {"answers": entries}


def save(folder: Path) -> dict[str, Any]:
    """Write one marks file per scorer to the folder, and their hashes to the repository."""
    answers, schemes = data.load("dev"), dev_schemes()
    now = commit()
    folder.mkdir(parents=True, exist_ok=True)
    seal: dict[str, Any] = {}
    for name in (*SCORERS, *COMPARISONS):
        if name == "length":
            head, body = origin(name, None), length_marks(answers)
        else:
            path = evidence_path(name)
            if not path.exists():
                raise MarksError(f"{name}: no evidence yet")
            head = json.loads(path.read_text(encoding="utf-8").split("\n", 1)[0])
            wanted = {**origin(name, model_hash(name)), "commit": head["commit"]}
            body = window_marks(list(read(path, wanted)), answers, schemes)
        seal[name] = write(folder, name, {**head, "marked_by": now}, body)
    (data.ROOT / SEAL).write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return seal


def write(folder: Path, name: str, head: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    """Save one marks file. Returns what the repository records about it: hashes, no marks."""
    text = json.dumps({**head, **body}, indent=1) + "\n"
    (folder / f"{name}.json").write_text(text, encoding="utf-8")
    return {"sha256": hashlib.sha256(text.encode()).hexdigest(), **head}


def same_points(name: str) -> tuple[int, int]:
    """On the sample: points with the same yes or no from both files, and all points.

    Both use the cut-offs that were set with the 8-bit file.
    """
    points = differences(name, f"{name}-full", sample(data.load("dev")))
    return sum(same for _, same in points), len(points)


def differences(name: str, other: str, some: Sequence[data.Answer]) -> list[tuple[float, bool]]:
    """For every point of these answers: how far apart the values of two scorers are, and whether
    both say yes or both say no. Both use the cut-offs that were set with the first one.
    """
    whole = window_marks(list(read(evidence_path(name))), data.load("dev"), dev_schemes())
    marked = {entry["answer_id"]: entry["points"] for entry in whole["answers"]}
    fold_of = {question: fold for fold, names in data.folds().items() for question in names}
    found = {one.answer_id: one for one in read(evidence_path(other))}
    if not {answer.id for answer in some} <= found.keys():
        raise MarksError(f"the evidence of {other} doesn't cover these answers yet")
    points = []
    for answer in some:
        cutoff = whole["cutoffs"][str(fold_of[answer.question_id])]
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


def run_evidence(name: str, full: bool, minutes: float) -> int:
    """Look for points with one scorer. Returns how many answers are left."""
    answers = data.load("dev")
    full = full and name != "overlap"
    weights = entail.FULL if full else entail.SMALL
    label = f"{name}-full" if full else name

    def start() -> Look:
        model = name.removesuffix(TYPED)
        chance = overlap if name == "overlap" else entail.load(model, weights)
        return partial(find, chance=chance, as_typed=name.endswith(TYPED))

    if full:
        answers = sample(answers)
    head = origin(label, model_hash(name, weights))
    return collect(evidence_path(label), head, answers, dev_schemes(), start, minutes * 60)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m saidheard.marks", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("evidence", help="look for the points with one scorer")
    one.add_argument("scorer", choices=[*SCORERS[1:], *COMPARISONS])
    one.add_argument("--full", action="store_true", help="full weights, on a sample of answers")
    one.add_argument("--minutes", type=float, default=40, help="stop after this long")
    commands.add_parser("fetch", help="download the models").add_argument(
        "--full", action="store_true", help="also the full weights"
    )
    commands.add_parser("save", help="write the marks").add_argument("folder", type=Path)
    commands.add_parser("compare", help="8-bit file against full weights").add_argument(
        "scorer", choices=list(entail.models())
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch":
            for name in entail.models():
                for weights in (entail.SMALL, entail.FULL) if args.full else (entail.SMALL,):
                    entail.fetch(name, weights)
        elif args.command == "evidence":
            start = time.monotonic()
            left = run_evidence(args.scorer, args.full, args.minutes)
            unit = 1 if sys.platform == "darwin" else 1024
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9
            print(f"{args.scorer}: {left} answers left, {time.monotonic() - start:.0f} s, ", end="")
            print(f"{peak:.2f} GB at most")
            return 3 if left else 0
        elif args.command == "compare":
            same, every = same_points(args.scorer)
            print(f"{args.scorer}: {same} of {every} points the same")
        else:
            for name, entry in save(args.folder).items():
                print(f"{name}  {entry['sha256']}")
    except (data.DataError, entail.ModelError, MarksError) as error:
        print(f"saidheard: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
