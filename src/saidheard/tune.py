"""Tune an entailment model on the development answers. No locked answer is read.

People graded whole answers, not single points. So the loss compares the mark that the points add
up to with the grade. It also keeps the chances near the untuned model's, so that "covered" keeps
its meaning.

`prepare` runs the untuned model once over all answers. `fit` learns from all folds but one, saves
an 8-bit file and looks for the points in the fold it left out. `combine` averages the seeds and
`save` writes the marks. `export` puts the untuned model through the same export, to see what that
changes. None of them prints how well a scorer agrees with people.
"""

import argparse
import hashlib
import json
import random
import resource
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from saidheard import data, entail, marks, score
from saidheard.scheme import Item, Scheme
from saidheard.score import PLACES, Evidence, Found, find
from saidheard.windows import Window, windows

if TYPE_CHECKING:
    import torch

START = "nli-xsmall"
"""The model that is tuned."""
TUNED = "nli-xsmall-tuned"
LIKELIEST = "nli-xsmall-likeliest"
EXPORTED = "nli-xsmall-exported"
"""The untuned model in an 8-bit file that was made here, like the files of the tuned ones."""

LR = 2e-5
EPOCHS = 3
LAST_LAYERS = 4
"""Only the last layers and the classifier on top of them learn. The rest is frozen."""
TRAIN_WINDOWS = 3
"""Training looks at the untuned model's likeliest windows per point. Marking looks at all."""
ANCHOR = 0.1
"""How much it counts to stay near the untuned model's chances."""
SEEDS = (1, 2, 3)

OPSET = 12
PER_CHANNEL = True
ONLY_WEIGHTS = False
"""How the published 8-bit file was made: one scale per channel, and every matrix product in 8 bits,
also the ones between two results. Its structure shows this."""

BATCH = 64
CHECKED_LENGTHS = (4, 9, 33, 130)
"""Token counts at which an exported file has to give the model's own results."""
RECORD, FOUND, FOUND_FULL = "fit.json", "evidence.jsonl", "full.jsonl"
"""In a fit's folder: what it was made from, and what its 8-bit file and its 32 bits found."""

LIBRARIES = sorted({*marks.LIBRARIES[entail.SMALL], *marks.LIBRARIES[entail.FULL], "onnx"})

Pair = tuple[str, str]
"""The words of a window, and a point's statement."""
Encode = Callable[[str, str], list[int]]
Chances = Callable[[Sequence[Pair]], Sequence[float]]


@dataclass(frozen=True, slots=True)
class PointExample:
    point_id: str
    statement: str
    windows: tuple[str, ...]
    """The words of the untuned model's likeliest windows."""
    untuned: tuple[float, ...]
    """The untuned model's chance for each of them."""


@dataclass(frozen=True, slots=True)
class AnswerExample:
    question_id: str
    grade: float
    points: tuple[PointExample, ...]


# The loss


def soft_combine(scheme: Scheme, covered: "Mapping[str, torch.Tensor]") -> "torch.Tensor":
    """The same sum as `combine`, in a form that training can follow back to every chance."""
    import torch

    total = covered[scheme.points()[0].id].new_zeros(())
    for group in scheme.groups:
        earned = torch.stack([_earned(item, covered) for item in group.items])
        total = total + torch.topk(earned, group.need).values.sum()
    return torch.clamp(total, max=scheme.max_units) / scheme.max_units


def _earned(item: Item, covered: "Mapping[str, torch.Tensor]") -> "torch.Tensor":
    values = [point.units * covered[point.id] for point in item.points]
    rest = sum(values[1:], values[0].new_zeros(()))
    return values[0] + rest * (covered[item.points[0].id] if item.lead else 1.0)


def answer_loss(
    scheme: Scheme,
    probs: "Mapping[str, torch.Tensor]",
    untuned: "Mapping[str, torch.Tensor]",
    grade: float,
) -> "torch.Tensor":
    """The loss for one answer, from the chances of each point's training windows.

    A point counts with its likeliest window, as in marking. The loss is the squared difference
    between mark and grade, plus the mean squared distance from the untuned chances, times ANCHOR.
    """
    import torch

    covered = {point: chances.max() for point, chances in probs.items()}
    mark = soft_combine(scheme, covered)
    moved = torch.stack([((probs[point] - untuned[point]) ** 2).mean() for point in probs]).mean()
    return (mark - grade) ** 2 + ANCHOR * moved


# Running the model


def probabilities(model: Any, encode: Encode, pairs: Sequence[Pair]) -> "torch.Tensor":
    """The chance of each pair, all in one batch. Short ones are filled up, which a mask hides."""
    import torch

    rows = [encode(window, statement) for window, statement in pairs]
    width = max(len(row) for row in rows)
    fill = model.config.pad_token_id
    tokens = torch.tensor([row + [fill] * (width - len(row)) for row in rows])
    mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
    logits = model(input_ids=tokens, attention_mask=mask).logits
    place = entail.entailment_place(model.config.id2label)
    return cast("torch.Tensor", logits.softmax(-1)[:, place])


def in_batches(model: Any, encode: Encode) -> Chances:
    """The chances of any number of pairs, without learning. Pairs of similar length go together."""
    import torch

    model.eval()

    def run(pairs: Sequence[Pair]) -> list[float]:
        values = [0.0] * len(pairs)
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
        with torch.inference_mode():
            for first in range(0, len(order), BATCH):
                some = order[first : first + BATCH]
                found = probabilities(model, encode, [pairs[i] for i in some]).tolist()
                for i, value in zip(some, found, strict=True):
                    values[i] = value
        return values

    return run


def likeliest(scheme: Scheme, answer: str, chances: Chances, keep: int) -> list[Found]:
    """Each point's likeliest windows, the best one at the top. With `keep` 1 it equals `find`."""
    points, places = scheme.points(), windows(answer)
    if not places:
        return [Found(point.id, 0.0, 0, 0) for point in points]
    texts = score.window_texts(answer, places)
    values = chances([(text, point.statement) for point in points for text in texts])
    found = []
    for row, point in enumerate(points):
        own = [round(p, PLACES) for p in values[row * len(places) : (row + 1) * len(places)]]
        ranked = sorted(range(len(places)), key=lambda i: (-own[i], i))
        found += [Found(point.id, own[i], places[i].start, places[i].end) for i in ranked[:keep]]
    return found


# Learning


def training_examples(
    answers: Sequence[data.Answer], schemes: Mapping[str, Scheme], prepared: Mapping[str, Evidence]
) -> list[AnswerExample]:
    """The windows that `prepare` chose, in the same words that marking reads.

    An answer without words is left out: it has no window to learn from.
    """
    examples = []
    for answer in answers:
        found = [one for one in prepared[answer.id].found if one.end > 0]
        if not found:
            continue
        texts = score.window_texts(answer.text, [Window(one.start, one.end) for one in found])
        points = []
        for point in schemes[answer.question_id].points():
            own = [i for i, one in enumerate(found) if one.point_id == point.id]
            read, untuned = tuple(texts[i] for i in own), tuple(found[i].p for i in own)
            points.append(PointExample(point.id, point.statement, read, untuned))
        examples.append(AnswerExample(answer.question_id, answer.grade, tuple(points)))
    return examples


def freeze_to_last(model: Any, layers: int = LAST_LAYERS) -> list[str]:
    """Freeze all but the last layers and the classifier. Returns the names of what can learn."""
    depth = model.config.num_hidden_layers
    learning = tuple(f".encoder.layer.{i}." for i in range(depth - layers, depth))
    names = []
    for name, parameter in model.named_parameters():
        on = name.startswith(("classifier.", "pooler.")) or any(part in name for part in learning)
        parameter.requires_grad_(on)
        if on:
            names.append(name)
    return names


def example_loss(
    model: Any, encode: Encode, example: AnswerExample, scheme: Scheme
) -> "torch.Tensor":
    import torch

    pairs = [(text, point.statement) for point in example.points for text in point.windows]
    values = probabilities(model, encode, pairs)
    parts = torch.split(values, [len(point.windows) for point in example.points])
    probs = {point.point_id: part for point, part in zip(example.points, parts, strict=True)}
    untuned = {point.point_id: torch.tensor(point.untuned) for point in example.points}
    return answer_loss(scheme, probs, untuned, example.grade)


def tune_fold(
    model: Any,
    encode: Encode,
    examples: Sequence[AnswerExample],
    schemes: Mapping[str, Scheme],
    *,
    seed: int,
    lr: float = LR,
    epochs: int = EPOCHS,
) -> Any:
    """Train on these answers, one at a time, in a new order each epoch. Returns the model.

    The seed sets the order and the dropout, so a fit can be repeated.
    """
    import torch

    torch.manual_seed(seed)
    freeze_to_last(model)
    learning = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimiser = torch.optim.Adam(learning, lr=lr)
    order = list(range(len(examples)))
    mixer = random.Random(seed)  # noqa: S311
    model.train()
    for _ in range(epochs):
        mixer.shuffle(order)
        for i in order:
            loss = example_loss(model, encode, examples[i], schemes[examples[i].question_id])
            if not torch.isfinite(loss):
                raise marks.MarksError("the loss is no longer a number")
            optimiser.zero_grad()
            torch.autograd.backward(loss)
            optimiser.step()
    return model.eval()


# The 8-bit file


def export_int8(model: Any, home: Path, out: Path) -> Path:
    """Save the model as an 8-bit ONNX file, made like the published one, with the files it needs.

    The export records one run of the model. So the 32-bit export is checked at other lengths too:
    it has to give the model's own results there before it is made smaller.
    """
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    class Logits(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

    small, full = out / entail.SMALL, out / "full.onnx"
    small.parent.mkdir(parents=True, exist_ok=True)
    tokens = _some_tokens(model, 12)
    names = ["input_ids", "attention_mask"]
    torch.onnx.export(
        Logits().eval(),
        (tokens, torch.ones_like(tokens)),
        str(full),
        input_names=names,
        output_names=["logits"],
        dynamic_axes={
            **{name: {0: "batch", 1: "length"} for name in names},
            "logits": {0: "batch"},
        },
        opset_version=OPSET,
        dynamo=False,
    )
    check_export(model, full)
    quantize_dynamic(
        str(full),
        str(small),
        weight_type=QuantType.QInt8,
        per_channel=PER_CHANNEL,
        extra_options={"MatMulConstBOnly": ONLY_WEIGHTS},
    )
    full.unlink()
    for file in ("config.json", "tokenizer.json"):
        shutil.copyfile(home / file, out / file)
    return small


def _some_tokens(model: Any, length: int) -> "torch.Tensor":
    import torch

    return torch.arange(length).remainder(model.config.vocab_size - 1).add(1).unsqueeze(0)


def check_export(model: Any, path: Path) -> None:
    """Raise ModelError unless the exported file gives the model's results at several lengths."""
    import torch

    run = entail.onnx_logits(path)
    for length in CHECKED_LENGTHS:
        tokens = _some_tokens(model, length)
        with torch.inference_mode():
            wanted = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits[0]
        if not torch.allclose(torch.tensor(run(tokens[0].tolist())), wanted, atol=1e-3, rtol=1e-3):
            raise entail.ModelError(f"the exported file differs from the model at {length} tokens")


# The steps. Each one refuses work that is missing, broken, or made from something else.


def origin(name: str) -> dict[str, Any]:
    """What a step is made from: code, data, schemes, the weights to start from and the settings."""
    return {
        **marks.origin(START, entail.FULL, marks.commit()),
        "scorer": name,
        "comparison_only": name != TUNED,
        "libraries": marks.libraries(LIBRARIES),
        "settings": {
            "learning_rate": LR,
            "epochs": EPOCHS,
            "last_layers": LAST_LAYERS,
            "windows_per_point": TRAIN_WINDOWS,
            "anchor": ANCHOR,
            "opset": OPSET,
            "scale_per_channel": PER_CHANNEL,
            "only_weights_in_8_bits": ONLY_WEIGHTS,
        },
    }


def folder(name: str) -> Path:
    return data.ROOT / ".cache" / "tuned" / name


def input_hash(answers: Iterable[data.Answer], schemes: Mapping[str, Scheme]) -> str:
    """The SHA-256 of all that a model reads about these answers: every window and statement."""
    digest = hashlib.sha256()
    for answer in answers:
        texts = score.window_texts(answer.text, windows(answer.text))
        statements = [point.statement for point in schemes[answer.question_id].points()]
        digest.update(json.dumps([answer.id, texts, statements]).encode())
    return digest.hexdigest()


def _prepared_from() -> dict[str, Any]:
    return {**origin(LIKELIEST), "input": input_hash(data.load("dev"), marks.dev_schemes())}


def prepare(minutes: float) -> int:
    """Find the untuned model's likeliest windows in every answer. Returns how many are left."""

    def start() -> marks.Look:
        entail.check(START, entail.FULL)
        home = entail.folder(START)
        chances = in_batches(entail.torch_model(home), entail.encoder(home))
        return partial(likeliest, chances=chances, keep=TRAIN_WINDOWS)

    path, schemes = marks.evidence_path(LIKELIEST), marks.dev_schemes()
    return marks.collect(path, _prepared_from(), data.load("dev"), schemes, start, minutes * 60)


def prepared() -> dict[str, Evidence]:
    """What `prepare` found, once it covers every development answer."""
    path = marks.evidence_path(LIKELIEST)
    found = _read(path, _prepared_from(), data.load("dev"))
    return {one.answer_id: one for one in found}


def split(fold: int) -> tuple[list[data.Answer], list[data.Answer]]:
    """The answers of the other folds, to learn from, and the fold's own, which are only marked."""
    own = set(data.folds()[fold])
    answers = data.load("dev")
    learn = [answer for answer in answers if answer.question_id not in own]
    return learn, [answer for answer in answers if answer.question_id in own]


def _tuned_from(name: str) -> dict[str, Any]:
    path = marks.evidence_path(LIKELIEST)
    if not path.exists():
        raise marks.MarksError("the untuned model has not been run over the answers yet")
    return {**origin(name), "likeliest": entail.digest(path)}


def _fit_from(fold: int, seed: int) -> tuple[Path, dict[str, Any]]:
    return folder(f"f{fold}-s{seed}"), {**_tuned_from(TUNED), "fold": fold, "seed": seed}


def fit(fold: int, seed: int, minutes: float) -> int:
    """Learn from the other folds and look for the points in this one. Returns how many are left.

    Learning starts again if it was cut off. Looking goes on where it stopped.
    """
    stop = time.monotonic() + minutes * 60
    out, made_from = _fit_from(fold, seed)
    learn, own = split(fold)
    schemes = marks.dev_schemes()
    if not (out / RECORD).exists():
        examples = training_examples(learn, schemes, prepared())
        entail.check(START, entail.FULL)
        home = entail.folder(START)
        encode = entail.encoder(home)
        shutil.rmtree(out, ignore_errors=True)
        model = tune_fold(entail.torch_model(home), encode, examples, schemes, seed=seed)
        look = partial(likeliest, chances=in_batches(model, encode), keep=1)
        some, path = marks.sample(own), out / FOUND_FULL
        marks.collect(path, made_from, some, schemes, lambda: look, float("inf"))
        _write_record(out, made_from, export_int8(model, home, out))
    head = read_record(out, made_from)
    return marks.collect(out / FOUND, head, own, schemes, _with_file(out), stop - time.monotonic())


def _with_file(out: Path) -> Callable[[], marks.Look]:
    """Loads the 8-bit file in a folder, to look for points in the same way as with any model."""
    return lambda: partial(find, chance=entail.open_model(out))


def _write_record(out: Path, made_from: dict[str, Any], file: Path) -> None:
    """Written at the very end. A folder without it was cut off."""
    part = out / f"{RECORD}.part"
    part.write_text(
        json.dumps({**made_from, "file": entail.digest(file)}, indent=1) + "\n", "utf-8"
    )
    part.replace(out / RECORD)


def read_record(out: Path, made_from: dict[str, Any]) -> dict[str, Any]:
    """The record of a finished export. Refuses one that isn't what was asked for."""
    try:
        text = (out / RECORD).read_text(encoding="utf-8")
    except FileNotFoundError:
        raise marks.MarksError(f"{out.name}: not finished yet") from None
    try:
        record: Any = json.loads(text)
    except ValueError:
        raise marks.MarksError(f"{out.name}: {RECORD} can't be read. Remove the folder.") from None
    small = out / entail.SMALL
    if not isinstance(record, dict) or record != {**made_from, "file": record.get("file")}:
        raise marks.MarksError(f"{out.name} was made from something else. Remove the folder.")
    if not small.is_file() or entail.digest(small) != record["file"]:
        raise marks.MarksError(f"{out.name}: the 8-bit file isn't the one that was saved")
    return record


@dataclass(frozen=True, slots=True)
class Fit:
    file: str
    """The SHA-256 of its 8-bit file."""
    found: list[Evidence]
    """What that file found in every answer of the fold it did not learn from."""
    full: list[Evidence]
    """What the model found with 32 bits, in the sample."""


def finished(fold: int, seed: int) -> Fit:
    """A finished fit. Refuses one that is missing, broken, or not the one asked for."""
    out, made_from = _fit_from(fold, seed)
    head = read_record(out, made_from)
    own = split(fold)[1]
    full = _read(out / FOUND_FULL, made_from, marks.sample(own))
    return Fit(head["file"], _read(out / FOUND, head, own), full)


def every_fit() -> dict[tuple[int, int], Fit]:
    """A finished fit for every fold and seed. Refuses if one of them is not there."""
    return {(fold, seed): finished(fold, seed) for seed in SEEDS for fold in data.folds()}


def _files(fits: Mapping[tuple[int, int], Fit]) -> dict[str, Any]:
    return {"files": {f"f{fold}-s{seed}": one.file for (fold, seed), one in fits.items()}}


def _read(path: Path, head: dict[str, Any], answers: Iterable[data.Answer]) -> list[Evidence]:
    """Saved evidence, if it is made from what is here now and covers exactly these answers."""
    if not path.exists():
        raise marks.MarksError(f"{path.parent.name}/{path.name}: not there yet")
    found = list(marks.read(path, head))
    if sorted(one.answer_id for one in found) != sorted(answer.id for answer in answers):
        raise marks.MarksError(f"{path.parent.name}/{path.name} doesn't cover every answer")
    return found


def combine() -> None:
    """Average the seeds, and also keep each seed alone. Refuses unless every fit is finished."""
    fits, folds = every_fit(), data.folds()
    small = [[one for fold in folds for one in fits[fold, seed].found] for seed in SEEDS]
    full = [[one for fold in folds for one in fits[fold, seed].full] for seed in SEEDS]
    found = {TUNED: average_seeds(small), f"{TUNED}-full": average_seeds(full)}
    found |= {f"{TUNED}-s{seed}": one for seed, one in zip(SEEDS, small, strict=True)}
    for name, evidence in found.items():
        lines = [{**_tuned_from(name), **_files(fits)}, *map(asdict, evidence)]
        text = "\n".join(map(json.dumps, lines)) + "\n"
        marks.evidence_path(name).write_text(text, encoding="utf-8")


def average_seeds(seeds: Sequence[Sequence[Evidence]]) -> list[Evidence]:
    """The mean chance of every point, with the window of the seed that was surest of it."""
    by_answer: dict[str, list[Evidence]] = {}
    for one in (one for seed in seeds for one in seed):
        by_answer.setdefault(one.answer_id, []).append(one)
    combined = []
    for answer_id, several in by_answer.items():
        points = {tuple(found.point_id for found in one.found) for one in several}
        if len(points) != 1 or len(several) != len(seeds):
            raise marks.MarksError("the seeds cover different answers or points")
        means = []
        for same in zip(*(one.found for one in several), strict=True):
            best = max(same, key=lambda found: found.p)
            p = round(sum(found.p for found in same) / len(same), PLACES)
            means.append(Found(best.point_id, p, best.start, best.end))
        combined.append(Evidence(answer_id, several[0].question_id, tuple(means)))
    return combined


# What the export changes


def spread(answers: Iterable[data.Answer], count: int) -> list[data.Answer]:
    """Answers with the smallest IDs, taken from each question in turn. IDs are hashes."""
    turn: dict[str, int] = {}
    order = []
    for answer in sorted(answers, key=lambda one: one.id):
        turn[answer.question_id] = turn.get(answer.question_id, 0) + 1
        order.append((turn[answer.question_id], answer.question_id, answer))
    return [answer for _, _, answer in sorted(order, key=lambda one: one[:2])[:count]]


def export_untuned(count: int, minutes: float) -> int:
    """Make an 8-bit file of the untuned model and look for the points of some answers with it.

    Returns how many of them are left.
    """
    stop = time.monotonic() + minutes * 60
    out, made_from = folder("untuned"), origin(EXPORTED)
    if not (out / RECORD).exists():
        entail.check(START, entail.FULL)
        home = entail.folder(START)
        shutil.rmtree(out, ignore_errors=True)
        _write_record(out, made_from, export_int8(entail.torch_model(home), home, out))
    head, some = read_record(out, made_from), spread(data.load("dev"), count)
    path, schemes = marks.evidence_path(EXPORTED), marks.dev_schemes()
    return marks.collect(path, head, some, schemes, _with_file(out), stop - time.monotonic())


def save(name: str, private: Path) -> str:
    """Write a scorer's marks to the folder and add their hash to the list in the repository.

    What the list says about other scorers stays as it is.
    """
    path = marks.evidence_path(name)
    if not path.exists():
        raise marks.MarksError(f"{name}: no evidence yet")
    head = json.loads(path.read_text(encoding="utf-8").split("\n", 1)[0])
    # Made at an earlier commit is fine. The marks name that commit, and the files' hashes.
    kept = {key: head[key] for key in ("commit", "likeliest", "files", "file") if key in head}
    found = list(marks.read(path, {**origin(name), **kept}))
    body = marks.window_marks(found, data.load("dev"), marks.dev_schemes())
    listed = data.ROOT / marks.SEAL
    seal = json.loads(listed.read_text(encoding="utf-8"))
    seal[name] = marks.write(private, name, {**head, "marked_by": marks.commit()}, body)
    listed.write_text(json.dumps(seal, indent=2) + "\n", encoding="utf-8")
    return str(seal[name]["sha256"])


def _is_done(args: argparse.Namespace) -> None:
    """Raise MarksError unless the step's result is there and is the one asked for."""
    if args.step == "prepare":
        prepared()
    elif args.step == "fit":
        finished(args.fold, args.seed)
    else:
        head = {**_tuned_from(TUNED), **_files(every_fit())}
        _read(marks.evidence_path(TUNED), head, data.load("dev"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m saidheard.tune", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    one = {
        "prepare": steps.add_parser("prepare", help="run the untuned model over all answers"),
        "fit": steps.add_parser("fit", help="learn from all folds but one, and mark that one"),
        "combine": steps.add_parser("combine", help="average the seeds"),
        "export": steps.add_parser("export", help="see what the export changes, without tuning"),
        "save": steps.add_parser("save", help="write a scorer's marks"),
    }
    for name in ("prepare", "fit", "export"):
        one[name].add_argument("--minutes", type=float, default=40, help="stop after this long")
    for name in ("prepare", "fit", "combine"):
        one[name].add_argument("--check", action="store_true", help="only say whether it is done")
    one["fit"].add_argument("--fold", type=int, required=True, choices=sorted(data.folds()))
    one["fit"].add_argument("--seed", type=int, required=True, choices=SEEDS)
    one["export"].add_argument("--answers", type=int, default=40, help="how many answers")
    names = (TUNED, *(f"{TUNED}-s{seed}" for seed in SEEDS), EXPORTED)
    one["save"].add_argument("scorer", choices=names)
    one["save"].add_argument("folder", type=Path)
    args = parser.parse_args(argv)
    begun, left = time.monotonic(), 0
    what = f"fold {args.fold} seed {args.seed}" if args.step == "fit" else args.step
    try:
        if getattr(args, "check", False):
            _is_done(args)
            print(f"{what}: done")
            return 0
        if args.step == "prepare":
            left = prepare(args.minutes)
        elif args.step == "fit":
            left = fit(args.fold, args.seed, args.minutes)
        elif args.step == "combine":
            combine()
        elif args.step == "export":
            left = export_untuned(args.answers, args.minutes)
            if left == 0:
                some = spread(data.load("dev"), args.answers)
                other = list(marks.read(marks.evidence_path(EXPORTED)))
                print(_apart(marks.differences(marks.saved(START)[1], other, some)))
        else:
            print(f"{args.scorer}  {save(args.scorer, args.folder)}")
    except (data.DataError, entail.ModelError, marks.MarksError) as error:
        print(f"saidheard: {error}", file=sys.stderr)
        return 1
    unit = 1 if sys.platform == "darwin" else 1024
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 1e9
    print(f"{what}: {left} answers left, {time.monotonic() - begun:.0f} s, {peak:.2f} GB at most")
    return 3 if left else 0


def _apart(points: Sequence[tuple[float, bool]]) -> str:
    distances = [distance for distance, _ in points]
    near = sum(distance <= 0.05 for distance in distances)
    same = sum(agree for _, agree in points)
    return (
        f"points: {len(points)}, median difference {statistics.median(distances):.4f}, "
        f"{near} at most 0.05 apart, {same} with the same decision"
    )


if __name__ == "__main__":
    sys.exit(main())
