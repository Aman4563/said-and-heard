"""Tune an entailment model on the development answers. No locked answer is read.

People graded whole answers, not single points. So the loss compares the mark that the points add
up to with the grade. It also keeps the chances near the untuned model's, so that "covered" keeps
its meaning.

`prepare` runs the untuned model once over all answers. `fit` learns from all folds but one, makes
an 8-bit file and looks for the points in the fold it left out. `export` puts the untuned model
through the same export and looks for the points with that file. `save` averages the seeds and
writes the marks of every scorer, and `compare` shows how close the files of a model are to each
other. None of them shows how well a scorer agrees with people.

The steps can run on several machines of one type. What they leave are IDs, numbers and hashes.
"""

import argparse
import hashlib
import json
import math
import random
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from saidheard import data, entail, marks, score
from saidheard.scheme import Item, Scheme
from saidheard.score import PLACES, Evidence, Found, find
from saidheard.windows import Window, windows

if TYPE_CHECKING:
    import torch

START = "nli-small"
"""The model that is tuned."""
TUNED = f"{START}-tuned"
LIKELIEST = f"{START}-likeliest"
EXPORTED = f"{START}-exported"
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
FOUND, FOUND_FULL = "evidence.jsonl", "full.jsonl"
"""In a fit's folder: what its 8-bit file found in its fold, and its 32 bits in a sample of it."""
EXPORT_SAMPLE = 40
"""How many answers were set beforehand to compare the published file with one made here."""
FIRST_MARKS = "eval/marks/51662440922"
"""The marks of the first attempt. The scorers that are not tuned have to give the same again."""

DECIDES = (*marks.DECIDES, "src/saidheard/tune.py")
"""What the evidence from these steps depends on."""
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
    for turn in range(1, epochs + 1):
        mixer.shuffle(order)
        for i in order:
            loss = example_loss(model, encode, examples[i], schemes[examples[i].question_id])
            if not torch.isfinite(loss):
                raise marks.MarksError("the loss is no longer a number")
            optimiser.zero_grad()
            torch.autograd.backward(loss)
            optimiser.step()
        print(f"learnt from every answer, {turn} of {epochs} times", flush=True)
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


def _look(
    path: Path, head: dict[str, Any], some: Sequence[data.Answer], start: Callable[[], marks.Look]
) -> None:
    """Look for the points of these answers and save what is found."""
    marks.collect(path, head, some, marks.dev_schemes(), start, math.inf)


def _prepared_from() -> dict[str, Any]:
    return {**origin(LIKELIEST), "input": input_hash(data.load("dev"), marks.dev_schemes())}


def prepare() -> None:
    """Find the untuned model's likeliest windows in every answer."""

    def start() -> marks.Look:
        entail.check(START, entail.FULL)
        home = entail.folder(START)
        chances = in_batches(entail.torch_model(home), entail.encoder(home))
        return partial(likeliest, chances=chances, keep=TRAIN_WINDOWS)

    _look(marks.evidence_path(LIKELIEST), _prepared_from(), data.load("dev"), start)


def prepared() -> tuple[str, dict[str, Evidence]]:
    """What `prepare` found in every development answer, with the hash of the file."""
    path, answers = marks.evidence_path(LIKELIEST), data.load("dev")
    head, found = marks.read_back(path, _prepared_from(), answers, DECIDES, TRAIN_WINDOWS)
    return head["evidence"], {one.answer_id: one for one in found}


def split(fold: int) -> tuple[list[data.Answer], list[data.Answer]]:
    """The answers of the other folds, to learn from, and the fold's own, which are only marked."""
    own = set(data.folds()[fold])
    answers = data.load("dev")
    learn = [answer for answer in answers if answer.question_id not in own]
    return learn, [answer for answer in answers if answer.question_id in own]


def fit_name(fold: int, seed: int) -> str:
    return f"f{fold}-s{seed}"


def _fit_from(fold: int, seed: int, likeliest: str) -> dict[str, Any]:
    return {**origin(TUNED), "likeliest": likeliest, "fold": fold, "seed": seed, "file": None}


def fit(fold: int, seed: int) -> None:
    """Learn from the other folds, make an 8-bit file and look for the points in this fold.

    A fit counts from the moment its folder has its own name. One that was cut off starts again
    from the beginning, and one that is finished can't be replaced.
    """
    out = folder(fit_name(fold, seed))
    if out.exists():
        raise marks.MarksError(f"{out.name} is finished. It counts, so it isn't made again.")
    part = folder(f"{out.name}.part")
    shutil.rmtree(part, ignore_errors=True)
    file_hash, found = prepared()
    head = _fit_from(fold, seed, file_hash)
    learn, own = split(fold)
    schemes = marks.dev_schemes()
    examples = training_examples(learn, schemes, found)
    entail.check(START, entail.FULL)
    home = entail.folder(START)
    encode = entail.encoder(home)
    model = tune_fold(entail.torch_model(home), encode, examples, schemes, seed=seed)
    head["file"] = entail.digest(export_int8(model, home, part))
    wide = partial(likeliest, chances=in_batches(model, encode), keep=1)
    _look(part / FOUND_FULL, _wide(head), marks.sample(own), lambda: wide)
    _look(part / FOUND, head, own, _with_file(part))
    part.rename(out)


def _wide(head: dict[str, Any]) -> dict[str, Any]:
    """The header for what the model itself found, with its 32 bits."""
    return {**head, "scorer": marks.label(head["scorer"], entail.FULL)}


def _with_file(out: Path) -> Callable[[], marks.Look]:
    """Loads the 8-bit file in a folder, to look for points in the same way as with any model."""
    return lambda: partial(find, chance=entail.open_model(out))


@dataclass(frozen=True, slots=True)
class Fit:
    head: dict[str, Any]
    """What it was made from and where, with the hashes of its 8-bit file and its evidence."""
    found: list[Evidence]
    """What the 8-bit file found in every answer of the fold it did not learn from."""
    full: list[Evidence]
    """What the model found with 32 bits, in the sample."""


def finished(fold: int, seed: int, likeliest: str) -> Fit:
    """A finished fit. Refuses one that is missing, broken, or not the one asked for."""
    out, own = folder(fit_name(fold, seed)), split(fold)[1]
    wanted = _fit_from(fold, seed, likeliest)
    head, found = marks.read_back(out / FOUND, wanted, own, DECIDES)
    other, full = marks.read_back(out / FOUND_FULL, _wide(wanted), marks.sample(own), DECIDES)
    if any(head[key] != other[key] for key in marks.OWN):
        raise marks.MarksError(f"{out.name}: its two files come from different attempts")
    return Fit(head, found, full)


def every_fit() -> dict[tuple[int, int], Fit]:
    """A finished fit for every fold and seed. Refuses if one is missing or from another run."""
    likeliest, _ = prepared()
    fits = {(f, seed): finished(f, seed, likeliest) for seed in SEEDS for f in data.folds()}
    marks.check_setup(fit.head for fit in fits.values())
    if len({(fit.head["commit"], _run_of(fit.head)) for fit in fits.values()}) > 1:
        raise marks.MarksError("the fits are not all from one commit and one run")
    return fits


def _run_of(head: Mapping[str, Any]) -> str:
    """The run without the attempt: a job that failed may have run again."""
    return str(head["run"]).split("/")[0]


def joined(name: str, fits: Mapping[tuple[int, int], Fit]) -> dict[str, Any]:
    """The header of what several fits found together, and what each of them says about itself."""
    heads = {fit_name(*key): fit.head for key, fit in fits.items()}
    shared = {**next(iter(heads.values())), "scorer": name, "comparison_only": name != TUNED}
    kinds = sorted({head["machine"] for head in heads.values()})
    for key in ("fold", "seed", "run", "file", "evidence"):
        del shared[key]
    each = ("machine", "run", "file", "evidence")
    return {
        **shared,
        "machine": "; ".join([kinds[0], *(kind.split(", ", 1)[1] for kind in kinds[1:])]),
        "fits": {name: {key: head[key] for key in each} for name, head in heads.items()},
    }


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


def export() -> None:
    """Make an 8-bit file of the untuned model and look for the points of all answers with it."""
    out = folder("untuned")
    entail.check(START, entail.FULL)
    home = entail.folder(START)
    shutil.rmtree(out, ignore_errors=True)
    file = export_int8(entail.torch_model(home), home, out)
    head = {**origin(EXPORTED), "file": entail.digest(file)}
    _look(marks.evidence_path(EXPORTED), head, data.load("dev"), _with_file(out))


def exported() -> tuple[dict[str, Any], list[Evidence]]:
    path = marks.evidence_path(EXPORTED)
    return marks.read_back(path, {**origin(EXPORTED), "file": None}, data.load("dev"), DECIDES)


# The marks


def gather() -> dict[str, marks.Made]:
    """The marks of the tuned model, of each seed alone, and of the untuned model's own export."""
    fits, answers, schemes = every_fit(), data.load("dev"), marks.dev_schemes()
    found = {EXPORTED: exported()}
    seeds = []
    for seed in SEEDS:
        own = {key: fit for key, fit in fits.items() if key[1] == seed}
        seeds.append([one for fit in own.values() for one in fit.found])
        found[f"{TUNED}-s{seed}"] = joined(f"{TUNED}-s{seed}", own), seeds[-1]
    found[TUNED] = joined(TUNED, fits), average_seeds(seeds)
    return {
        name: (head, marks.window_marks(evidence, answers, schemes))
        for name, (head, evidence) in found.items()
    }


def save(private: Path) -> dict[str, Any]:
    """Write the marks of every scorer to the folder, and their hashes to the repository.

    Nothing is written unless all of them are there and were made on one type of machine.
    """
    return marks.save(private, {**marks.gather(), **gather()})


def compare() -> list[str]:
    """How close the files of a model are to each other. This says nothing about the grades."""
    answers, folds, fits = data.load("dev"), data.folds(), every_fit()
    published, own = marks.saved(START)[1], exported()[1]
    small = average_seeds([[x for f in folds for x in fits[f, seed].found] for seed in SEEDS])
    full = average_seeds([[x for f in folds for x in fits[f, seed].full] for seed in SEEDS])
    some = spread(answers, EXPORT_SAMPLE)
    pairs = {
        f"untuned, published file and own export, {len(some)} answers": (published, own, some),
        "untuned, published file and own export, all answers": (published, own, answers),
        "tuned, 8 bits and 32 bits, the sample": (small, full, marks.sample(answers)),
    }
    return [f"{text}: {_apart(marks.differences(*three))}" for text, three in pairs.items()]


def _apart(points: Sequence[tuple[float, bool]]) -> str:
    distances = [distance for distance, _ in points]
    near = sum(distance <= 0.05 for distance in distances) / len(points)
    same = sum(agree for _, agree in points) / len(points)
    return (
        f"{len(points)} points, median difference {statistics.median(distances):.4f}, "
        f"{near:.1%} at most 0.05 apart, {same:.1%} with the same decision"
    )


# The first attempt's marks


def as_before(folder: Path) -> list[str]:
    """Say for how many answers each scorer that is not tuned gave what it gave the first time.

    An answer counts if its mark and every point's value, decision and window are the same.

    This shows counts only, no mark, no grade and no agreement with people.
    """
    lines, others = [], []
    for name in marks.SCORERS:
        paths = [data.ROOT / FIRST_MARKS / f"{name}.json", folder / f"{name}.json"]
        if not all(path.exists() for path in paths):
            lines.append(f"{name}: not compared, as a file of marks is missing")
            others.append(name)
            continue
        first, now = (json.loads(path.read_text(encoding="utf-8")) for path in paths)
        one, two = ({x["answer_id"]: x for x in saved["answers"]} for saved in (first, now))
        every = one.keys() | two.keys()
        same = sum(one.get(answer) == two.get(answer) for answer in every)
        line = f"{name}: {same} of {len(every)} answers with the same mark and points as before"
        cutoffs = first.get("cutoffs") == now.get("cutoffs")
        lines.append(line if cutoffs else f"{line}, other cut-offs")
        if same < len(every) or not cutoffs:
            others.append(name)
    if others:
        # GitHub shows such a line at the top of the run.
        lines.append(
            "::warning::Not all marks and points are the same as in the first attempt: "
            f"{', '.join(others)}. The new marks are saved as they are."
        )
    else:
        lines.append("All of them are the same as in the first attempt.")
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m saidheard.tune", description=__doc__)
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("prepare", help="run the untuned model over all answers")
    one = steps.add_parser("fit", help="learn from all folds but one, and mark that one")
    one.add_argument("--fold", type=int, required=True, choices=sorted(data.folds()))
    one.add_argument("--seed", type=int, required=True, choices=SEEDS)
    steps.add_parser("export", help="run the untuned model from an 8-bit file that is made here")
    steps.add_parser("save", help="write the marks").add_argument("folder", type=Path)
    again = steps.add_parser("as-before", help="compare saved marks with the first attempt's")
    again.add_argument("folder", type=Path)
    steps.add_parser("compare", help="how close the files of a model are to each other")
    args = parser.parse_args(argv)
    begun = time.monotonic()
    try:
        if args.step == "prepare":
            prepare()
        elif args.step == "fit":
            fit(args.fold, args.seed)
        elif args.step == "export":
            export()
        elif args.step == "save":
            for name, entry in save(args.folder).items():
                print(f"{name}  {entry['sha256']}")
        elif args.step == "as-before":
            print("\n".join(as_before(args.folder)))
        else:
            print("\n".join(compare()))
    except (data.DataError, entail.ModelError, marks.MarksError) as error:
        print(f"saidheard: {error}", file=sys.stderr)
        return 1
    print(f"{args.step}: {time.monotonic() - begun:.0f} s, {marks.peak():.2f} GB at most")
    return 0


if __name__ == "__main__":
    sys.exit(main())
