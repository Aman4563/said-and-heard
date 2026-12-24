"""Round-1 tuning of an entailment model on the development answers, out of fold.

The loss compares the combined soft mark with the human grade (SAF grades answers, not points),
and holds the per-window probabilities near the untuned model's, so "covered" keeps its meaning.
Nothing here reads a locked answer. The gate scores with an int8 file, so a tuned model is exported
and quantized the same way before it marks anything.
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from saidheard import data, entail
from saidheard.scheme import Scheme, load_scheme
from saidheard.score import find
from saidheard.windows import quote, windows

if TYPE_CHECKING:
    import torch

LR = 2e-5
EPOCHS = 3
LAST_LAYERS = 4
"""Round 1: the last 4 transformer layers and the classifier are trained, the rest is frozen."""
TRAIN_WINDOWS = 3
"""Training uses the untuned model's likeliest windows per point; marking uses all of them."""
ANCHOR = 0.1
"""Weight on keeping the probabilities near the untuned model's."""
SEEDS = (1, 2, 3)


@dataclass(frozen=True, slots=True)
class PointExample:
    point_id: str
    statement: str
    windows: tuple[str, ...]
    """The text of the untuned model's likeliest windows for this point."""
    untuned: tuple[float, ...]
    """The untuned probability of each of those windows."""


@dataclass(frozen=True, slots=True)
class AnswerExample:
    answer_id: str
    question_id: str
    grade: float
    points: tuple[PointExample, ...]


def soft_combine(scheme: Scheme, covered: "Mapping[str, torch.Tensor]") -> "torch.Tensor":
    """combine() for tensors, so a mark can be differentiated back to the probabilities.

    It must give the same number as saidheard.scheme.combine on the same inputs.
    """
    import torch

    total = covered[scheme.points()[0].id].new_zeros(())
    for group in scheme.groups:
        earned = torch.stack([_earned(item, covered) for item in group.items])
        total = total + torch.topk(earned, group.need).values.sum()
    mark = torch.clamp(total, max=scheme.max_units) / scheme.max_units
    return mark


def _earned(item: Any, covered: "Mapping[str, torch.Tensor]") -> "torch.Tensor":
    values = [point.units * covered[point.id] for point in item.points]
    rest = sum(values[1:], values[0].new_zeros(()))
    earned = values[0] + rest * (covered[item.points[0].id] if item.lead else 1.0)
    return cast("torch.Tensor", earned)


def training_examples(
    answers: Sequence[data.Answer], schemes: Mapping[str, Scheme], chance: "entail.Entailment"
) -> list[AnswerExample]:
    """For every answer, the untuned model's likeliest windows per point and their probabilities."""
    examples = []
    for answer in answers:
        places = windows(answer.text)
        texts = [quote(answer.text, place.start, place.end) for place in places]
        points = []
        for mark in find(schemes[answer.question_id], answer.text, chance):
            statement = _statement(schemes, answer, mark)
            scored = sorted((chance(text, statement), i) for i, text in enumerate(texts))
            top = scored[-TRAIN_WINDOWS:]
            points.append(
                PointExample(
                    mark.point_id,
                    statement,
                    tuple(texts[i] for _, i in top),
                    tuple(p for p, _ in top),
                )
            )
        examples.append(AnswerExample(answer.id, answer.question_id, answer.grade, tuple(points)))
    return examples


def _statement(schemes: Mapping[str, Scheme], answer: data.Answer, mark: Any) -> str:
    return next(p.statement for p in schemes[answer.question_id].points() if p.id == mark.point_id)


def answer_loss(
    scheme: Scheme,
    probs: "Mapping[str, torch.Tensor]",
    untuned: "Mapping[str, torch.Tensor]",
    grade: float,
) -> "torch.Tensor":
    """The loss for one answer.

    `probs` and `untuned` hold, per point, the probabilities of that point's training windows. A
    point's value is the likeliest window, so the soft mark uses the best window as marking does.
    The loss is the squared error of the mark against the grade, plus a pull back to the untuned
    probabilities so that "covered" keeps its meaning.
    """
    import torch

    covered = {pid: window.max() for pid, window in probs.items()}
    mark = soft_combine(scheme, covered)
    anchor = torch.stack([((probs[pid] - untuned[pid]) ** 2).mean() for pid in probs]).mean()
    return (mark - grade) ** 2 + ANCHOR * anchor


def freeze_to_last(model: Any, layers: int = LAST_LAYERS) -> list[str]:
    """Freeze everything but the last `layers` transformer layers and the classifier.

    Returns the names of the parameters left trainable, so a test and the report can check them.
    """
    import re

    depth = model.config.num_hidden_layers
    keep = {str(n) for n in range(depth - layers, depth)}
    trainable = []
    for name, parameter in model.named_parameters():
        layer = re.search(r"\.layer\.(\d+)\.", name)
        on = (
            (layer is not None and layer.group(1) in keep)
            or "classifier" in name
            or "pooler" in name
        )
        parameter.requires_grad_(on)
        if on:
            trainable.append(name)
    return trainable


def tune_fold(
    model: Any,
    encode: "Callable[[str, str], tuple[Sequence[int], Sequence[int]]]",
    examples: Sequence[AnswerExample],
    schemes: Mapping[str, Scheme],
    *,
    seed: int,
    lr: float = LR,
    epochs: int = EPOCHS,
) -> Any:
    """Train the model on these answers and return it. The caller passes the answers of five folds.

    `encode` turns a window and a statement into token ids and a mask. The model is frozen to its
    last layers first. One answer is one training step; its loss is answer_loss.
    """
    import torch

    freeze_to_last(model)
    optimiser = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=lr)
    order = list(range(len(examples)))
    rng = __import__("random").Random(seed)
    model.train()
    for _ in range(epochs):
        rng.shuffle(order)
        for index in order:
            example = examples[index]
            probs, untuned = {}, {}
            for point in example.points:
                ids = [encode(window, point.statement) for window in point.windows]
                batch = torch.tensor([tokens for tokens, _ in ids])
                mask = torch.tensor([m for _, m in ids])
                logits = model(input_ids=batch, attention_mask=mask).logits
                probs[point.point_id] = logits.softmax(-1)[:, _entailment(model)]
                untuned[point.point_id] = torch.tensor(point.untuned)
            loss = answer_loss(schemes[example.question_id], probs, untuned, example.grade)
            optimiser.zero_grad()
            backward: Any = loss.backward
            backward()
            optimiser.step()
    return model.eval()


def _entailment(model: Any) -> int:
    labels = model.config.id2label
    return next(int(i) for i, label in labels.items() if str(label).casefold() == "entailment")


def average_seeds(per_seed: "Sequence[Sequence[Any]]") -> list[Any]:
    """Average the probabilities of the same answers across seeds; keep the likeliest seed's window.

    Each input is one seed's evidence (saidheard.score.Evidence). The marking uses probabilities, so
    they are averaged; the window is kept from the seed that gave the highest probability, so the
    quote still comes from a real window.
    """
    from saidheard.score import Evidence, Found

    by_answer: dict[str, list[Any]] = {}
    for seed in per_seed:
        for one in seed:
            by_answer.setdefault(one.answer_id, []).append(one)
    combined = []
    for answer_id, seeds in by_answer.items():
        if len({tuple(f.point_id for f in one.found) for one in seeds}) != 1:
            raise ValueError(f"{answer_id}: the seeds cover different points")
        found = []
        for place, _ in enumerate(seeds[0].found):
            marks = [one.found[place] for one in seeds]
            mean = sum(m.p for m in marks) / len(marks)
            best = max(marks, key=lambda m: m.p)
            found.append(Found(best.point_id, round(mean, 6), best.start, best.end))
        combined.append(Evidence(answer_id, seeds[0].question_id, tuple(found)))
    return combined


def export_int8(model: Any, home: Path, out: Path) -> Path:
    """Save a tuned model as ONNX and quantize it to int8, the way the published file was made."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "model.onnx"
    tokens = torch.ones((1, 8), dtype=torch.long)
    torch.onnx.export(
        model.eval(),
        (tokens, torch.ones_like(tokens)),
        str(onnx_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={name: {0: "batch", 1: "length"} for name in ("input_ids", "attention_mask")},
        opset_version=17,
        dynamo=False,
    )
    int8_path = out / entail.SMALL
    int8_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(onnx_path), str(int8_path), weight_type=QuantType.QInt8)
    for file in ("config.json", "tokenizer.json"):
        (out / file).write_bytes((home / file).read_bytes())
    return int8_path


def dev_schemes() -> dict[str, Scheme]:
    return {name: load_scheme(name) for name in data.question_ids("dev")}


CANDIDATE = "nli-xsmall"
TUNED = "nli-xsmall-tuned"


def _fit_path(fold: int, seed: int) -> Path:
    from saidheard.marks import evidence_path

    return evidence_path(f"{TUNED}-f{fold}-s{seed}")


def fit(fold: int, seed: int) -> Path:  # pragma: no cover - needs the real model and the lock
    """One out-of-fold fit: train nli-xsmall on the other folds, export int8, score this fold.

    Resumable: if this fold and seed are already scored at this commit, it does nothing.
    """
    import tempfile

    from saidheard.marks import origin, read
    from saidheard.score import Evidence, find

    out = _fit_path(fold, seed)
    head = {**origin(TUNED, None), "fold": fold, "seed": seed}
    if out.exists():
        try:
            list(read(out, head))
            return out
        except Exception:
            out.unlink()
    schemes = dev_schemes()
    answers = data.load("dev")
    folds = data.folds()
    held = set(folds[fold])
    train = [a for a in answers if a.question_id not in held]
    mark = [a for a in answers if a.question_id in held]
    untuned = entail.load(CANDIDATE, entail.FULL)
    examples = training_examples(train, schemes, untuned)
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        entail.folder(CANDIDATE),
        use_safetensors=True,
        local_files_only=True,
        trust_remote_code=False,
    ).float()
    tokens = entail.encoder(entail.folder(CANDIDATE))

    def encode(window: str, statement: str) -> tuple[Sequence[int], Sequence[int]]:
        ids = tokens(window, statement)
        return ids, [1] * len(ids)

    tune_fold(model, encode, examples, schemes, seed=seed)
    with tempfile.TemporaryDirectory() as tmp:
        export_int8(model, entail.folder(CANDIDATE), Path(tmp))
        scorer = _load_exported(Path(tmp))
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as file:
            file.write(json.dumps(head) + "\n")
            for answer in mark:
                found = find(schemes[answer.question_id], answer.text, scorer)
                one = Evidence(answer.id, answer.question_id, tuple(found))
                file.write(json.dumps(_as_dict(one)) + "\n")
    return out


def _load_exported(home: Path) -> "entail.Entailment":  # pragma: no cover
    return entail.Entailment(home, entail.onnx_logits(home / entail.SMALL))


def _as_dict(one: Any) -> dict[str, Any]:
    from dataclasses import asdict

    return asdict(one)


def combine_seeds(folds: Sequence[int], seeds: Sequence[int] = SEEDS) -> Path:  # pragma: no cover
    """Average the seeds of every fold into one evidence file for the tuned scorer."""
    from saidheard.marks import evidence_path, origin, read

    out = evidence_path(TUNED)
    per_fold = []
    for fold in folds:
        seed_lists = []
        for seed in seeds:
            path = _fit_path(fold, seed)
            rows = list(read(path))
            seed_lists.append(rows)
        per_fold.append(average_seeds(seed_lists))
    combined = [one for fold in per_fold for one in fold]
    head = origin(TUNED, None)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        file.write(json.dumps(head) + "\n")
        for one in combined:
            file.write(json.dumps(_as_dict(one)) + "\n")
    return out


if __name__ == "__main__":  # pragma: no cover
    import argparse

    parser = argparse.ArgumentParser(prog="python -m saidheard.tune", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("fit", help="one out-of-fold fit")
    one.add_argument("--fold", type=int, required=True)
    one.add_argument("--seed", type=int, required=True)
    combine = commands.add_parser("combine", help="average the seeds into the tuned evidence")
    args = parser.parse_args()
    if args.command == "fit":
        print(fit(args.fold, args.seed))
    else:
        print(combine_seeds(sorted(data.folds())))
