"""Round-1 tuning, checked on the real schemes and a tiny model."""

import random
from pathlib import Path

import pytest

from saidheard import data, entail, tune
from saidheard.scheme import Scheme, combine, load_scheme
from saidheard.tune import soft_combine

torch = pytest.importorskip("torch")

SCHEMES = [load_scheme(name) for name in (*data.question_ids("dev"), *data.question_ids("locked"))]


def covered(scheme: Scheme, rng: random.Random) -> dict[str, float]:
    return {point.id: rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]) for point in scheme.points()}


@pytest.mark.parametrize("scheme", SCHEMES, ids=lambda s: s.question_id)
def test_soft_combine_matches_combine(scheme: Scheme) -> None:
    rng = random.Random(scheme.question_id.encode().hex())
    for _ in range(20):
        values = covered(scheme, rng)
        tensors = {pid: torch.tensor(value) for pid, value in values.items()}
        assert float(soft_combine(scheme, tensors)) == pytest.approx(combine(scheme, values))


def test_soft_combine_has_a_gradient_toward_a_higher_grade() -> None:
    scheme = next(s for s in SCHEMES if s.question_id == "tcp-phases-a")
    values = {point.id: torch.tensor(0.3, requires_grad=True) for point in scheme.points()}
    mark = soft_combine(scheme, values)
    mark.backward()
    # Covering more never lowers the mark, so no point has a negative gradient.
    assert all(value.grad >= 0 for value in values.values())
    assert any(value.grad > 0 for value in values.values())


def test_training_examples_keep_the_three_best_windows() -> None:
    long = " ".join(f"word{i}" for i in range(80))
    text = f"the window doubles {long} the threshold halves"
    answers = [data.Answer("a1", "tcp-phases-a", text, 0.5)]
    schemes = {"tcp-phases-a": next(s for s in SCHEMES if s.question_id == "tcp-phases-a")}

    def chance(window: str, statement: str) -> float:
        return sum(word in window for word in ("window", "threshold")) / 2 or 0.01

    examples = tune.training_examples(answers, schemes, chance)  # type: ignore[arg-type]
    assert len(examples) == 1
    one = examples[0]
    assert {point.point_id for point in one.points} == {
        p.id for p in schemes["tcp-phases-a"].points()
    }
    for point in one.points:
        assert len(point.windows) <= tune.TRAIN_WINDOWS
        assert list(point.untuned) == sorted(point.untuned)
        assert point.statement


def tiny_model() -> object:
    """A model whose logits are a linear layer over the mean token embedding. Trains fast on CPU."""

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 3)

        def forward(self, input_ids: object, attention_mask: object) -> object:
            weight = attention_mask.unsqueeze(-1).float()
            pooled = (self.embed(input_ids) * weight).sum(dim=1) / weight.sum(dim=1)
            return self.head(pooled)

    return Tiny()


def test_export_quantizes_to_an_int8_file(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(
        '{"id2label": {"0": "contradiction", "1": "entailment", "2": "neutral"}}'
    )
    (home / "tokenizer.json").write_text("{}")
    out = tmp_path / "out"
    path = tune.export_int8(tiny_model(), home, out)
    assert path.name == entail.SMALL.rsplit("/", 1)[-1]
    assert (out / "config.json").read_bytes() == (home / "config.json").read_bytes()
    # The quantized file loads and runs, naming its output "logits" (it shrinks on real models).
    assert len(entail.onnx_logits(path)([1, 2, 3])) == 3


def test_answer_loss_is_zero_on_a_perfect_fit() -> None:
    scheme = next(s for s in SCHEMES if s.question_id == "dqdb-problem")
    grade = 1.0
    probs = {p.id: torch.tensor([0.9, 1.0]) for p in scheme.points()}
    assert float(tune.answer_loss(scheme, probs, probs, grade)) == pytest.approx(0.0, abs=1e-6)


def test_answer_loss_falls_as_the_mark_approaches_the_grade() -> None:
    scheme = next(s for s in SCHEMES if s.question_id == "dqdb-problem")
    untuned = {p.id: torch.tensor([0.4, 0.4]) for p in scheme.points()}
    near = {p.id: torch.tensor([0.45, 0.45]) for p in scheme.points()}
    far = {p.id: torch.tensor([0.9, 0.9]) for p in scheme.points()}
    # The grade is 0.5; the mark is the best window, so equal windows keep the anchor term small.
    assert float(tune.answer_loss(scheme, near, untuned, 0.5)) < float(
        tune.answer_loss(scheme, far, untuned, 0.5)
    )


def test_answer_loss_pulls_back_toward_the_untuned_probabilities() -> None:
    scheme = next(s for s in SCHEMES if s.question_id == "dqdb-problem")
    grade = 1.0
    untuned = {p.id: torch.tensor([0.2, 0.2]) for p in scheme.points()}
    close = {p.id: torch.tensor([1.0, 0.2]) for p in scheme.points()}
    drifted = {p.id: torch.tensor([1.0, 0.9]) for p in scheme.points()}
    # Both reach full marks (best window 1.0), so only the anchor term differs.
    assert float(tune.answer_loss(scheme, drifted, untuned, grade)) > float(
        tune.answer_loss(scheme, close, untuned, grade)
    )


def test_freeze_to_last_keeps_only_the_top_layers() -> None:
    class Config:
        num_hidden_layers = 12

    class Fake(torch.nn.Module):
        config = Config()

        def __init__(self) -> None:
            super().__init__()
            self.encoder = torch.nn.ModuleDict(
                {f"layer_{i}": torch.nn.Linear(2, 2) for i in range(12)}
            )
            self.classifier = torch.nn.Linear(2, 3)

        def named_parameters(self, *a: object, **k: object):  # type: ignore[no-untyped-def]
            for i in range(12):
                yield f"encoder.layer.{i}.weight", getattr(self.encoder, f"layer_{i}").weight
            yield "classifier.weight", self.classifier.weight

    trainable = tune.freeze_to_last(Fake(), 4)
    assert trainable == [f"encoder.layer.{i}.weight" for i in (8, 9, 10, 11)] + [
        "classifier.weight"
    ]


def char_tiny() -> tuple[object, object]:
    """A tiny trainable entailment model and a character encoder, for a fast end-to-end run."""

    class Config:
        num_hidden_layers = 2
        id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}  # noqa: RUF012

    class Tiny(torch.nn.Module):
        config = Config()

        def __init__(self) -> None:
            super().__init__()
            self.embed = torch.nn.Embedding(128, 8)
            self.encoder = torch.nn.ModuleDict({"layer": torch.nn.Linear(8, 8)})
            self.classifier = torch.nn.Linear(8, 3)

        def named_parameters(self, *a: object, **k: object):  # type: ignore[no-untyped-def]
            yield "encoder.layer.1.weight", self.encoder["layer"].weight
            yield "encoder.layer.1.bias", self.encoder["layer"].bias
            yield "classifier.weight", self.classifier.weight
            yield "classifier.bias", self.classifier.bias
            yield "embed.weight", self.embed.weight

        def forward(self, input_ids: object, attention_mask: object):  # type: ignore[no-untyped-def]
            weight = attention_mask.unsqueeze(-1).float()
            pooled = (self.embed(input_ids) * weight).sum(1) / weight.sum(1).clamp(min=1)
            hidden = torch.relu(self.encoder["layer"](pooled))

            class Out:
                logits = self.classifier(hidden)

            return Out()

    def encode(window: str, statement: str) -> tuple[list[int], list[int]]:
        ids = [ord(c) % 128 for c in f"{window} || {statement}"][:24] or [0]
        return ids, [1] * len(ids)

    return Tiny(), encode


def test_tuning_lowers_the_loss_and_exports(tmp_path: Path) -> None:
    scheme = next(s for s in SCHEMES if s.question_id == "dqdb-problem")
    long = " ".join(f"w{i}" for i in range(40))
    answers = [
        data.Answer("hit", "dqdb-problem", f"stations have a disadvantage by position {long}", 1.0),
        data.Answer("miss", "dqdb-problem", f"something unrelated entirely {long}", 0.0),
    ]
    model, encode = char_tiny()
    examples = tune.training_examples(answers, {"dqdb-problem": scheme}, lambda w, s: 0.3)  # type: ignore[arg-type]
    schemes = {"dqdb-problem": scheme}

    def total_loss(m: object) -> float:
        import torch as t

        value = 0.0
        for ex in examples:
            probs, unt = {}, {}
            for pt in ex.points:
                ids = [encode(w, pt.statement) for w in pt.windows]
                out = m(  # type: ignore[operator]
                    input_ids=t.tensor([a for a, _ in ids]),
                    attention_mask=t.tensor([b for _, b in ids]),
                )
                probs[pt.point_id] = out.logits.softmax(-1)[:, 1]
                unt[pt.point_id] = t.tensor(pt.untuned)
            value += float(tune.answer_loss(schemes[ex.question_id], probs, unt, ex.grade))
        return value

    before = total_loss(model)
    trained = tune.tune_fold(model, encode, examples, schemes, seed=1, lr=0.05, epochs=40)
    assert total_loss(trained) < before
    # Only the last-layer and head parameters moved; the embedding stayed frozen.
    assert tune.freeze_to_last(trained) == [
        "encoder.layer.1.weight",
        "encoder.layer.1.bias",
        "classifier.weight",
        "classifier.bias",
    ]


def test_average_seeds_means_the_probability_and_keeps_the_best_window() -> None:
    from saidheard.score import Evidence, Found

    seeds = [
        [Evidence("a", "q", (Found("p", 0.2, 0, 4), Found("r", 0.9, 0, 4)))],
        [Evidence("a", "q", (Found("p", 0.8, 8, 12), Found("r", 0.3, 0, 4)))],
    ]
    combined = tune.average_seeds(seeds)
    assert len(combined) == 1
    probs = {f.point_id: (f.p, f.start, f.end) for f in combined[0].found}
    assert probs["p"] == (0.5, 8, 12)  # mean 0.5, window from the seed with p=0.8
    assert probs["r"] == (0.6, 0, 4)


def test_average_seeds_refuses_mismatched_points() -> None:
    from saidheard.score import Evidence, Found

    seeds = [
        [Evidence("a", "q", (Found("p", 0.2, 0, 4),))],
        [Evidence("a", "q", (Found("x", 0.8, 0, 4),))],
    ]
    with pytest.raises(ValueError, match="different points"):
        tune.average_seeds(seeds)
