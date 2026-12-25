"""Tuning, with made-up answers and a very small model of the real kind. Nothing is downloaded."""

import hashlib
import json
import random
import shutil
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from statistics import fmean
from typing import Any

import onnx
import pytest
import torch
from made_up import SCHEMES, answers, commit
from tokenizers import Tokenizer, normalizers
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

from saidheard import data, entail, marks, score, tune
from saidheard.scheme import Group, Item, Point, Scheme, combine, load_scheme
from saidheard.score import Evidence, Found, find, overlap
from saidheard.windows import windows

EVERY_SCHEME = [
    load_scheme(name) for name in (*data.question_ids("dev"), *data.question_ids("locked"))
]
SCHEME = SCHEMES["tcp-phases-a"]
TRICKY = """Slow-Start: the cwnd DOUBLES each RTT (it's exponential!), doesn't it? Until
cwnd >= ssthresh; then Congestion Avoidance adds 1 MSS/RTT - i.e. linear growth. On a time-out,
ssthresh = cwnd/2 & cwnd := 1; that's why the graph looks like a SAW-TOOTH, isn't it?

1. Slow start
2. AIMD"""
"""Capitals, punctuation, contractions, symbols, numbers and list marks, in several windows."""
PADDING_TOLERANCE = 1e-4
"""Fixed before it was measured. It is a hundredth of the step between two cut-offs."""
FRUIT = {1: "apple", 2: "banana", 3: "cherry", 4: "damson", 5: "elderberry", 6: "fig"}
"""A word that every answer in a fold ends with, to follow the fold's answers around."""


def tokenizer() -> Tokenizer:
    text = " ".join(point.statement for scheme in SCHEMES.values() for point in scheme.points())
    text = f"{text} {TRICKY} well let me think {' '.join(FRUIT.values())}"
    words = sorted({word for word, _ in Whitespace().pre_tokenize_str(text.lower())})
    vocabulary = {word: i for i, word in enumerate(["[PAD]", "[CLS]", "[SEP]", "[UNK]", *words])}
    made = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))  # noqa: S106
    made.normalizer = normalizers.Lowercase()
    made.pre_tokenizer = Whitespace()
    made.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    return made


@pytest.fixture(scope="session")
def home(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Like the folder of a downloaded model: the real kind of network, small, random weights."""
    folder = tmp_path_factory.mktemp("small-model")
    words = tokenizer()
    words.save(str(folder / "tokenizer.json"))
    labels = {0: "contradiction", 1: "entailment", 2: "neutral"}
    config = DebertaV2Config(
        vocab_size=words.get_vocab_size(),
        hidden_size=16,
        num_hidden_layers=6,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=512,
        relative_attention=True,
        max_relative_positions=-1,
        position_buckets=32,
        norm_rel_ebd="layer_norm",
        share_att_key=True,
        pos_att_type=["p2c", "c2p"],
        position_biased_input=False,
        type_vocab_size=0,
        pooler_hidden_size=16,
        pooler_dropout=0,
        pad_token_id=0,
        # Large enough that the results differ clearly from one text to the next.
        initializer_range=0.5,
        id2label=labels,
        label2id={label: i for i, label in labels.items()},
    )
    torch.manual_seed(0)
    DebertaV2ForSequenceClassification(config).save_pretrained(folder)
    assert (folder / entail.FULL).is_file()
    return folder


@pytest.fixture
def pinned(root: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The small model stands in for the pinned one, in a repository of its own."""
    files = {
        name: {"sha256": hashlib.sha256((home / name).read_bytes()).hexdigest()}
        for name in ("config.json", "tokenizer.json", entail.FULL)
    }
    files[entail.SMALL] = {"sha256": "0" * 64}
    model = {"repo": "made/up", "revision": "abc", "files": files}
    monkeypatch.setattr(entail, "models", lambda: dict.fromkeys(("nli-xsmall", "nli-small"), model))
    monkeypatch.setattr(entail, "folder", lambda name: home)
    return root


def weights(model: Any) -> dict[str, Any]:
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters()}


def look_up(pairs: Sequence[tuple[str, str]]) -> list[float]:
    return [overlap(window, statement) for window, statement in pairs]


def examples(some: Sequence[data.Answer], chances: tune.Chances = look_up) -> list[Any]:
    prepared = {}
    for one in some:
        found = tune.likeliest(SCHEMES[one.question_id], one.text, chances, tune.TRAIN_WINDOWS)
        prepared[one.id] = Evidence(one.id, one.question_id, tuple(found))
    return tune.training_examples(some, SCHEMES, prepared)


def test_nli_small_is_tuned_and_every_name_follows_from_it() -> None:
    assert tune.START == "nli-small"
    assert f"{tune.START}-tuned" == tune.TUNED
    assert f"{tune.START}-likeliest" == tune.LIKELIEST
    assert f"{tune.START}-exported" == tune.EXPORTED


# The loss


def covered(scheme: Scheme, rng: random.Random) -> dict[str, float]:
    return {point.id: rng.choice([0.0, 0.25, 0.5, 0.75, 1.0]) for point in scheme.points()}


@pytest.mark.parametrize("scheme", EVERY_SCHEME, ids=lambda s: s.question_id)
def test_the_sum_in_training_is_the_sum_in_marking(scheme: Scheme) -> None:
    rng = random.Random(scheme.question_id)
    for _ in range(20):
        values = covered(scheme, rng)
        tensors = {point: torch.tensor(value) for point, value in values.items()}
        assert float(tune.soft_combine(scheme, tensors)) == pytest.approx(combine(scheme, values))


@pytest.mark.parametrize("scheme", EVERY_SCHEME, ids=lambda s: s.question_id)
def test_the_slopes_in_training_are_those_of_the_mark(scheme: Scheme) -> None:
    """Moving a chance a little shows its slope. A lead point's covers all that counts with it."""
    rng = random.Random(scheme.question_id)
    step = 1e-6
    for _ in range(20):
        values = {point.id: rng.uniform(0.05, 0.95) for point in scheme.points()}
        tensors = {
            point: torch.tensor(value, dtype=torch.float64, requires_grad=True)
            for point, value in values.items()
        }
        tune.soft_combine(scheme, tensors).backward()
        for point, value in values.items():
            above, below = (
                combine(scheme, {**values, point: moved}) for moved in (value + step, value - step)
            )
            assert float(tensors[point].grad) == pytest.approx(
                (above - below) / (2 * step), abs=1e-6
            )


def test_some_schemes_have_a_lead_point() -> None:
    """The two tests above would say nothing about leads otherwise."""
    leads = [item for one in EVERY_SCHEME for group in one.groups for item in group.items]
    assert sum(item.lead for item in leads) >= 5


def test_covering_more_never_lowers_the_mark() -> None:
    values = {point.id: torch.tensor(0.3, requires_grad=True) for point in SCHEME.points()}
    tune.soft_combine(SCHEME, values).backward()
    slopes = [float(value.grad) for value in values.values()]
    assert min(slopes) >= 0
    assert max(slopes) > 0


def test_the_loss_by_hand() -> None:
    points = tuple(Point(name, f"{name}.", 1, name) for name in ("one", "two"))
    items = tuple(Item((point,), lead=False) for point in points)
    scheme = Scheme("made-up", "Made up?", 2, (Group("all", 2, items),))

    def loss(grade: float, now: list[list[float]], untuned: list[list[float]]) -> float:
        one, two = (
            {name: torch.tensor(each) for name, each in zip(("one", "two"), values, strict=True)}
            for values in (now, untuned)
        )
        return float(tune.answer_loss(scheme, one, two, grade))

    # The mark is the mean of the two points, each with its likeliest window: (0.6 + 0.2) / 2.
    same = [[0.6, 0.6], [0.6]]
    assert loss(0.4, [[0.6, 0.6], [0.2]], same) == pytest.approx(0.1 * (0 + 0.4**2) / 2)
    assert loss(1.0, [[0.6, 0.6], [0.6]], same) == pytest.approx(0.4**2)
    # Every window counts for the distance, but only the likeliest one for the mark.
    assert loss(0.6, [[0.6, 0.2], [0.6]], same) == pytest.approx(0.1 * (0.4**2 / 2 + 0) / 2)
    # Each window is compared with its own untuned value: 0.6 with 0.5, and 0.2 with 0.4.
    assert loss(0.6, [[0.6, 0.2], [0.6]], [[0.5, 0.4], [0.6]]) == pytest.approx(
        0.1 * ((0.1**2 + 0.2**2) / 2 + 0) / 2
    )


# What the model reads


def test_training_and_marking_get_their_words_from_one_function(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The one function is changed here. Words that come from anywhere else lack the change."""
    real = score.window_texts
    monkeypatch.setattr(
        score, "window_texts", lambda *args, **more: [f"<{text}>" for text in real(*args, **more)]
    )
    marked: set[str] = set()
    prepared: set[str] = set()

    def chance(window: str, statement: str) -> float:
        marked.add(window)
        return 0.5

    def chances(pairs: Sequence[tuple[str, str]]) -> list[float]:
        prepared.update(window for window, _ in pairs)
        return look_up(pairs)

    find(SCHEME, TRICKY, chance)
    made = examples([data.Answer("a", SCHEME.question_id, TRICKY, 0.5)], chances)
    learnt = {window for point in made[0].points for window in point.windows}
    for words in (marked, prepared, learnt):
        assert words
        assert all(window.startswith("<") and window.endswith(">") for window in words)


def test_training_reads_the_words_that_marking_reads() -> None:
    read: dict[str, list[str]] = {}

    def chance(window: str, statement: str) -> float:
        read.setdefault(statement, []).append(window)
        return overlap(window, statement)

    find(SCHEME, TRICKY, chance)
    asked: list[tuple[str, str]] = []

    def chances(pairs: Sequence[tuple[str, str]]) -> list[float]:
        asked.extend(pairs)
        return look_up(pairs)

    made = examples([data.Answer("a", SCHEME.question_id, TRICKY, 0.5)], chances)
    assert asked == [(window, statement) for statement, some in read.items() for window in some]
    for point in made[0].points:
        assert len(point.windows) == tune.TRAIN_WINDOWS
        assert set(point.windows) <= set(read[point.statement])
        assert list(point.untuned) == [
            pytest.approx(overlap(window, point.statement), abs=1e-6) for window in point.windows
        ]
        assert list(point.untuned) == sorted(point.untuned, reverse=True)
    assert "doubles" in read[SCHEME.points()[0].statement][0]
    assert not any(mark in window for some in read.values() for window in some for mark in "(;!=")


@pytest.mark.parametrize("chance", [overlap, lambda window, statement: 0.4], ids=["mixed", "ties"])
def test_the_likeliest_window_is_the_one_that_marking_finds(chance: score.Chance) -> None:
    def chances(pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [chance(*pair) for pair in pairs]

    for text in (TRICKY, "short", ""):
        best = tune.likeliest(SCHEME, text, chances, 1)
        assert best == find(SCHEME, text, chance)
        three = tune.likeliest(SCHEME, text, chances, 3)
        count = min(3, max(1, len(windows(text))))
        assert Counter(one.point_id for one in three) == {p.id: count for p in SCHEME.points()}
        assert three[::count] == best


def test_a_model_that_has_not_learned_yet_has_not_moved(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It says of every window what it said before. So nothing is left but the mark's own part."""
    monkeypatch.setattr(tune, "ANCHOR", 1e4)
    model, encode = entail.torch_model(home), entail.encoder(home)
    answer = data.Answer("a", SCHEME.question_id, TRICKY, 0.5)
    (made,) = examples([answer], tune.in_batches(model, encode))
    for point in made.points:
        assert len(point.untuned) == tune.TRAIN_WINDOWS
        # With so much weight on the distance, another window's value would change the loss by more
        # than 0.001.
        assert point.untuned[0] - point.untuned[-1] > 1e-3
    with torch.inference_mode():
        loss = float(tune.example_loss(model, encode, made, SCHEME))
    mark = combine(SCHEME, {point.point_id: point.untuned[0] for point in made.points})
    assert loss == pytest.approx((mark - 0.5) ** 2, abs=1e-5)


def test_an_answer_without_words_teaches_nothing() -> None:
    assert examples([data.Answer("a", SCHEME.question_id, "...", 0.0)]) == []


# The model


def test_a_short_window_scores_the_same_alone_and_in_a_mixed_batch(home: Path) -> None:
    model, encode = entail.torch_model(home).eval(), entail.encoder(home)
    statements = [point.statement for point in SCHEME.points()]
    places = windows(TRICKY)
    texts = ["cwnd", "slow start", *score.window_texts(TRICKY, places)]
    pairs = [(text, statement) for statement in statements for text in texts]
    lengths = [len(encode(*pair)) for pair in pairs]
    assert max(lengths) > 2 * min(lengths)
    with torch.inference_mode():
        together = tune.probabilities(model, encode, pairs)
        alone = torch.cat([tune.probabilities(model, encode, [pair]) for pair in pairs])
        rows = [encode(*pair) for pair in pairs]
        tokens = torch.tensor([row + [0] * (max(lengths) - len(row)) for row in rows])
        unmasked = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits
    assert (together - alone).abs().max() <= PADDING_TOLERANCE
    # Without the mask the same check fails by far, so it can tell.
    assert (unmasked.softmax(-1)[:, 1] - alone).abs().max() > 100 * PADDING_TOLERANCE
    assert tune.in_batches(model, encode)(pairs) == pytest.approx(
        alone.tolist(), abs=PADDING_TOLERANCE
    )


def test_only_the_last_layers_learn(home: Path) -> None:
    model, encode = entail.torch_model(home), entail.encoder(home)
    before = weights(model)
    tune.tune_fold(model, encode, examples(answers()[:4]), SCHEMES, seed=1, epochs=1)
    changed = {name for name, now in weights(model).items() if not torch.equal(now, before[name])}
    learning = {name for name, one in model.named_parameters() if one.requires_grad}
    assert changed == learning
    layers = {name.split(".layer.")[1].split(".")[0] for name in learning if ".layer." in name}
    assert layers == {"2", "3", "4", "5"}
    others = {name.split(".")[0] for name in learning if ".layer." not in name}
    assert others == {"pooler", "classifier"}


def test_a_fit_can_be_repeated(home: Path) -> None:
    def run(seed: int) -> dict[str, Any]:
        model = entail.torch_model(home)
        made = examples(answers()[:6])
        return weights(tune.tune_fold(model, entail.encoder(home), made, SCHEMES, seed=seed))

    first, again, other = run(1), run(1), run(2)
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert not all(torch.equal(first[name], other[name]) for name in first)


def test_learning_takes_the_steps_that_the_document_names(home: Path) -> None:
    """The same steps written out: Adam, one answer at a time, each with its own gradient."""
    seed, rate, epochs = 7, 1e-3, 2
    made, encode = examples(answers()[1:4]), entail.encoder(home)
    learnt = tune.tune_fold(
        entail.torch_model(home), encode, made, SCHEMES, seed=seed, lr=rate, epochs=epochs
    )

    model = entail.torch_model(home)
    names = tune.freeze_to_last(model)
    own = {name: one for name, one in model.named_parameters() if name in names}
    first = {name: torch.zeros_like(one) for name, one in own.items()}
    second = {name: torch.zeros_like(one) for name, one in own.items()}
    model.train()
    torch.manual_seed(seed)
    mixer, order, step = random.Random(seed), [0, 1, 2], 0
    orders = [(0, 1, 2)]
    for _ in range(epochs):
        mixer.shuffle(order)
        orders.append(tuple(order))
        for i in order:
            step += 1
            loss = tune.example_loss(model, encode, made[i], SCHEMES[made[i].question_id])
            slopes = torch.autograd.grad(loss, list(own.values()))
            with torch.no_grad():
                for (name, one), slope in zip(own.items(), slopes, strict=True):
                    first[name] = 0.9 * first[name] + 0.1 * slope
                    second[name] = 0.999 * second[name] + 0.001 * slope**2
                    mean = first[name] / (1 - 0.9**step)
                    size = (second[name] / (1 - 0.999**step)).sqrt()
                    one -= rate * mean / (size + 1e-8)
    assert step == len(made) * epochs == 6
    assert len(set(orders)) == 3, "with this seed, every epoch has an order of its own"
    by_hand, untuned = weights(model), weights(entail.torch_model(home))
    apart = {name: (one - by_hand[name]).abs().max() for name, one in weights(learnt).items()}
    assert max(apart.values()) < rate / 20
    assert min((by_hand[name] - untuned[name]).abs().max() for name in names) > rate


def test_dropout_is_on_while_a_model_learns(home: Path) -> None:
    """One answer has only one order. So another seed can change nothing but the dropout."""

    def run(seed: int) -> dict[str, Any]:
        model, made = entail.torch_model(home), examples(answers()[3:4])
        assert model.config.hidden_dropout_prob == model.config.attention_probs_dropout_prob == 0.1
        assert len(made) == 1
        return weights(tune.tune_fold(model, entail.encoder(home), made, SCHEMES, seed=seed))

    first, again, other = run(1), run(1), run(2)
    assert all(torch.equal(first[name], again[name]) for name in first)
    assert not all(torch.equal(first[name], other[name]) for name in first)


def test_tuning_lowers_the_loss(home: Path) -> None:
    model, encode = entail.torch_model(home), entail.encoder(home)
    made = examples(answers()[:4])

    def loss() -> float:
        with torch.inference_mode():
            return sum(
                float(tune.example_loss(model, encode, one, SCHEMES[one.question_id]))
                for one in made
            )

    model.eval()
    before = loss()
    tune.tune_fold(model, encode, made, SCHEMES, seed=1, lr=0.003, epochs=20)
    assert loss() < before


# The 8-bit file


def test_the_export_has_the_form_of_the_published_file(home: Path, tmp_path: Path) -> None:
    """The published one has a scale for every channel and no matrix product left in 32 bits."""
    model = entail.torch_model(home).eval()
    file = tune.export_int8(model, home, tmp_path)
    assert file == tmp_path / entail.SMALL
    assert {path.name for path in tmp_path.iterdir()} == {"config.json", "tokenizer.json", "onnx"}
    graph = onnx.load(str(file))
    assert [one.version for one in graph.opset_import if not one.domain] == [12]
    kinds = Counter(node.op_type for node in graph.graph.node)
    made = {one.name: one for one in graph.graph.initializer}
    small = [one for one in made.values() if one.data_type == onnx.TensorProto.INT8]
    learnt = [one.name.removesuffix("_quantized") for one in small if "_quantized" in one.name]
    # Each of the 6 layers multiplies 6 pairs of results, besides the products with weights.
    assert kinds["MatMul"] == 0
    assert kinds["MatMulInteger"] == len(learnt) + 6 * 6
    assert learnt
    assert all(list(made[f"{name}_scale"].dims) != [] for name in learnt)
    run = entail.open_model(tmp_path)
    for text in ("cwnd", " ".join(["slow start"] * 40)):
        assert 0 < run(text, SCHEME.points()[0].statement) < 1


def test_an_export_that_fits_one_length_only_is_refused(home: Path, tmp_path: Path) -> None:
    class OneLength(torch.nn.Module):
        """Uses the length of the text as a number, which an export turns into a constant."""

        def __init__(self) -> None:
            super().__init__()
            self.config = DebertaV2Config(vocab_size=50)
            self.words = torch.nn.Embedding(50, 3)

        def forward(self, input_ids: Any, attention_mask: Any) -> Any:
            total = (self.words(input_ids) * attention_mask.unsqueeze(-1)).sum(1)

            class Result:
                logits = total / int(input_ids.shape[1])

            return Result

    with pytest.raises(entail.ModelError, match="differs from the model at"):
        tune.export_int8(OneLength().eval(), home, tmp_path)
    assert not (tmp_path / entail.SMALL).exists()


# The steps, with stand-ins for the slow parts


class Parts:
    """Stand-ins that note what they were given."""

    def __init__(self) -> None:
        self.learnt: list[tuple[int, list[Any]]] = []
        self.loaded = 0


def planted() -> list[data.Answer]:
    fold_of = {name: fold for fold, names in data.folds().items() for name in names}
    return answers(also={name: FRUIT[fold] for name, fold in fold_of.items()})


@pytest.fixture
def quick(pinned: Path, monkeypatch: pytest.MonkeyPatch) -> Parts:
    """All 18 fits in seconds: nothing learns, and word overlap stands in for the model."""
    parts = Parts()

    def load(home: Path) -> str:
        parts.loaded += 1
        return "a model"

    def learn(model: Any, encode: Any, made: Any, schemes: Any, *, seed: int) -> str:
        parts.learnt.append((seed, made))
        return f"tuned with seed {seed}, attempt {len(parts.learnt)}"

    def export(model: str, home: Path, out: Path) -> Path:
        small = out / entail.SMALL
        small.parent.mkdir(parents=True, exist_ok=True)
        small.write_text(model)
        return small

    def opened(home: Path) -> Callable[[str, str], float]:
        """The file of every seed gives another share of the overlap."""
        words = (home / entail.SMALL).read_text().replace(",", "").split()
        share = 1 / int(words[words.index("seed") + 1]) if "seed" in words else 1
        return lambda window, statement: share * overlap(window, statement)

    monkeypatch.setattr(data, "load", lambda side: planted())
    monkeypatch.setattr(entail, "load", lambda name, weights: overlap)
    monkeypatch.setattr(entail, "torch_model", load)
    monkeypatch.setattr(entail, "open_model", opened)
    monkeypatch.setattr(tune, "in_batches", lambda model, encode: look_up)
    monkeypatch.setattr(tune, "tune_fold", learn)
    monkeypatch.setattr(tune, "export_int8", export)
    return parts


def run(*args: object) -> int:
    return tune.main([str(arg) for arg in args])


def fit(fold: int, seed: int) -> int:
    return run("fit", "--fold", fold, "--seed", seed)


def everything() -> None:
    """All steps before the marks are saved."""
    assert run("prepare") == run("export") == 0
    for seed in tune.SEEDS:
        for fold in data.folds():
            assert fit(fold, seed) == 0
    for name in (*marks.SCORERS[1:], *marks.COMPARISONS):
        assert marks.main(["evidence", name]) == 0


def edit(path: Path, **new: object) -> None:
    head, rows = path.read_text().split("\n", 1)
    path.write_text(json.dumps({**json.loads(head), **new}) + "\n" + rows)


def edit_fit(name: str, **new: object) -> None:
    for file in (tune.FOUND, tune.FOUND_FULL):
        edit(tune.folder(name) / file, **new)


def test_the_answers_of_a_fold_never_reach_its_training(quick: Parts) -> None:
    run("prepare")
    for fold in data.folds():
        assert fit(fold, 1) == 0
    assert len(quick.learnt) == len(data.folds())
    for fold, (_, made) in zip(data.folds(), quick.learnt, strict=True):
        text = " ".join(window for one in made for point in one.points for window in point.windows)
        seen = {number for number, fruit in FRUIT.items() if fruit in text.split()}
        assert seen == set(data.folds()) - {fold}
        assert not {one.question_id for one in made} & set(data.folds()[fold])
        assert len(made) == len(planted()) - 4 * len(data.folds()[fold])


def test_all_steps(quick: Parts, pinned: Path, capsys: pytest.CaptureFixture[str]) -> None:
    everything()
    assert [seed for seed, _ in quick.learnt] == [s for s in tune.SEEDS for _ in data.folds()]
    capsys.readouterr()
    assert run("compare") == 0
    shown = capsys.readouterr().out.splitlines()
    points = sum(len(scheme.points()) for scheme in SCHEMES.values())
    assert [line.split(": ")[0] for line in shown[:3]] == [
        "untuned, published file and own export, 40 answers",
        "untuned, published file and own export, all answers",
        "tuned, 8 bits and 32 bits, the sample",
    ]
    assert shown[1].endswith(
        f" {4 * points} points, median difference 0.0000, 100.0% at most 0.05 apart, "
        "100.0% with the same decision"
    )
    private = pinned / ".cache/marks"
    assert run("save", private) == 0
    printed = capsys.readouterr().out
    seal = json.loads((pinned / marks.SEAL).read_text())
    alone = [f"{tune.TUNED}-s{seed}" for seed in tune.SEEDS]
    models = [*marks.SCORERS, *marks.COMPARISONS, tune.EXPORTED, *alone, tune.TUNED]
    assert list(seal) == models
    assert printed.splitlines()[:-1] == [f"{name}  {seal[name]['sha256']}" for name in models]
    assert {name for name in seal if not seal[name]["comparison_only"]} == {
        *marks.SCORERS,
        tune.TUNED,
    }
    for name, entry in seal.items():
        body = (private / f"{name}.json").read_bytes()
        assert hashlib.sha256(body).hexdigest() == entry["sha256"]
        assert len(json.loads(body)["answers"]) == len(planted())
        assert not {"answers", "cutoffs"} & set(entry)
    for seeds, name in ((tune.SEEDS, tune.TUNED), *(((s,), n) for s, n in enumerate(alone, 1))):
        fits = seal[name]["fits"]
        assert set(fits) == {f"f{fold}-s{seed}" for fold in data.folds() for seed in seeds}
        for each, entry in fits.items():
            folder = tune.folder(each)
            assert entry["evidence"] == entail.digest(folder / tune.FOUND)
            assert entry["file"] == entail.digest(folder / entail.SMALL)
            assert entry["machine"] == marks.machine()
        assert seal[name]["model"] == marks.model_hash(tune.START, entail.FULL)
        assert not {"fold", "seed", "file", "evidence"} & set(seal[name])
    assert not {"kappa", "spearman", "agreement", "cut-off"} & set(printed.lower().split())


def test_the_method_document_gives_the_settings_that_are_used() -> None:
    method = Path(__file__).resolve().parents[2] / "docs/method.md"
    text = " ".join(method.read_text(encoding="utf-8").split())
    words = {3: "three"}
    fits = len(tune.SEEDS) * len(data.folds())
    for said in (
        f"plus {tune.ANCHOR} times the mean squared distance from the untuned model's values",
        f"training sees the {words[tune.TRAIN_WINDOWS]} windows",
        f"The last {tune.LAST_LAYERS} of the model's 12 layers",
        f"In `{tune.START}`, these are {tune.LAST_LAYERS} of 6 layers",
        f"The learning rate is {tune.LR:g}, and".replace("e-0", "e-"),
        f"each answer is seen {tune.EPOCHS} times",
        f"{words[len(tune.SEEDS)]} models that differ only in the random seed, so there are {fits}",
        f"published one on {tune.EXPORT_SAMPLE} answers",
    ):
        assert said in text


def test_the_tuned_marks_come_from_the_average_of_the_seeds(quick: Parts, pinned: Path) -> None:
    everything()
    assert run("save", pinned / ".cache/marks") == 0
    values = []
    for name in (*(f"{tune.TUNED}-s{seed}" for seed in tune.SEEDS), tune.TUNED):
        saved = json.loads((pinned / f".cache/marks/{name}.json").read_text())
        values.append([point["p"] for one in saved["answers"] for point in one["points"]])
    *seeds, tuned = values
    assert len({tuple(some) for some in values}) == len(seeds) + 1
    assert tuned == pytest.approx([fmean(some) for some in zip(*seeds, strict=True)], abs=1e-5)


def test_the_untuned_model_runs_once(quick: Parts) -> None:
    assert run("prepare") == 0
    assert run("prepare") == 0
    assert quick.loaded == 1
    head = json.loads(marks.evidence_path(tune.LIKELIEST).read_text().split("\n", 1)[0])
    assert head["model"] == marks.model_hash(tune.START, entail.FULL)
    assert head["input"] == tune.input_hash(planted(), SCHEMES)


def test_work_from_other_answers_or_another_model_is_refused(
    quick: Parts, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run("prepare")
    changed = [data.Answer(one.id, one.question_id, one.text + " more", 1.0) for one in planted()]
    with monkeypatch.context() as other:
        other.setattr(data, "load", lambda side: changed)
        assert run("prepare") == 1
        assert fit(1, 1) == 1
    with monkeypatch.context() as other:
        other.setattr(marks, "model_hash", lambda name, weights=None: "another")
        assert fit(1, 1) == 1
    assert capsys.readouterr().err.count("other code, data or files") == 3
    assert quick.learnt == []
    assert fit(1, 1) == 0


def test_a_finished_fit_is_not_made_again(quick: Parts, capsys: pytest.CaptureFixture[str]) -> None:
    run("prepare")
    assert fit(1, 1) == 0
    saved = {path: path.read_bytes() for path in tune.folder("f1-s1").rglob("*") if path.is_file()}
    assert fit(1, 1) == 1
    assert "f1-s1 is finished" in capsys.readouterr().err
    assert len(quick.learnt) == 1
    assert {path: path.read_bytes() for path in saved} == saved


@pytest.mark.parametrize("stage", ["tune_fold", "export_int8", "in_batches", "open_model"])
def test_a_fit_that_was_cut_off_starts_again(
    quick: Parts, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Wherever it stops, it leaves nothing that counts, and the next one uses nothing of it."""
    run("prepare")
    likeliest, _ = tune.prepared()
    part = tune.folder("f1-s1.part")

    def fail(*args: Any, **more: Any) -> Any:
        part.mkdir(parents=True, exist_ok=True)
        (part / "half").write_text("half a file")
        raise KeyboardInterrupt

    with monkeypatch.context() as stopped:
        stopped.setattr(entail if stage == "open_model" else tune, stage, fail)
        with pytest.raises(KeyboardInterrupt):
            fit(1, 1)
    with pytest.raises(marks.MarksError, match="tuned/f1-s1/evidence: no evidence yet"):
        tune.finished(1, 1, likeliest)
    before = len(quick.learnt)
    assert fit(1, 1) == 0
    assert len(quick.learnt) == before + 1
    assert not part.exists()
    assert {path.name for path in tune.folder("f1-s1").iterdir()} == {
        tune.FOUND,
        tune.FOUND_FULL,
        "onnx",
    }
    file = (tune.folder("f1-s1") / entail.SMALL).read_text()
    assert file == f"tuned with seed 1, attempt {before + 1}"
    assert tune.finished(1, 1, likeliest).head["file"] == hashlib.sha256(file.encode()).hexdigest()


def rewrite(path: Path, change: Callable[[list[str]], list[str]]) -> None:
    path.write_text("".join(f"{line}\n" for line in change(path.read_text().splitlines())))


def edit_row(path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    def changed(lines: list[str]) -> list[str]:
        row = json.loads(lines[-1])
        change(row)
        return [*lines[:-1], json.dumps(row)]

    rewrite(path, changed)


NONE, OTHER, ROW = "no evidence yet", "made from other code", "doesn't fit its answer or scheme"
DAMAGE: dict[str, tuple[Callable[[Path], object], str]] = {
    "nothing found": (lambda out: (out / tune.FOUND).unlink(), NONE),
    "no 32-bit sample": (lambda out: (out / tune.FOUND_FULL).unlink(), NONE),
    "an empty file": (lambda out: (out / tune.FOUND).write_text(""), NONE),
    "half a header": (
        lambda out: rewrite(out / tune.FOUND, lambda lines: [lines[0][:200]]),
        "is damaged",
    ),
    "another fold": (lambda out: edit_fit(out.name, fold=2), OTHER),
    "another seed": (lambda out: edit_fit(out.name, seed=2), OTHER),
    "a branch as commit": (lambda out: edit_fit(out.name, commit="HEAD"), "commit in full"),
    "an unknown commit": (lambda out: edit_fit(out.name, commit="0" * 40), "that is not here"),
    "other settings": (lambda out: edit_fit(out.name, settings={"epochs": 1}), OTHER),
    "another choice of windows": (lambda out: edit_fit(out.name, likeliest="0" * 64), OTHER),
    "no 8-bit file": (lambda out: edit_fit(out.name, file=None), "doesn't name its 8-bit file"),
    "one answer missing": (
        lambda out: rewrite(out / tune.FOUND, lambda lines: lines[:-1]),
        "1 answers are missing",
    ),
    "one answer missing in the sample": (
        lambda out: rewrite(out / tune.FOUND_FULL, lambda lines: lines[:-1]),
        "1 answers are missing",
    ),
    "one answer twice": (
        lambda out: rewrite(out / tune.FOUND, lambda lines: [*lines, lines[-1]]),
        "has an answer twice",
    ),
    "a point missing": (
        lambda out: edit_row(out / tune.FOUND, lambda row: row["found"].pop()),
        ROW,
    ),
    "a point twice": (
        lambda out: edit_row(out / tune.FOUND, lambda row: row["found"].append(row["found"][0])),
        ROW,
    ),
    "the work of another fit": (
        lambda out: shutil.copyfile(out.parent / "f1-s2" / tune.FOUND, out / tune.FOUND),
        OTHER,
    ),
    "the two files swapped": (
        lambda out: shutil.copyfile(out / tune.FOUND_FULL, out / tune.FOUND),
        OTHER,
    ),
    "files from two attempts": (
        lambda out: edit(out / tune.FOUND, run="1/2"),
        "come from different attempts",
    ),
    "files from two trainings": (
        lambda out: edit(out / tune.FOUND, file="0" * 64),
        "come from different attempts",
    ),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_only_the_fit_that_was_asked_for_counts(quick: Parts, damage: str) -> None:
    run("prepare")
    assert fit(1, 1) == fit(1, 2) == 0
    likeliest, _ = tune.prepared()
    assert tune.finished(1, 1, likeliest).head["seed"] == 1
    change, message = DAMAGE[damage]
    change(tune.folder("f1-s1"))
    with pytest.raises(marks.MarksError, match=message):
        tune.finished(1, 1, likeliest)
    assert tune.finished(1, 2, likeliest).head["seed"] == 2


def test_a_fit_counts_only_with_the_windows_that_it_learned_from(quick: Parts) -> None:
    run("prepare")
    assert fit(1, 1) == 0
    likeliest, _ = tune.prepared()
    assert tune.finished(1, 1, likeliest).head["likeliest"] == likeliest
    with pytest.raises(marks.MarksError, match=OTHER):
        tune.finished(1, 1, "0" * 64)


def test_learning_needs_the_likeliest_windows_of_every_answer(
    quick: Parts, capsys: pytest.CaptureFixture[str]
) -> None:
    assert fit(1, 1) == 1
    assert f"{tune.LIKELIEST}: no evidence yet" in capsys.readouterr().err
    run("prepare")
    path = marks.evidence_path(tune.LIKELIEST)
    whole = path.read_text()
    for change, message in (
        (lambda lines: lines[:-2], "2 answers are missing"),
        (lambda lines: [lines[0], *(add(line) for line in lines[1:])], ROW),
    ):
        path.write_text(whole)
        rewrite(path, change)
        assert fit(1, 1) == 1
        assert message in capsys.readouterr().err
    assert quick.learnt == []


def add(line: str) -> str:
    """A row with one more window for every point than learning looks at."""
    row = json.loads(line)
    found = row["found"]
    points = dict.fromkeys(place["point_id"] for place in found)
    times = tune.TRAIN_WINDOWS + 1
    row["found"] = [{**found[0], "point_id": point} for point in points for _ in range(times)]
    return json.dumps(row)


def test_fits_do_not_count_once_the_code_behind_them_has_changed(
    quick: Parts, pinned: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run("prepare")
    assert fit(1, 1) == 0
    likeliest, _ = tune.prepared()
    (pinned / "README.md").write_text("More text.")
    commit(pinned)
    assert tune.finished(1, 1, likeliest)
    (pinned / "src/saidheard").mkdir(parents=True)
    (pinned / "src/saidheard/tune.py").write_text("changed")
    commit(pinned)
    with pytest.raises(marks.MarksError, match=r"tune\.py has changed since"):
        tune.finished(1, 1, likeliest)
    assert fit(1, 2) == 1
    assert "tune.py has changed since" in capsys.readouterr().err


def test_saving_needs_all_18_fits_from_one_run(
    quick: Parts, pinned: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    everything()
    private = pinned / ".cache/marks"

    def refused(message: str) -> bool:
        capsys.readouterr()
        done = run("save", private), run("compare")
        return done == (1, 1) and capsys.readouterr().err.count(message) == 2

    out, away = tune.folder("f4-s3"), pinned / ".cache/away"
    out.rename(away)
    assert refused("tuned/f4-s3/evidence: no evidence yet")
    away.rename(out)
    for name in (tune.fit_name(fold, seed) for fold in data.folds() for seed in tune.SEEDS):
        edit_fit(name, run="7/1")
    edit_fit("f4-s3", run="8/1")
    assert refused("not all from one commit and one run")
    edit_fit("f4-s3", run="7/2")
    kind = marks.machine().split(",")[0]
    edit_fit("f4-s3", machine="Another system, Another processor")
    assert refused("different types of machine")
    edit_fit("f4-s3", machine=f"{kind}, Another processor")
    first = marks.commit()
    (pinned / "README.md").write_text("More text.")
    second = commit(pinned)
    edit_fit("f4-s3", commit=second)
    assert refused("not all from one commit and one run")
    edit_fit("f4-s3", commit=first)
    assert not private.exists()
    assert not (pinned / marks.SEAL).exists()

    assert run("save", private) == 0
    entry = json.loads((pinned / marks.SEAL).read_text())[tune.TUNED]
    processors = {"Another processor", marks.machine().split(", ", 1)[1]}
    assert entry["machine"].startswith(f"{kind}, ")
    assert set(entry["machine"].removeprefix(f"{kind}, ").split("; ")) == processors
    assert entry["fits"]["f4-s3"]["machine"] == f"{kind}, Another processor"
    assert entry["fits"]["f4-s3"]["run"] == "7/2"


def test_seeds_are_averaged_and_the_surest_window_is_kept() -> None:
    seeds = [
        [Evidence("a", "q", (Found("p", 0.2, 0, 4), Found("r", 0.9, 0, 4)))],
        [Evidence("a", "q", (Found("p", 0.8, 8, 12), Found("r", 0.3, 5, 9)))],
    ]
    found = (Found("p", 0.5, 8, 12), Found("r", 0.6, 0, 4))
    assert tune.average_seeds(seeds) == [Evidence("a", "q", found)]


@pytest.mark.parametrize(
    "other",
    [
        [Evidence("a", "q", (Found("x", 0.8, 0, 4),))],
        [Evidence("b", "q", (Found("p", 0.8, 0, 4),))],
        [],
    ],
    ids=["other points", "another answer", "nothing"],
)
def test_seeds_that_do_not_match_are_refused(other: list[Evidence]) -> None:
    one = [Evidence("a", "q", (Found("p", 0.2, 0, 4),))]
    with pytest.raises(marks.MarksError, match="different answers or points"):
        tune.average_seeds([one, other])


# What the export changes, and one real fit


def test_answers_are_taken_from_each_question_in_turn() -> None:
    some = tune.spread(answers(), 14)
    count = Counter(one.question_id for one in some)
    assert sorted(count.values()) == [1] * 10 + [2] * 2
    assert some == tune.spread(reversed(answers()), 14)
    ids = [one.id for one in answers() if one.question_id == some[0].question_id]
    assert some[0].id == min(ids)


def test_the_untuned_model_goes_through_the_same_export(pinned: Path, home: Path) -> None:
    assert run("export") == 0
    head, found = tune.exported()
    file = tune.folder("untuned") / entail.SMALL
    assert head["file"] == entail.digest(file)
    assert head["comparison_only"] is True
    look = partial(find, chance=entail.open_model(tune.folder("untuned")))
    again = {one.id: look(SCHEMES[one.question_id], one.text) for one in answers()}
    assert {one.answer_id: list(one.found) for one in found} == again


def test_one_real_fit(pinned: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every real part together: learn, export, look with the 8-bit file, and check the result.

    It also follows each word that the model is given while it learns.
    """
    monkeypatch.setattr(data, "load", lambda side: planted())
    read: list[str] = []
    tuned: list[Any] = []
    real_encoder, real_tuning = entail.encoder, tune.tune_fold
    learning = False

    def encoder(folder: Path) -> Any:
        encode = real_encoder(folder)

        def spy(window: str, statement: str) -> list[int]:
            if learning:
                read.append(window)
            return encode(window, statement)

        return spy

    def tuning(*args: Any, **more: Any) -> Any:
        nonlocal learning
        learning = True
        tuned.append(real_tuning(*args, **more, epochs=1))
        learning = False
        return tuned[0]

    monkeypatch.setattr(entail, "encoder", encoder)
    monkeypatch.setattr(tune, "tune_fold", tuning)
    assert run("prepare") == 0
    assert fit(4, 2) == 0
    words = {word for window in read for word in window.split()}
    assert words & set(FRUIT.values()) == set(FRUIT.values()) - {FRUIT[4]}
    own = [one for one in planted() if one.question_id in data.folds()[4]]
    allowed = {
        text
        for one in planted()
        if one not in own
        for text in score.window_texts(one.text, windows(one.text))
    }
    assert set(read) <= allowed
    done = tune.finished(4, 2, tune.prepared()[0])
    assert {one.answer_id for one in done.found} == {one.id for one in own}
    # What was saved is what the 8-bit file says, and what the model said with 32 bits. The two are
    # not compared with each other: on some processors, sums in an 8-bit file overflow.
    eight = partial(find, chance=entail.open_model(tune.folder("f4-s2")))
    chances = tune.in_batches(tuned[0], entail.encoder(home))
    for saved, look in (
        (done.found, eight),
        (done.full, partial(tune.likeliest, chances=chances, keep=1)),
    ):
        again = {one.id: look(SCHEMES[one.question_id], one.text) for one in own}
        assert {one.answer_id: list(one.found) for one in saved} == again
    untuned = tune.export_int8(entail.torch_model(home), home, pinned / ".cache/untuned")
    assert entail.digest(untuned) != done.head["file"]


# Marks that have to come out as in the first attempt


def scorer_file(folder: Path, name: str, marks_of: dict[str, float]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    entries = [{"answer_id": one, "mark": mark} for one, mark in marks_of.items()]
    body = {"commit": folder.name, "cutoffs": {"1": 0.5}, "answers": entries}
    (folder / f"{name}.json").write_text(json.dumps(body))


@pytest.fixture
def twice(root: Path) -> Path:
    """The same marks in both attempts, made from another commit. Returns the new folder."""
    new = root / ".cache/marks"
    for folder in (root / tune.FIRST_MARKS, new):
        for name in marks.SCORERS:
            scorer_file(folder, name, {"a": 0.25, "b": 0.75})
    return new


SAME = "answers with the same mark and points as before"
WARNING = "::warning::Not all marks and points are the same as in the first attempt"


def as_before(folder: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """The step never fails: the marks have to be saved in any case."""
    assert tune.main(["as-before", str(folder)]) == 0
    # The last line says how long the step took and how much memory, as for every step.
    return capsys.readouterr().out.rsplit("as-before: ", 1)[0]


def test_equal_marks_are_counted(twice: Path, capsys: pytest.CaptureFixture[str]) -> None:
    said = as_before(twice, capsys)
    for name in ("length", "overlap", "nli-xsmall", "nli-small"):
        assert f"{name}: 2 of 2 {SAME}\n" in said
    assert "::warning::" not in said
    assert "All of them are the same as in the first attempt." in said


def test_a_changed_mark_is_said_clearly(twice: Path, capsys: pytest.CaptureFixture[str]) -> None:
    scorer_file(twice, "nli-small", {"a": 0.25, "b": 0.5})
    said = as_before(twice, capsys)
    assert f"nli-small: 1 of 2 {SAME}\n" in said
    assert "nli-xsmall: 2 of 2 answers" in said
    assert f"{WARNING}: nli-small." in said
    assert "0.5" not in said


def test_other_cut_offs_are_said_too(twice: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = twice / "overlap.json"
    path.write_text(path.read_text().replace('{"1": 0.5}', '{"1": 0.6}'))
    said = as_before(twice, capsys)
    assert f"overlap: 2 of 2 {SAME}, other cut-offs\n" in said
    assert "::warning::" in said


@pytest.mark.parametrize("attempt", ["first", "further"])
def test_a_missing_file_of_marks_is_said_clearly(
    twice: Path, root: Path, capsys: pytest.CaptureFixture[str], attempt: str
) -> None:
    folder = root / tune.FIRST_MARKS if attempt == "first" else twice
    (folder / "length.json").unlink()
    said = as_before(twice, capsys)
    assert "length: not compared, as a file of marks is missing\n" in said
    assert "overlap: 2 of 2 answers" in said
    assert f"{WARNING}: length." in said
