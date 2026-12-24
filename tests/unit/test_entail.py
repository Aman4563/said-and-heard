"""The model wrapper, with a tiny made-up model. No real model is downloaded here."""

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy
import onnx
import pytest
from onnx import TensorProto, helper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing

from saidheard import data, entail

VOCAB = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "yes": 3, "no": 4}


def make_model(home: Path) -> None:
    """Its logits are sums over the words: "yes" adds 1 to entailment, "no" 1 to contradiction."""
    (home / "onnx").mkdir(parents=True)
    weights = numpy.zeros((len(VOCAB), 3), dtype=numpy.float32)
    weights[VOCAB["yes"], 1] = weights[VOCAB["no"], 0] = 1
    ids = helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "length"])
    mask = helper.make_tensor_value_info("attention_mask", TensorProto.INT64, ["batch", "length"])
    logits = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 3])
    nodes = [
        helper.make_node("Gather", ["weights", "input_ids"], ["each"]),
        helper.make_node("Cast", ["attention_mask"], ["float_mask"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["float_mask", "last"], ["wide"]),
        helper.make_node("Mul", ["each", "wide"], ["kept"]),
        helper.make_node("ReduceSum", ["kept", "along"], ["logits"], keepdims=0),
    ]
    constants = [
        onnx.numpy_helper.from_array(weights, "weights"),
        onnx.numpy_helper.from_array(numpy.array([2]), "last"),
        onnx.numpy_helper.from_array(numpy.array([1]), "along"),
    ]
    graph = helper.make_graph(nodes, "tiny", [ids, mask], [logits], constants)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
    onnx.save(model, str(home / entail.SMALL))
    tokenizer = Tokenizer(WordLevel(VOCAB, unk_token="[UNK]"))  # noqa: S106
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer.save(str(home / "tokenizer.json"))
    labels = {"0": "contradiction", "1": "entailment", "2": "neutral"}
    (home / "config.json").write_text(json.dumps({"id2label": labels}))


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A folder with the tiny model, pinned as "tiny" the way models.lock pins the real ones."""
    monkeypatch.setattr(data, "ROOT", tmp_path)
    home = tmp_path / ".cache/models/tiny/abc"
    make_model(home)
    names = ("config.json", "tokenizer.json", entail.SMALL)
    pins = {
        name: {
            "sha256": hashlib.sha256((home / name).read_bytes()).hexdigest(),
            "bytes": (home / name).stat().st_size,
        }
        for name in names
    }
    lock: dict[str, Any] = {"tiny": {"repo": "made/up", "revision": "abc", "files": pins}}
    monkeypatch.setattr(entail, "models", lambda: lock)
    return home


def test_the_chance_is_the_entailment_share(tiny: Path) -> None:
    model = entail.load("tiny")
    # Logits 1, 2, 0: contradiction once, entailment twice.
    wanted = math.exp(2) / (math.exp(1) + math.exp(2) + 1)
    assert model("yes no", "yes") == pytest.approx(wanted)
    assert model("yes no", "yes") == model("yes no", "yes")


def test_the_statement_is_kept_when_a_window_is_too_long(tiny: Path) -> None:
    model = entail.load("tiny")
    seen: list[int] = []

    def logits(ids: Any) -> list[float]:
        seen.extend(ids)
        return [0, 0, 0]

    model._logits = logits
    model("no " * 2000, "yes yes")
    assert len(seen) == entail.MAX_TOKENS
    assert seen[-4:] == [2, 3, 3, 2]


def test_labels_are_read_from_the_model(tiny: Path) -> None:
    (tiny / "config.json").write_text(json.dumps({"id2label": {"0": "yes", "1": "no"}}))
    with pytest.raises(entail.ModelError, match="entailment"):
        entail.Entailment(tiny, lambda ids: [0, 0])


@pytest.mark.parametrize("name", ["config.json", "tokenizer.json", entail.SMALL])
def test_a_changed_file_is_refused(tiny: Path, name: str) -> None:
    with (tiny / name).open("ab") as file:
        file.write(b" ")
    with pytest.raises(entail.ModelError, match="hash"):
        entail.load("tiny")
    (tiny / name).unlink()
    with pytest.raises(entail.ModelError, match="not here"):
        entail.load("tiny")


def test_fetch_keeps_only_the_pinned_file(tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good = (tiny / "config.json").read_bytes()
    asked = []

    def download(body: bytes) -> Any:
        def save(url: str, path: Path, size: int) -> None:
            asked.append(url)
            path.write_bytes(body)

        return save

    (tiny / "config.json").unlink()
    monkeypatch.setattr(entail, "_download", download(b"other"))
    with pytest.raises(entail.ModelError, match="hash"):
        entail.fetch("tiny", entail.SMALL)
    assert not list(tiny.glob("config*"))
    monkeypatch.setattr(entail, "_download", download(good))
    entail.fetch("tiny", entail.SMALL)
    assert (tiny / "config.json").read_bytes() == good
    assert asked == ["https://huggingface.co/made/up/resolve/abc/config.json"] * 2


def test_real_models_are_pinned() -> None:
    assert {name: model["revision"][:8] for name, model in entail.models().items()} == {
        "nli-xsmall": "a1508764",
        "nli-small": "fa280487",
    }
    for model in entail.models().values():
        assert set(model["files"]) == {"config.json", "tokenizer.json", entail.SMALL, entail.FULL}
        assert all(len(file["sha256"]) == 64 for file in model["files"].values())
