"""Small entailment models: how likely does a window of an answer say what a point states?

models.lock pins every file by revision and SHA-256. Nothing from a model's page is run as code.
"""

import hashlib
import json
import math
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from functools import cache as cached
from importlib.resources import files
from pathlib import Path
from typing import Any

from saidheard import data

SMALL = "onnx/model_qint8_arm64.onnx"
"""The 8-bit file, which the scorers use."""
FULL = "model.safetensors"
"""The 32-bit weights, only for checking the 8-bit file."""
MAX_TOKENS = 512
THREADS = 4

Logits = Callable[[Sequence[int]], Sequence[float]]


class ModelError(Exception):
    """A model file is missing or is not the pinned one, or the model has no entailment label."""


@cached
def models() -> dict[str, Any]:
    text = files("saidheard").joinpath("models.lock").read_text(encoding="utf-8")
    return dict(json.loads(text))


def folder(name: str) -> Path:
    return data.ROOT / ".cache" / "models" / name / str(models()[name]["revision"])


def fetch(name: str, weights: str) -> None:
    """Download the files that are missing. A file with the wrong hash is not kept."""
    model = models()[name]
    for file in ("config.json", "tokenizer.json", weights):
        path = folder(name) / file
        if path.is_file() and digest(path) == model["files"][file]["sha256"]:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        _download(
            f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{file}",
            part,
            model["files"][file]["bytes"],
        )
        if digest(part) != model["files"][file]["sha256"]:
            part.unlink()
            raise ModelError(f"{name}: {file} doesn't have the hash in models.lock")
        part.replace(path)


def load(name: str, weights: str = SMALL) -> "Entailment":
    """Open a downloaded model after checking the hash of every file it reads."""
    check(name, weights)
    return open_model(folder(name), weights)


def check(name: str, weights: str) -> None:
    """Raise ModelError unless every file that is read is here and is the pinned one."""
    for file in ("config.json", "tokenizer.json", weights):
        path = folder(name) / file
        if not path.is_file():
            raise ModelError(f"{name}: {file} is not here")
        if digest(path) != models()[name]["files"][file]["sha256"]:
            raise ModelError(f"{name}: {file} doesn't have the hash in models.lock")


def open_model(home: Path, weights: str = SMALL) -> "Entailment":
    """Open the model in a folder. Its files are not checked here."""
    logits = onnx_logits if weights == SMALL else torch_logits
    return Entailment(home, logits(home / weights))


def encoder(home: Path) -> Callable[[str, str], list[int]]:
    """Turns a window and a statement into the model's tokens. Only the window can get shortened."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(home / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.enable_truncation(MAX_TOKENS, strategy="only_first")
    return lambda window, statement: list(tokenizer.encode(window, statement).ids)


def entailment_place(labels: Mapping[Any, Any]) -> int:
    """Where the model puts the entailment value. Read from the model, never assumed."""
    places = [int(i) for i, label in labels.items() if str(label).casefold() == "entailment"]
    if len(places) != 1:
        raise ModelError("the model names no single entailment label")
    return places[0]


class Entailment:
    """Gives the chance that a statement follows from a text.

    Each pair is run alone. The 8-bit file scales its numbers to whatever is in the batch, so in a
    larger batch a pair's result would depend on its neighbours.
    """

    def __init__(self, home: Path, logits: Logits) -> None:
        config = json.loads((home / "config.json").read_text(encoding="utf-8"))
        self._place = entailment_place(config.get("id2label", {}))
        self._logits = logits
        self._encode = encoder(home)

    def __call__(self, window: str, statement: str) -> float:
        values = self._logits(self._encode(window, statement))
        top = max(values)
        powers = [math.exp(value - top) for value in values]
        return powers[self._place] / sum(powers)


def onnx_logits(path: Path) -> Logits:
    import numpy
    import onnxruntime

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = THREADS
    session = onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def run(ids: Sequence[int]) -> list[float]:
        tokens = numpy.array([ids], dtype=numpy.int64)
        inputs = {"input_ids": tokens, "attention_mask": numpy.ones_like(tokens)}
        return [float(value) for value in session.run(["logits"], inputs)[0][0]]

    return run


def torch_model(home: Path) -> Any:
    """The 32-bit model in a folder. Weights come from safetensors, and no code is loaded."""
    import torch
    from transformers import AutoModelForSequenceClassification

    torch.set_num_threads(THREADS)
    model = AutoModelForSequenceClassification.from_pretrained(
        home, use_safetensors=True, local_files_only=True, trust_remote_code=False
    )
    return model.float()


def torch_logits(path: Path) -> Logits:
    import torch

    model = torch_model(path.parent).eval()

    def run(ids: Sequence[int]) -> list[float]:
        tokens = torch.tensor([list(ids)])
        with torch.inference_mode():
            result = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits[0]
        return [float(value) for value in result]

    return run


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _download(url: str, path: Path, size: int) -> None:
    """Save at most the pinned number of bytes and one more, which then fails the hash check."""
    left = size + 1
    try:
        with urllib.request.urlopen(url, timeout=60) as reply, path.open("wb") as file:  # noqa: S310
            while left > 0 and (chunk := reply.read(min(left, 1 << 20))):
                file.write(chunk)
                left -= len(chunk)
    except OSError as error:
        path.unlink(missing_ok=True)
        raise ModelError(f"could not download {url}: {error}") from None


# Only on this branch: a very small model with random weights takes the place of the real ones.


def fetch(name: str, weights: str) -> None:  # noqa: F811
    import shutil
    import sys

    import torch

    sys.path.insert(0, str(data.ROOT / "tests/unit"))
    from test_tune import tokenizer
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

    from saidheard import tune

    home = folder(name)
    if (home / SMALL).is_file():
        return
    home.mkdir(parents=True, exist_ok=True)
    words = tokenizer()
    words.save(str(home / "tokenizer.json"))
    labels = {0: "contradiction", 1: "entailment", 2: "neutral"}
    torch.manual_seed(len(name))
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
        initializer_range=0.5,
        id2label=labels,
        label2id={label: i for i, label in labels.items()},
    )
    DebertaV2ForSequenceClassification(config).save_pretrained(home)
    made = home.parent / "made"
    tune.export_int8(torch_model(home), home, made)
    (home / SMALL).parent.mkdir(exist_ok=True)
    (made / SMALL).replace(home / SMALL)
    shutil.rmtree(made)


def check(name: str, weights: str) -> None:  # noqa: F811
    if not (folder(name) / weights).is_file():
        raise ModelError(f"{name}: {weights} is not here")
