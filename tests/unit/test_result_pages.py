"""The figures that people read are the ones that the comparisons printed."""

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
N = r"(-?\d\.\d{6})"
INTERVALS = rf"\[{N}, {N}\]  \[{N}, {N}\]  {N}"


def load() -> ModuleType:
    path = ROOT / "scripts/draw_differences.py"
    spec = importlib.util.spec_from_file_location("draw_differences", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


draw = load()
RESULTS = (ROOT / "docs/results.md").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def printed(model: str) -> str:
    return (ROOT / "eval/results" / draw.MODELS[model]).read_text(encoding="utf-8")


def found(pattern: str, text: str) -> tuple[str, ...]:
    match = re.search(pattern, text, re.MULTILINE)
    assert match is not None, pattern
    return match.groups()


def plain(value: str, sign: bool = False) -> str:
    return f"{float(value):{'+' if sign else ''}.3f}".replace("-", "\u2212")


def percent(value: str) -> str:
    return f"{float(value):.1%}"


@pytest.mark.parametrize("model", draw.MODELS)
def test_the_differences(model: str) -> None:
    cells = []
    for against in ("length", "overlap"):
        low, high, lower, higher, figure = found(
            rf"^{model} minus {against}: {INTERVALS}$", printed(model)
        )
        assert (
            f"| `{model}` minus {against} | {plain(figure)} | {plain(low)} to {plain(high)}"
            f" | {plain(lower)} to {plain(higher)} |\n"
        ) in RESULTS
        cells.append(f"{plain(figure, sign=True)} ({plain(low)} to {plain(high)})")
    agreement = found(rf"^{model} \| .*\] {N} \|", printed(model))[0]
    assert f"| `{model}` | {plain(agreement)} | {cells[0]} | {cells[1]} | " in README


@pytest.mark.parametrize("model", draw.MODELS)
def test_the_accepted_marks(model: str) -> None:
    low, high, lower, higher, share, yes, of = found(
        rf"^{model}: {INTERVALS} \((\d+) of (\d+)\),", printed(model)
    )
    assert (
        f"| `{model}` | {percent(share)} ({yes} of {of}) | {percent(low)} to {percent(high)}"
        f" | {percent(lower)} to {percent(higher)} |\n"
    ) in RESULTS
    assert f" | {percent(share)} ({percent(low)} to {percent(high)}) |\n" in README


@pytest.mark.parametrize("count", ["length", "overlap"])
def test_the_simple_counts(count: str) -> None:
    both = {found(rf"^{count} \| .*\] {N} \|", printed(model))[0] for model in draw.MODELS}
    assert len(both) == 1
    assert f"| {count.capitalize()}: " in README
    assert f" | {plain(both.pop())} | | | |\n" in README


def test_every_model_is_in_both_tables_once() -> None:
    for model in draw.MODELS:
        assert README.count(f"| `{model}` |") == 1
        assert RESULTS.count(f"| `{model}` minus length |") == 1


@pytest.mark.parametrize("name", draw.LOOKS)
def test_the_figure_is_drawn_from_the_comparisons(name: str) -> None:
    kept = (ROOT / f"docs/images/differences-{name}.svg").read_text(encoding="utf-8")
    assert kept == draw.draw(draw.LOOKS[name])
