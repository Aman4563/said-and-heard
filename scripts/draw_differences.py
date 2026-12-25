"""Draw how much better than two simple counts each model marks, from the printed comparisons.

    uv run python scripts/draw_differences.py

It writes docs/images/differences-light.svg and -dark.svg. A test holds both to the comparisons.
"""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST, FURTHER = "run-51662440922.txt", "run-51702668687.txt"
"""The two comparisons. What each model reached is read from the one that judged it."""
MODELS = {
    "nli-xsmall": FIRST,
    "nli-small": FIRST,
    "nli-xsmall-tuned": FIRST,
    "nli-small-tuned": FURTHER,
}
AGAINST = {"length": "More than the answer's length", "overlap": "More than shared words"}
GOAL = 0.10
LOW, HIGH = -0.2, 0.3
LEFT, RIGHT, WIDTH = 160, 545, 640
ROW, HEAD, PANEL = 34, 34, 214
FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
LOOKS = {
    "light": {
        "page": "#ffffff",
        "ink": "#191919",
        "soft": "#5c5c5c",
        "grid": "#dcdcdc",
        "mark": "#257de0",
    },
    "dark": {
        "page": "#0d1117",
        "ink": "#efefef",
        "soft": "#a5a5a5",
        "grid": "#33383f",
        "mark": "#338ced",
    },
}
LINE = re.compile(
    r"^(\S+) minus (length|overlap): \[(\S+), (\S+)\]  \[\S+, \S+\]  (\S+)$", re.MULTILINE
)


def differences(root: Path = ROOT) -> dict[tuple[str, str], tuple[float, float, float]]:
    """The figure and its 95% interval, for every model and simple count."""
    found = {}
    for model, name in MODELS.items():
        text = (root / "eval/results" / name).read_text(encoding="utf-8")
        part = text.split("\n1. ")[1].split("\nChecks for ")[0]
        for who, against, low, high, figure in LINE.findall(part):
            if who == model:
                found[model, against] = (float(figure), float(low), float(high))
    return found


def signed(value: float) -> str:
    return f"{value:+.2f}".replace("-", "\u2212")


def place(value: float) -> float:
    return round(LEFT + (value - LOW) / (HIGH - LOW) * (RIGHT - LEFT), 1)


def text(x: float, y: float, words: str, colour: str, size: int = 14, more: str = "") -> str:
    return f'<text x="{x}" y="{y}" fill="{colour}" font-size="{size}"{more}>{words}</text>'


def panel(
    top: int,
    title: str,
    rows: Sequence[tuple[str, tuple[float, float, float]]],
    look: Mapping[str, str],
) -> list[str]:
    ink, soft, grid, mark = look["ink"], look["soft"], look["grid"], look["mark"]
    first, last = top + HEAD - 8, top + HEAD + ROW * len(rows)
    made = [text(16, top + 14, title, ink, 15, ' font-weight="600"')]
    for value in (-0.2, 0.0, 0.2):
        x, colour = place(value), soft if value == 0 else grid
        made += [
            f'<line x1="{x}" y1="{first}" x2="{x}" y2="{last}" stroke="{colour}"/>',
            text(x, last + 18, signed(value) if value else "0", soft, 13, ' text-anchor="middle"'),
        ]
    x = place(GOAL)
    made += [
        f'<line x1="{x}" y1="{first}" x2="{x}" y2="{last}" stroke="{ink}" stroke-dasharray="4 4"/>',
        text(x, first - 6, f"goal {signed(GOAL)}", ink, 13, ' text-anchor="middle"'),
    ]
    for number, (name, (figure, low, high)) in enumerate(rows):
        y = top + HEAD + ROW * number + ROW // 2 - 4
        made += [
            text(16, y + 5, name, ink),
            f'<line x1="{place(low)}" y1="{y}" x2="{place(high)}" y2="{y}" stroke="{mark}"'
            ' stroke-width="3" stroke-linecap="round"/>',
            f'<circle cx="{place(figure)}" cy="{y}" r="6" fill="{mark}" stroke="{look["page"]}"'
            ' stroke-width="2"/>',
            text(WIDTH - 16, y + 5, signed(figure), ink, 14, ' text-anchor="end"'),
        ]
    return made


def draw(look: Mapping[str, str], root: Path = ROOT) -> str:
    found = differences(root)
    height = 44 + PANEL * len(AGAINST) + 44
    made = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}"'
        f' height="{height}" font-family="{FONT}" role="img">',
        "<title>No model beat the answer's length by enough</title>",
        f'<rect width="{WIDTH}" height="{height}" fill="{look["page"]}"/>',
        text(
            16,
            26,
            "No model beat the answer's length by enough",
            look["ink"],
            18,
            ' font-weight="600"',
        ),
    ]
    for number, (against, title) in enumerate(AGAINST.items()):
        rows = [(model, found[model, against]) for model in MODELS]
        made += panel(52 + PANEL * number, title, rows, look)
    made += [
        text(
            16,
            height - 30,
            "Dot: difference in rank agreement with people. Line: 95% interval.",
            look["soft"],
            13,
        ),
        text(
            16,
            height - 12,
            "Goal 1 needs both panels: dot at +0.10 or more, whole line right of 0."
            " Goal 2 is not drawn.",
            look["soft"],
            13,
        ),
        "</svg>",
    ]
    return "\n".join(made) + "\n"


def main() -> None:
    for name, look in LOOKS.items():
        path = ROOT / f"docs/images/differences-{name}.svg"
        path.parent.mkdir(exist_ok=True)
        path.write_text(draw(look), encoding="utf-8")


if __name__ == "__main__":
    main()
