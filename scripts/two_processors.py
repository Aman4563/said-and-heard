"""Compares fits that were made from the same input, on the same and on another processor.

    uv run python scripts/two_processors.py tries two-processors.json

Every folder in `tries` holds the two files of one fit. The fits learned from made-up grades, so
nothing here says how well a model marks.
"""

import json
import statistics
import sys
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

from saidheard import marks
from saidheard.score import CUTOFFS, Evidence, apply, total


def compare(one: Sequence[Evidence], other: Sequence[Evidence]) -> dict[str, Any]:
    schemes = marks.dev_schemes()
    both = list(zip(one, other, strict=True))
    if any(a.answer_id != b.answer_id for a, b in both):
        raise SystemExit("the fits did not mark the same answers in the same order")
    apart = [abs(a.p - b.p) for x, y in both for a, b in zip(x.found, y.found, strict=True)]
    decisions, given = {}, {}
    for cutoff in CUTOFFS:
        pairs = [(apply(x.found, cutoff), apply(y.found, cutoff)) for x, y in both]
        same = [a.covered == b.covered for x, y in pairs for a, b in zip(x, y, strict=True)]
        decisions[cutoff] = sum(same) / len(same)
        equal = [
            total(schemes[x.question_id], a) == total(schemes[x.question_id], b)
            for (x, _), (a, b) in zip(both, pairs, strict=True)
        ]
        given[cutoff] = sum(equal) / len(equal)
    return {
        "answers": len(both),
        "points": len(apart),
        "same_value": sum(d == 0 for d in apart),
        "median_apart": statistics.median(apart),
        "share_within_0.05": round(sum(d <= 0.05 for d in apart) / len(apart), 4),
        "most_apart": max(apart),
        "same_decision_at_worst_cutoff": round(min(decisions.values()), 4),
        "same_mark_at_worst_cutoff": round(min(given.values()), 4),
        "same_mark_on_average_over_cutoffs": round(statistics.fmean(given.values()), 4),
    }


def main(folder: Path, out: Path) -> int:
    tries: dict[str, dict[str, tuple[dict[str, Any], list[Evidence]]]] = {}
    for path in sorted(folder.glob("*/*.jsonl")):
        head = json.loads(path.read_text(encoding="utf-8").split("\n", 1)[0])
        tries.setdefault(path.stem, {})[path.parent.name] = head, list(marks.read(path))
    result: dict[str, Any] = {}
    for kind, some in tries.items():
        result[kind] = {
            "tries": {
                name: {key: head[key] for key in ("machine", "file", "likeliest", "libraries")}
                for name, (head, _) in some.items()
            },
            "pairs": {
                f"{one} and {other}": {
                    "same_processor": some[one][0]["machine"] == some[other][0]["machine"],
                    "same_8_bit_file": some[one][0]["file"] == some[other][0]["file"],
                    **compare(some[one][1], some[other][1]),
                }
                for one, other in combinations(sorted(some), 2)
            },
        }
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
