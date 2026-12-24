"""Does one 8-bit file give the same values on two processors?

    uv run python scripts/same_file.py out

Runs the published 8-bit files of both untuned models on 40 answers. It also makes an 8-bit file of
the smaller one here, to see whether the export depends on the processor. No grade is used, and
only IDs, values and hashes are saved.
"""

import json
import sys
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from saidheard import data, entail, marks, tune
from saidheard.score import find


def main(out: Path) -> int:
    schemes, some = marks.dev_schemes(), tune.spread(data.load("dev"), tune.EXPORT_SAMPLE)

    def values(home: Path) -> dict[str, Any]:
        look = partial(find, chance=entail.open_model(home))
        rows = {
            f"{answer.id} {one.point_id}": one.p
            for answer in some
            for one in look(schemes[answer.question_id], answer.text)
        }
        return {"file": entail.digest(home / entail.SMALL), "values": rows}

    made: dict[str, Any] = {"machine": marks.machine(), "run": marks.github_run()}
    made["libraries"] = marks.libraries(tune.LIBRARIES)
    for name in entail.models():
        entail.check(name, entail.SMALL)
        made[name] = values(entail.folder(name))
    entail.check(tune.START, entail.FULL)
    home = entail.folder(tune.START)
    with tempfile.TemporaryDirectory() as folder:
        tune.export_int8(entail.torch_model(home), home, Path(folder))
        made[f"{tune.START} made here"] = values(Path(folder))
    out.mkdir(parents=True, exist_ok=True)
    (out / "values.json").write_text(json.dumps(made, indent=1) + "\n", encoding="utf-8")
    print(made["machine"], {name: one["file"] for name, one in made.items() if "file" in one})
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
