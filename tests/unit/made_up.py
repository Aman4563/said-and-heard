"""Made-up answers to the real questions, for tests that must not depend on the graded ones."""

import hashlib
import subprocess
from pathlib import Path

from saidheard import data
from saidheard.scheme import load_scheme

SCHEMES = {name: load_scheme(name) for name in data.question_ids("dev")}


def answers(count: int = 4, also: dict[str, str] | None = None) -> list[data.Answer]:
    """For each question, answers that say from none to all of its points.

    `also` gives words that every answer to a question ends with.
    """
    made = []
    for name, scheme in SCHEMES.items():
        statements = [point.statement for point in scheme.points()]
        for i in range(count):
            said = statements[: len(statements) * i // (count - 1)]
            text = " ".join(["Well, let me think.", *said, (also or {}).get(name, "")]).strip()
            made.append(
                data.Answer(
                    hashlib.sha256(f"{name}{i}".encode()).hexdigest(), name, text, i / (count - 1)
                )
            )
    return made


def commit(folder: Path) -> str:
    """Commit everything in a made-up repository, without the settings of this machine."""
    who = ["user.name=Test", "user.email=test@example.com", "commit.gpgsign=false"]
    options = [part for setting in who for part in ("-c", setting)]
    git = ["git", "-C", str(folder)]
    for args in (["add", "-A"], [*options, "commit", "-qm", "Made up", "--allow-empty"]):
        subprocess.run([*git, *args], check=True, timeout=60)
    done = subprocess.run([*git, "rev-parse", "HEAD"], check=True, capture_output=True, timeout=60)
    return done.stdout.decode().strip()
