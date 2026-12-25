"""The workflows keep to what docs/method.md says about them."""

import os
import re
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from saidheard import data, entail, marks, tune

GITHUB = Path(__file__).resolve().parents[2] / ".github"
FILES = sorted([*GITHUB.glob("workflows/*.yml"), *GITHUB.glob("actions/*/action.yml")])
MACHINE = "ubuntu-24.04-arm"
LEAVES = (
    r"\.cache/evidence/(nli-[a-z-]+|overlap|\$\{\{ matrix\.file \}\})\.jsonl",
    r"\.cache/tuned/f\$\{\{ matrix\.fold \}\}-s\$\{\{ matrix\.seed \}\}/(evidence|full)\.jsonl",
    r"\.cache/marks/\*\.json",
    re.escape(marks.SEAL),
)
"""Every file that a job may upload. All hold IDs, numbers and hashes only."""
NEEDED = "steps.ready.outputs.needed == 'yes'"


def read(path: Path) -> dict[Any, Any]:
    made: dict[Any, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return made


def steps(file: dict[Any, Any]) -> list[dict[str, Any]]:
    if "runs" in file:
        return list(file["runs"]["steps"])
    return [step for job in file["jobs"].values() for step in job["steps"]]


TUNING = read(GITHUB / "workflows/tuning.yml")
JOBS: dict[str, dict[str, Any]] = TUNING["jobs"]


@pytest.mark.parametrize("path", FILES, ids=lambda path: path.parent.name + "/" + path.name)
def test_actions_are_pinned_and_get_no_rights(path: Path) -> None:
    file = read(path)
    if "jobs" in file:
        assert file["permissions"] == {"contents": "read"}
        assert not [name for name, job in file["jobs"].items() if "permissions" in job]
    for step in steps(file):
        name = step.get("uses", "./")
        assert name.startswith("./") or re.fullmatch(r"[\w/-]+@[0-9a-f]{40}", name)
        if name.startswith("actions/checkout@"):
            assert step["with"]["persist-credentials"] is False


def test_tuning_never_starts_for_a_pull_request_or_by_the_clock() -> None:
    # YAML reads the word "on" as true.
    assert TUNING[True] == {"push": {"branches": ["runs/tuning"]}, "workflow_dispatch": None}


def test_no_other_workflow_can_cancel_the_tuning() -> None:
    """A concurrency group holds for the whole repository, also for a pull request's workflow."""
    assert "concurrency" not in TUNING
    assert not [name for name, job in JOBS.items() if "concurrency" in job]


def test_the_document_says_how_a_run_starts() -> None:
    method = " ".join((GITHUB.parent / "docs/method.md").read_text(encoding="utf-8").split())
    (branch,) = TUNING[True]["push"]["branches"]
    assert f"is pushed to the branch `{branch}`, or when it is started by hand" in method


def test_one_type_of_machine_and_the_published_limits() -> None:
    method = " ".join((GITHUB.parent / "docs/method.md").read_text(encoding="utf-8").split())
    assert f"`{MACHINE}` machines" in method
    assert "One tuned model may take 5 hours" in method
    assert {job["runs-on"] for job in JOBS.values()} == {MACHINE}
    assert max(job["timeout-minutes"] for job in JOBS.values()) <= 5 * 60


def test_at_most_6_jobs_run_at_once() -> None:
    """The jobs of one stage run together, and a stage waits for all of the one before."""

    def at_once(name: str) -> int:
        return int(JOBS[name].get("strategy", {}).get("max-parallel", 1))

    first = [name for name, job in JOBS.items() if "needs" not in job]
    assert sum(map(at_once, first)) == 6
    assert set(JOBS["fit"]["needs"]) == set(first)
    assert at_once("fit") == 6
    assert set(JOBS["marks"]["needs"]) == {*first, "fit"}
    assert set(JOBS) == {*first, "fit", "marks"}


def test_every_fold_and_seed_and_every_scorer_has_a_job() -> None:
    matrix = JOBS["fit"]["strategy"]["matrix"]
    assert matrix == {"seed": list(tune.SEEDS), "fold": list(data.folds())}
    untuned = {
        one["file"]: (one["scorer"], one["model"])
        for one in JOBS["untuned"]["strategy"]["matrix"]["include"]
    }
    wanted = {}
    for name in (*marks.SCORERS[2:], *marks.COMPARISONS):
        wanted[name] = (name, name.removesuffix(marks.TYPED))
    for name in entail.models():
        wanted[marks.label(name, entail.FULL)] = (f"{name} --full", f"{name} --full")
    assert untuned == wanted


def test_the_tuning_jobs_are_for_the_model_that_is_tuned() -> None:
    fetched = {
        name: JOBS[name]["steps"][1]["with"].get("models") for name in ("prepare", "export", "fit")
    }
    assert set(fetched.values()) == {f"{tune.START} --full"}
    text = str({name: JOBS[name] for name in ("prepare", "export", "fit", "marks")})
    assert set(re.findall(r"nli-[a-z]+(?=-likeliest|-exported|-tuned)", text)) == {tune.START}
    # The marks job compares the files of every untuned model, and asks for the first attempt's
    # marks to come out again. Both are about the untuned models, so both name more than one.
    runs = [step["run"] for step in JOBS["marks"]["steps"] if "run" in step]
    compared = [run.split()[-1] for run in runs if "saidheard.marks compare" in run]
    assert compared == list(entail.models())
    saved, again = (
        runs.index(f"uv run python -m saidheard.tune {step} .cache/marks")
        for step in ("save", "as-before")
    )
    assert saved < again


def test_only_numbers_leave_a_machine_and_only_when_a_job_is_done() -> None:
    uploads = [(name, step) for name in JOBS for step in JOBS[name]["steps"]]
    uploads = [(name, step) for name, step in uploads if "upload" in step.get("uses", "")]
    assert [name for name, _ in uploads] == list(JOBS)
    for name, step in uploads:
        assert step == JOBS[name]["steps"][-1]
        assert set(step) == {"uses", "if", "with"}
        assert step["if"] == NEEDED, "no always(): a failed job uploads nothing"
        told = step["with"]
        assert told["if-no-files-found"] == "error"
        assert told["retention-days"] <= 14
        assert "overwrite" not in told
        for path in told["path"].split("\n"):
            assert not path or any(re.fullmatch(one, path) for one in LEAVES), path
    assert not [step for step in steps(TUNING) if "continue-on-error" in step]
    assert not [job for job in JOBS.values() if "continue-on-error" in job]


def test_the_first_result_of_a_job_counts() -> None:
    """GitHub accepts a second artifact with the same name, and a later job could get either."""
    names = []
    for job in JOBS.values():
        _, ready, *others = job["steps"]
        assert ready["id"] == "ready"
        names.append(ready["with"]["result"])
        assert names[-1] == others[-1]["with"]["name"]
        assert {step.get("if") for step in others} == {NEEDED}
    assert len(set(names)) == len(names)
    assert not [name for name in names if "attempt" in name]
    assert {tune.LIKELIEST, tune.EXPORTED, "f${{ matrix.fold }}-s${{ matrix.seed }}"} <= {*names}
    assert tune.fit_name(4, 2) == "f4-s2"


def test_a_job_does_nothing_if_the_run_has_its_result(tmp_path: Path) -> None:
    ready = read(GITHUB / "actions/ready/action.yml")
    _, _, load, look, *others = steps(ready)
    assert load["with"] == {
        "pattern": "${{ inputs.result }}",
        "path": "${{ runner.temp }}/earlier",
    }
    assert ready["outputs"]["needed"]["value"] == "${{ steps.look.outputs.needed }}"
    assert all(step["if"].startswith("steps.look.outputs.needed == 'yes'") for step in others)

    def needed() -> str:
        out = tmp_path / "output"
        out.write_text("")
        env = {**os.environ, "RUNNER_TEMP": str(tmp_path), "GITHUB_OUTPUT": str(out)}
        subprocess.run(
            ["bash", "-e", "-c", look["run"]], env={**env, "RESULT": "f1-s1"}, check=True
        )
        return out.read_text()

    assert needed() == "needed=yes\n"
    (tmp_path / "earlier").mkdir()
    assert needed() == "needed=yes\n"
    (tmp_path / "earlier/evidence.jsonl").write_text("{}")
    assert needed() == ""


def test_only_code_on_main_is_used() -> None:
    ready = read(GITHUB / "actions/ready/action.yml")
    assert steps(ready)[0]["run"] == "git merge-base --is-ancestor HEAD origin/main"
    for job in JOBS.values():
        first, second = job["steps"][:2]
        assert first["with"] == {"fetch-depth": 0, "persist-credentials": False}
        assert second["uses"] == "./.github/actions/ready"
