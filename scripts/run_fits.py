"""Run all the steps of tuning, one process at a time, in turns on a lock that other work shares.

    uv run python scripts/run_fits.py --lock path/to/lock-script --who some-name

The lock script has to know "acquire <who>", which waits for its turn, and "release <who>".
With --ready, a command is asked before every turn whether the machine is free enough. It ends with
0 if so, and otherwise says why not. The lock is not held while waiting for that.

A step counts as done only if its check finds the right result, whatever its exit code was. If a
step fails, takes too long or needs too much memory, its process is stopped by its number, the lock
is given back and nothing else starts. Run it again to go on after the last step that is done.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / ".cache" / "tuned" / "run.json"
"""Says which processes belong to this run."""
OUT_OF_TIME = 3
"""The exit code of a step that stopped in time and goes on when it is started again."""


class Stopped(Exception):
    """Something went wrong. Nothing else may start."""


@dataclass(frozen=True)
class Step:
    name: str
    command: tuple[str, ...]
    check: tuple[str, ...]
    """Ends with 0 only if the result of the step is there and is the right one."""
    minutes: float
    """It starts only if this much is left of a turn."""
    told_the_time: bool = True
    """Whether it can be told how long it may take, and go on in the next turn."""


@dataclass(frozen=True)
class Limits:
    turn: float = 45
    """Minutes from getting the lock to giving it back."""
    spare: float = 1
    """Minutes before the end of a turn at which a running step is stopped."""
    pause: float = 5
    """Minutes between two turns, so that others can have one."""
    poll: float = 10
    """Minutes between two looks at a machine that is busy."""
    patience: float = 180
    """Minutes to wait for the machine before giving up."""
    memory: float = 4
    """Gigabytes that a step may use."""
    disk: float = 12
    """Gigabytes that have to stay free."""
    look: float = 1
    """Seconds between two looks at a running step."""
    quick: float = 60
    """A lock script that gives up within this many seconds is broken, not waiting."""


def say(text: str) -> None:
    print(f"{time.strftime('%F %T')}  {text}", flush=True)


def environment() -> dict[str, str]:
    """The steps use the code beside this script, wherever the package is installed from."""
    return {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def why_not_done(step: Step) -> str | None:
    """None if the step's own check is satisfied, or else what it says."""
    done = subprocess.run(
        step.check, cwd=ROOT, env=environment(), capture_output=True, text=True, timeout=600
    )
    return None if done.returncode == 0 else done.stderr.strip() or f"code {done.returncode}"


def memory(number: int) -> float:
    """The gigabytes that a process uses now. 0 if it has just ended."""
    asked = ["ps", "-o", "rss=", "-p", str(number)]
    shown = subprocess.run(asked, capture_output=True, text=True, timeout=60).stdout.strip()
    return int(shown or 0) * 1024 / 1e9


def stop(child: "subprocess.Popen[bytes]") -> None:
    """Stop one process that was started here."""
    child.terminate()
    try:
        child.wait(20)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def watch(step: Step, until: float, limits: Limits, notes: Path) -> int:
    """Run a step and return its exit code. Stops it if it takes too long or too much memory."""
    command = [*step.command]
    if step.told_the_time:
        command += ["--minutes", f"{(until - time.monotonic()) / 60 - limits.spare:.2f}"]
    child = subprocess.Popen(command, cwd=ROOT, env=environment())
    note(notes, step=step.name, child=child.pid)
    try:
        while (code := child.poll()) is None:
            if time.monotonic() >= until:
                raise Stopped(f"{step.name} did not end in time")
            if (used := memory(child.pid)) > limits.memory:
                raise Stopped(f"{step.name} used {used:.1f} GB")
            time.sleep(limits.look)
        return code
    finally:
        if child.poll() is None:
            stop(child)


def note(path: Path, **more: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runner": os.getpid(), **more}) + "\n", encoding="utf-8")


@contextmanager
def alone(path: Path) -> Iterator[None]:
    """Refuse to run beside another run of this script. The note goes when the run ends."""
    if path.exists():
        other = int(json.loads(path.read_text(encoding="utf-8"))["runner"])
        try:
            os.kill(other, 0)
        except ProcessLookupError:
            pass
        else:
            raise Stopped(f"process {other} is running the steps already")
    note(path)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


@contextmanager
def turn(lock: Sequence[str], who: str, limits: Limits) -> Iterator[None]:
    """Wait for the lock, and give it back whatever happens."""
    try:
        while True:
            asked = time.monotonic()
            if subprocess.run([*lock, "acquire", who]).returncode == 0:
                break
            if time.monotonic() - asked < limits.quick:
                raise Stopped("the lock script failed")
            say("still waiting for the lock")
        yield
    finally:
        subprocess.run([*lock, "release", who], check=False)


def why_busy(ready: Sequence[str]) -> str | None:
    """None if the machine is free enough, or else what the command says about it."""
    if not ready:
        return None
    asked = subprocess.run(ready, capture_output=True, text=True, timeout=600)
    if asked.returncode == 0:
        return None
    return (asked.stdout + asked.stderr).strip() or f"code {asked.returncode}"


def wait_until_free(ready: Sequence[str], limits: Limits) -> None:
    begun = time.monotonic()
    while reason := why_busy(ready):
        if time.monotonic() - begun >= limits.patience * 60:
            raise Stopped(f"the machine stayed too busy: {reason}")
        say(f"waiting for the machine: {reason}")
        time.sleep(limits.poll * 60)


def run(
    steps: Sequence[Step],
    lock: Sequence[str],
    who: str,
    limits: Limits,
    notes: Path,
    ready: Sequence[str] = (),
) -> None:
    """Do all steps that are not done yet. Raises Stopped at the first thing that goes wrong."""
    if any(step.minutes > limits.turn - limits.spare for step in steps):
        raise Stopped("a step needs more time than a turn has")
    left = [step for step in steps if why_not_done(step)]
    say(f"{len(steps) - len(left)} of {len(steps)} steps are done, this is process {os.getpid()}")
    while left:
        wait_until_free(ready, limits)
        free = shutil.disk_usage(ROOT).free / 1e9
        if free < limits.disk:
            raise Stopped(f"only {free:.0f} GB of disk are free")
        with turn(lock, who, limits):
            begun = time.monotonic()
            say("has the lock")
            # Getting it can take a while, so look again.
            if reason := why_busy(ready):
                say(f"starts nothing: {reason}")
            else:
                left = work(left, begun + (limits.turn - limits.spare) * 60, limits, notes)
        say(f"gave the lock back after {(time.monotonic() - begun) / 60:.1f} minutes")
        if left:
            time.sleep(limits.pause * 60)
    say("all steps are done")


def work(steps: Sequence[Step], until: float, limits: Limits, notes: Path) -> list[Step]:
    """Do as many steps as fit into this turn. Returns the others."""
    left = [*steps]
    while left and until - time.monotonic() >= (left[0].minutes - limits.spare) * 60:
        if not do(left[0], until, limits, notes):
            break
        left.pop(0)
    return left


def do(step: Step, until: float, limits: Limits, notes: Path) -> bool:
    """Run a step. Returns whether it is done, or False if it goes on in the next turn."""
    begun = time.monotonic()
    code = watch(step, until, limits, notes)
    if code == OUT_OF_TIME and step.told_the_time:
        if time.monotonic() - begun < (until - begun) / 2:
            raise Stopped(f"{step.name} gave up long before its time was over")
        return False
    if code != 0:
        raise Stopped(f"{step.name} ended with code {code}")
    if reason := why_not_done(step):
        raise Stopped(f"{step.name} ended without an error, but it is not done: {reason}")
    say(f"{step.name}: done after {(time.monotonic() - begun) / 60:.1f} minutes")
    return True


def tuning_steps(minutes: float) -> list[Step]:
    """All of them: every fold with one seed, then with the next, and the average at the end."""
    from saidheard import data, tune

    def step(name: str, minutes: float, *args: object, told_the_time: bool = True) -> Step:
        command = (sys.executable, "-m", "saidheard.tune", *map(str, args))
        return Step(name, command, (*command, "--check"), minutes, told_the_time)

    fits = [
        step(f"fold {fold} seed {seed}", minutes, "fit", "--fold", fold, "--seed", seed)
        for seed in tune.SEEDS
        for fold in data.folds()
    ]
    combine = step("combine", 3, "combine", told_the_time=False)
    return [step("prepare", 5, "prepare"), *fits, combine]


def end_cleanly() -> None:
    """Turn a request to end into an exception, so that the lock is given back on the way out."""
    wanted = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)

    def leave(number: int, frame: object) -> None:
        for one in wanted:
            signal.signal(one, signal.SIG_IGN)
        raise SystemExit(128 + number)

    for one in wanted:
        signal.signal(one, leave)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", required=True, help="the script that lends the lock")
    parser.add_argument("--who", required=True, help="the name to ask for the lock with")
    parser.add_argument("--fit-minutes", type=float, default=44, help="the most a fit should take")
    parser.add_argument("--ready", help="a command that says whether the machine is free enough")
    args = parser.parse_args()
    end_cleanly()
    try:
        with alone(NOTES):
            steps, ready = tuning_steps(args.fit_minutes), [args.ready] if args.ready else []
            run(steps, [args.lock], args.who, Limits(), NOTES, ready)
    except Stopped as error:
        say(f"stopped: {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
