"""The runner, with a made-up lock and steps that fail on purpose."""

import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from saidheard import data, tune

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/run_fits.py"
SPEC = importlib.util.spec_from_file_location("run_fits", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
runner: Any = importlib.util.module_from_spec(SPEC)
sys.modules["run_fits"] = runner
SPEC.loader.exec_module(runner)

SHORT = 1 / 60
"""One second, in minutes."""


class Lock:
    """A lock script that writes down who asks for what. It can be told to fail."""

    def __init__(self, folder: Path) -> None:
        self.log, self.trouble = folder / "lock.log", folder / "trouble"
        self.path = folder / "lock.sh"
        self.path.write_text(
            f'#!/bin/sh\necho "$1 $2" >> "{self.log}"\n'
            f'[ "$1" = acquire ] && rm "{self.trouble}" 2>/dev/null && exit 1\nexit 0\n'
        )
        self.path.chmod(0o755)

    def asked(self) -> list[str]:
        return self.log.read_text().splitlines() if self.log.exists() else []


@pytest.fixture
def lock(tmp_path: Path) -> Lock:
    return Lock(tmp_path)


def step(folder: Path, name: str, code: str, minutes: float = 0, **more: Any) -> Any:
    """A step that runs some Python. It is done once the file with its name says "right"."""
    file = folder / name
    check = f"import pathlib, sys; sys.exit(pathlib.Path({str(file)!r}).read_text() != 'right')"
    begin = f"import os, pathlib, sys, time; file = pathlib.Path({str(file)!r}); "
    command = (sys.executable, "-c", begin + code)
    return runner.Step(name, command, (sys.executable, "-c", check), minutes, **more)


def run(folder: Path, lock: Lock, *steps: Any, ready: Any = (), **limits: float) -> None:
    allowed = {"turn": 30 * SHORT, "spare": 0, "pause": 0, "disk": 0, "look": 0.05, **limits}
    notes = folder / "run.json"
    with runner.alone(notes):
        runner.run(steps, [str(lock.path)], "me", runner.Limits(**allowed), notes, ready)


GOOD = "file.write_text('right')"
ONE_TURN = ["acquire me", "release me"]


def test_good_steps_run_once_and_in_order(tmp_path: Path, lock: Lock) -> None:
    more = f"assert (file.parent / 'one').exists(); {GOOD}"
    steps = [step(tmp_path, "one", GOOD), step(tmp_path, "two", more)]
    run(tmp_path, lock, *steps)
    assert lock.asked() == ONE_TURN
    run(tmp_path, lock, *steps)
    assert lock.asked() == ONE_TURN


@pytest.mark.parametrize(
    ("code", "message"),
    [
        ("sys.exit(1)", "ended with code 1"),
        ("raise ValueError('expected sequence of length 3')", "ended with code 1"),
        ("os.kill(os.getpid(), 9)", "ended with code -9"),
        ("pass", "it is not done"),
        ("file.write_text('')", "it is not done"),
        ("file.write_text('rig')", "it is not done"),
        ("file.write_text('the work of another step')", "it is not done"),
        ("sys.exit(3)", "gave up long before"),
        ("file.write_text('right'); sys.exit(1)", "ended with code 1"),
    ],
)
def test_a_step_that_fails_ends_the_run(
    tmp_path: Path, lock: Lock, code: str, message: str
) -> None:
    after = step(tmp_path, "after", GOOD)
    with pytest.raises(runner.Stopped, match=message):
        run(tmp_path, lock, step(tmp_path, "bad", code), after)
    assert lock.asked() == ONE_TURN
    assert not (tmp_path / "after").exists()


def test_a_crash_behind_a_quiet_exit_is_seen_by_the_real_check(tmp_path: Path, lock: Lock) -> None:
    """All 18 fits "end" at once and leave nothing. Not one of them may count."""
    steps = [one for one in runner.tuning_steps(1) if one.name.startswith("fold")]
    assert len(steps) == 18
    assert len({one.command for one in steps}) == 18
    quiet = [
        runner.Step(one.name, (sys.executable, "-c", ""), one.check, 0, told_the_time=False)
        for one in steps
    ]
    with pytest.raises(runner.Stopped, match="fold 1 seed 1 ended without an error, but"):
        run(tmp_path, lock, *quiet)
    assert lock.asked() == ONE_TURN


def gone(number: int) -> bool:
    try:
        os.kill(number, 0)
    except ProcessLookupError:
        return True
    return False


def test_a_step_that_takes_too_long_is_stopped(tmp_path: Path, lock: Lock) -> None:
    code = "(file.parent / 'number').write_text(str(os.getpid())); time.sleep(60)"
    begun = time.monotonic()
    with pytest.raises(runner.Stopped, match="did not end in time"):
        run(tmp_path, lock, step(tmp_path, "slow", code), turn=3 * SHORT, spare=SHORT)
    assert time.monotonic() - begun < 30
    assert gone(int((tmp_path / "number").read_text()))
    assert lock.asked() == ONE_TURN


def test_a_step_that_needs_too_much_memory_is_stopped(tmp_path: Path, lock: Lock) -> None:
    code = "much = b'x' * 400_000_000; time.sleep(60)"
    with pytest.raises(runner.Stopped, match=r"used 0\.[2-9] GB"):
        run(tmp_path, lock, step(tmp_path, "large", code), memory=0.2)
    assert lock.asked() == ONE_TURN


def test_a_step_that_ran_out_of_time_goes_on_in_the_next_turn(tmp_path: Path, lock: Lock) -> None:
    code = (
        "begun = file.parent / 'begun'; again = begun.exists(); begun.write_text(''); "
        "again and file.write_text('right'); again or time.sleep(2.5); sys.exit(0 if again else 3)"
    )
    run(tmp_path, lock, step(tmp_path, "long", code), turn=4 * SHORT)
    assert lock.asked() == ONE_TURN * 2


def test_a_step_waits_for_a_turn_with_enough_time(tmp_path: Path, lock: Lock) -> None:
    first = step(tmp_path, "first", f"time.sleep(2); {GOOD}")
    second = step(tmp_path, "second", GOOD, minutes=8 * SHORT)
    run(tmp_path, lock, first, second, turn=9 * SHORT)
    assert lock.asked() == ONE_TURN * 2
    with pytest.raises(runner.Stopped, match="more time than a turn has"):
        run(tmp_path, lock, step(tmp_path, "third", GOOD, minutes=10 * SHORT), turn=9 * SHORT)


def test_a_step_is_told_how_long_it_may_take(tmp_path: Path, lock: Lock) -> None:
    told = "assert 0.2 < float(sys.argv[sys.argv.index('--minutes') + 1]) <= 0.5; "
    run(tmp_path, lock, step(tmp_path, "told", told + GOOD))
    untold = "assert '--minutes' not in sys.argv; "
    run(tmp_path, lock, step(tmp_path, "untold", untold + GOOD, told_the_time=False))


def test_a_busy_lock_is_asked_again_and_a_broken_one_is_not(tmp_path: Path, lock: Lock) -> None:
    lock.trouble.touch()
    run(tmp_path, lock, step(tmp_path, "one", GOOD), quick=0)
    assert lock.asked() == ["acquire me", "acquire me", "release me"]
    lock.trouble.touch()
    with pytest.raises(runner.Stopped, match="lock script failed"):
        run(tmp_path, lock, step(tmp_path, "two", GOOD))
    assert not (tmp_path / "two").exists()


def machine(folder: Path, *busy_at: int) -> list[str]:
    """Says whether the machine is free enough. It is busy at the looks with these numbers."""
    code = (
        f"import pathlib, sys; file = pathlib.Path({str(folder / 'looks')!r}); "
        "look = int(file.read_text()) + 1 if file.exists() else 1; file.write_text(str(look)); "
        f"busy = look in {busy_at!r}; print('swap is full' if busy else ''); sys.exit(busy)"
    )
    return [sys.executable, "-c", code]


def test_a_busy_machine_is_waited_for_without_the_lock(
    tmp_path: Path, lock: Lock, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path, lock, step(tmp_path, "one", GOOD), ready=machine(tmp_path, 1, 2), poll=0)
    assert lock.asked() == ONE_TURN
    printed = capsys.readouterr().out
    assert printed.count("waiting for the machine: swap is full") == 2
    assert printed.index("waiting for the machine") < printed.index("has the lock")


def test_a_machine_that_got_busy_while_waiting_for_the_lock(tmp_path: Path, lock: Lock) -> None:
    """The lock goes back at once and nothing starts, until a later turn."""
    code = f"(file.parent / 'turns').write_text((file.parent / 'lock.log').read_text()); {GOOD}"
    run(tmp_path, lock, step(tmp_path, "one", code), ready=machine(tmp_path, 2), poll=0)
    assert lock.asked() == ONE_TURN * 2
    assert (tmp_path / "turns").read_text().splitlines() == [*ONE_TURN, "acquire me"]


def test_a_machine_that_stays_busy_ends_the_run(tmp_path: Path, lock: Lock) -> None:
    ready = machine(tmp_path, *range(1, 1000))
    with pytest.raises(runner.Stopped, match="stayed too busy: swap is full"):
        run(tmp_path, lock, step(tmp_path, "one", GOOD), ready=ready, poll=0, patience=SHORT)
    assert lock.asked() == []


def test_nothing_starts_on_a_full_disk(tmp_path: Path, lock: Lock) -> None:
    with pytest.raises(runner.Stopped, match="disk"):
        run(tmp_path, lock, step(tmp_path, "one", GOOD), disk=1e9)
    assert lock.asked() == []


def test_two_runs_at_once_are_refused(tmp_path: Path, lock: Lock) -> None:
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        (tmp_path / "run.json").write_text(f'{{"runner": {other.pid}}}')
        with pytest.raises(runner.Stopped, match="already"):
            run(tmp_path, lock, step(tmp_path, "one", GOOD))
    finally:
        other.kill()
        other.wait()
    assert lock.asked() == []
    # A run that was killed leaves its note behind, but no process.
    run(tmp_path, lock, step(tmp_path, "one", GOOD))
    assert lock.asked() == ONE_TURN
    assert not (tmp_path / "run.json").exists()


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_a_run_that_is_told_to_end_gives_the_lock_back(
    tmp_path: Path, lock: Lock, number: signal.Signals
) -> None:
    script = f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from pathlib import Path
from test_run_fits import Lock, run, runner, step
runner.end_cleanly()
folder = Path({str(tmp_path)!r})
code = "(file.parent / 'number').write_text(str(os.getpid())); time.sleep(60)"
run(folder, Lock(folder), step(folder, "slow", code), turn=1)
"""
    child = subprocess.Popen([sys.executable, "-c", script])
    file = tmp_path / "number"
    deadline = time.monotonic() + 60
    while not (file.exists() and file.read_text()) and time.monotonic() < deadline:
        time.sleep(0.05)
    child.send_signal(number)
    assert child.wait(30) == 128 + number
    assert gone(int(file.read_text()))
    assert lock.asked() == ONE_TURN


def test_the_steps_are_all_there() -> None:
    names = [one.name for one in runner.tuning_steps(20)]
    fits = [f"fold {fold} seed {seed}" for seed in tune.SEEDS for fold in data.folds()]
    assert names == ["prepare", *fits, "combine"]
