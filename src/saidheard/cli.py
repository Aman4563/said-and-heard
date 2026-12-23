"""Command line entry point."""

import argparse
import sys

from saidheard import data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="saidheard", description="Said and Heard.")
    commands = parser.add_subparsers(required=True, metavar="command")
    command = commands.add_parser("data", help="download the graded answers and rebuild the split")
    command.set_defaults(run=show_data)
    run = parser.parse_args(argv).run
    try:
        run()
    except (data.DataError, data.LockedError) as error:
        print(f"saidheard: {error}", file=sys.stderr)
        return 1
    return 0


def show_data() -> None:
    """Counts only: no answer and no grade, on either side."""
    data.fetch()
    counts = data.build()
    print(f"{data.lock().dataset} at {data.lock().revision}")
    for side, title in (("dev", "Development"), ("locked", "Locked")):
        ids = data.question_ids(side)
        total = sum(counts[name] for name in ids)
        ranked = sum(data.lock().questions[name].ranked for name in ids)
        print(f"\n{title}: {len(ids)} questions, {total:,} answers, {ranked} ranked")
        for name in ids:
            question = data.lock().questions[name]
            fold = f"fold {question.fold}" if question.fold else ""
            note = "" if question.ranked else "not ranked"
            print(f"  {name:24} {counts[name]:>4}  {fold:6}  {note}".rstrip())
    print(f"\nLeft out: {', '.join(data.question_ids('left-out'))}")


if __name__ == "__main__":
    sys.exit(main())
