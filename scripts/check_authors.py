#!/usr/bin/env python3
"""Fail unless every commit carries the repository owner's identity.

Usage: python3 scripts/check_authors.py [git-log revision arguments, default HEAD]

Exit 0 when every author and co-author has the owner's name and email, and every committer is the
owner or ``GitHub <noreply@github.com>`` (merges made on the website). Exit 1 with one line per
problem otherwise. Exit 2 if ``git log`` fails or finds no commits: the check fails closed.
Standard library only.
"""

from __future__ import annotations

import re
import subprocess
import sys

OWNER_EMAILS = frozenset(
    {"amanyadavmhow2@gmail.com", "141989801+aman4563@users.noreply.github.com"}
)
# The account name, and the profile name that GitHub writes on merges made on the website.
OWNER_NAMES = frozenset({"Aman4563", "Aman Yadav"})
WEB_NAME, WEB_EMAIL = "GitHub", "noreply@github.com"
CO_AUTHOR = re.compile(r"^\s*co-authored-by:(.*)$", re.IGNORECASE | re.MULTILINE)
PERSON = re.compile(r"\s*([^<>]*?)\s*<([^<>]*)>\s*")
FORMAT = "%H%x1f%an%x1f%ae%x1f%cn%x1f%ce%x1f%B%x1e"
TIMEOUT_S = 120


def problems(log: str) -> list[str]:
    """One line per identity problem in ``git log --format=FORMAT`` output."""
    found: list[str] = []
    for record in log.split("\x1e"):
        if not record.strip():
            continue
        fields = record.lstrip("\n").split("\x1f")
        if len(fields) != 6:
            raise ValueError("unparseable git log record")
        sha, author_name, author, committer_name, committer, message = fields
        short = sha[:12]
        if author.lower() not in OWNER_EMAILS:
            found.append(f"{short}: author email {author!r} is not the owner's")
        if author_name not in OWNER_NAMES:
            found.append(f"{short}: author name {author_name!r} is not the owner's")
        web = committer.lower() == WEB_EMAIL
        if not web and committer.lower() not in OWNER_EMAILS:
            found.append(f"{short}: committer email {committer!r} is not the owner's")
        elif committer_name not in ({WEB_NAME} if web else OWNER_NAMES):
            found.append(f"{short}: committer name {committer_name!r} doesn't fit its email")
        for trailer in CO_AUTHOR.findall(message):
            person = PERSON.fullmatch(trailer)
            if (
                person is None
                or person[1] not in OWNER_NAMES
                or person[2].lower() not in OWNER_EMAILS
            ):
                found.append(f"{short}: co-author {trailer.strip()!r} is not the owner")
    return found


def main(argv: list[str]) -> int:
    try:
        log = subprocess.run(
            ["git", "log", f"--format={FORMAT}", *(argv or ["HEAD"]), "--"],
            capture_output=True,
            check=True,
            timeout=TIMEOUT_S,
        ).stdout.decode("utf-8", "replace")
        if not log.strip():
            raise ValueError("git log found no commits")
        found = problems(log)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        print(f"check-authors: {exc}", file=sys.stderr)
        return 2
    for line in found:
        print(line)
    print(f"check-authors: {log.count(chr(0x1E))} commits, {len(found)} problems", file=sys.stderr)
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
