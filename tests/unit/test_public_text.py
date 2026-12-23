"""Checks on text that anyone can read in the repository."""

import re
import subprocess
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[2]
# An empty suffix covers LICENSE, dotfiles and Git hooks. JSON is data, not prose.
SUFFIXES = {"", ".md", ".txt", ".py", ".js", ".mjs", ".ts", ".tsx", ".html", ".css"}
SUFFIXES |= {".yml", ".yaml", ".toml"}
# Test inputs and recorded third-party or model text, which we don't edit.
EXEMPT = ("tests/fixtures", "web/public/data")
# Spaces are matched as \s+ so that a phrase wrapped over two lines is still found.
OVERCLAIM = re.compile(
    r"\b(state[-\s]+of[-\s]+the[-\s]+art|world'?s\s+(first|best)"
    r"|(first|best|only)\s+(open[-\s]+source\s+)?(\w+\s+)?(tool|scorer|marker|coach|project)"
    r"|(?P<promise>guarantee(s|d|ing)?))\b",
    re.IGNORECASE,
)
NEGATED = re.compile(
    r"(\b(not|no|never|without|cannot)|n['\u2019]t)(\s+(a|any|be|been|give|make|offer)){0,2}\s+$",
    re.IGNORECASE,
)
INTERNAL_REFERENCE = re.compile(
    r"\b(milestones?|rulings?)\b|\b(tasks?|gates?)[-_\s]*#?\s*\d+|\bdocs/(sdd|plans|research)\b"
    r"|/Users/\w",
    re.IGNORECASE,
)
# Digits may follow a name, as in "Qwen3.5" or "gemma4:e4b". Letters may not.
BRAND = re.compile(
    r"(?<![a-z])(GPT|ChatGPT|OpenAI|Claude|Anthropic|Gemini|Gemma|Grok|xAI|Llama|Mistral|Qwen"
    r"|DeepSeek)(?![a-z])",
    re.IGNORECASE,
)


def is_checked(name: str) -> bool:
    """Whether the prose checks read this file, given its path from the repository root."""
    path = PurePosixPath(name)
    return path.suffix in SUFFIXES and not any(path.is_relative_to(folder) for folder in EXEMPT)


def public_files() -> list[Path]:
    """Tracked files, plus new ones that aren't ignored, so a mistake shows before the commit."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        check=True,
        timeout=60,
    ).stdout.decode()
    paths = [ROOT / name for name in listed.split("\0") if name and is_checked(name)]
    return [path for path in paths if path != Path(__file__).resolve() and path.is_file()]


def overclaims(text: str) -> list[re.Match[str]]:
    """Claims that are too strong. "Not guaranteed" and the like are honest, so they pass."""
    return [
        match
        for match in OVERCLAIM.finditer(text)
        if not (match["promise"] and NEGATED.search(text, 0, match.start()))
    ]


def internal_references(text: str) -> list[re.Match[str]]:
    return list(INTERNAL_REFERENCE.finditer(text))


def problems(find: Callable[[str], list[re.Match[str]]]) -> list[str]:
    found = []
    for path in public_files():
        text = path.read_text(encoding="utf-8")
        for match in find(text):
            line = text.count("\n", 0, match.start()) + 1
            found.append(f"{path.relative_to(ROOT)}:{line}: {match.group()!r}")
    return found


def report(found: list[str]) -> str:
    folders = ", ".join(EXEMPT)
    return "\n".join(["Reword these. Not checked: " + folders + " and this test file.", *found])


def is_prose(paragraph: str) -> bool:
    """False for a quote, and for a paragraph with nothing in it but badges or other images."""
    if paragraph.lstrip().startswith(">"):
        return False
    text = re.sub(r"!\[[^\]]*\](\([^)]*\)|\[[^\]]*\])|<[^>]*>", "", paragraph)
    text = re.sub(r"\[\s*\](\([^)]*\)|\[[^\]]*\])", "", text)
    return re.search(r"\w", text) is not None


def headline(readme: str) -> str:
    """The level 1 to 3 headings, in Markdown or HTML, and the first paragraph of prose."""
    flags = re.MULTILINE | re.DOTALL | re.IGNORECASE
    text = re.sub(r"<!--.*?-->", "", readme, flags=flags)
    text = re.sub(r"^ {0,3}(```|~~~).*?^ {0,3}\1[`~]*[ \t]*$", "", text, flags=flags)
    html = r"<h([1-6])\b[^>]*>(.*?)</h\1\s*>"
    headings = [m[2].strip() for m in re.finditer(html, text, flags) if int(m[1]) <= 3]
    paragraphs: list[str] = []
    current: list[str] = []
    for line in [*re.sub(html, "\n\n", text, flags=flags).splitlines(), ""]:
        hashes = re.match(r" {0,3}(#{1,6})(\s|$)", line)
        underline = re.fullmatch(r" {0,3}(=+|-+)\s*", line)
        if underline and current and not current[0].lstrip().startswith(">"):
            headings.append("\n".join(current))
            current = []
        elif hashes or underline or not line.strip():
            paragraphs.append("\n".join(current))
            current = []
            if hashes and len(hashes[1]) <= 3:
                headings.append(line.strip())
        else:
            current.append(line)
    assert headings, "the README has no heading"
    return "\n".join([*headings, next(filter(is_prose, paragraphs), "")])


def test_files_are_found() -> None:
    files = public_files()
    assert ROOT / "README.md" in files
    assert ROOT / ".github/workflows/ci.yml" in files
    assert ROOT / "LICENSE" in files
    assert Path(__file__).resolve() not in files


def test_headline_has_no_brand() -> None:
    assert BRAND.findall(headline((ROOT / "README.md").read_text(encoding="utf-8"))) == []


def test_no_overclaims() -> None:
    found = problems(overclaims)
    assert not found, report(found)


def test_no_internal_references() -> None:
    found = problems(internal_references)
    assert not found, report(found)


def test_headline_is_headings_and_first_paragraph() -> None:
    readme = "# One\n\nFirst\nparagraph.\n\nSecond.\n\n## Two\n\n### Three\n\n#### Four\n"
    assert headline(readme) == "# One\n## Two\n### Three\nFirst\nparagraph."


@pytest.mark.parametrize("text", ["Qwen3.5 wins", "a GPT-5 scorer", "gemma4:e4b", "by xAI"])
def test_brand_pattern(text: str) -> None:
    assert BRAND.search(text)


@pytest.mark.parametrize("text", ["Maxair", "llamas", "the claudette"])
def test_brand_pattern_ignores_other_words(text: str) -> None:
    assert not BRAND.search(text)


@pytest.mark.parametrize(
    "text",
    [
        "State-of-the-art",
        "state of the\nart",
        "the world's best",
        "the first open-source answer scorer",
        "best coach",
        "Guaranteed",
        "it guarantees savings",
        "not only guaranteed",
        "the best marking tool",
    ],
)
def test_overclaim_pattern(text: str) -> None:
    assert overclaims(text)


@pytest.mark.parametrize(
    "text",
    [
        "not guaranteed",
        "savings are not\nguaranteed",
        "this isn't a guarantee",
        "no guarantees",
        "the best simple rule",
        "the first month",
    ],
)
def test_overclaim_pattern_ignores_honest_text(text: str) -> None:
    assert not overclaims(text)


@pytest.mark.parametrize(
    "text",
    [
        "Task 3 adds it",
        "Tasks 3-4",
        "Tasks 3\u20134",
        "task-3",
        "task_3",
        "task #3",
        "see the ruling",
        "Rulings",
        "Milestone two",
        "milestones",
        "docs/sdd/notes.md",
        "docs/research/notes.md",
        "Gate 1 passed",
        "/Users/someone/file",
    ],
)
def test_internal_reference_pattern(text: str) -> None:
    assert internal_references(text)


@pytest.mark.parametrize("text", ["each task has tests", "1,140 tasks", "scheduling"])
def test_internal_reference_pattern_ignores_plain_words(text: str) -> None:
    assert not internal_references(text)


@pytest.mark.parametrize(
    "name",
    ["a.yaml", "a.toml", "web/a.tsx", "a.js", "a.txt", "LICENSE", ".githooks/pre-commit", "a.md"],
)
def test_text_files_are_checked(name: str) -> None:
    assert is_checked(name)


@pytest.mark.parametrize(
    "name", ["a.json", "a.png", "uv.lock", "tests/fixtures/a.md", "web/public/data/a.txt"]
)
def test_other_files_are_not_checked(name: str) -> None:
    assert not is_checked(name)


def test_failure_message_names_the_exempt_folders() -> None:
    assert "tests/fixtures" in report(["a.md:1: 'x'"])
    assert "web/public/data" in report(["a.md:1: 'x'"])


@pytest.mark.parametrize(
    ("readme", "expected"),
    [
        ('<h1 align="center">\nOne\n</h1>\n\nText.', ["One", "Text."]),
        ("One\n===\n\nText.\n\nTwo\n---\n\nMore.", ["One", "Two", "Text."]),
        ("# One\nText.\n\n   ## Two\n", ["One", "Two", "Text."]),
        ("# One\n\n[![CI](b.svg)](u) ![x](y)\n\n> Quote.\n\nText.", ["One", "Text."]),
        ('# One\n\n<p><a href="u"><img src="b.svg"></a></p>\n\n<p>Text.</p>', ["One", "Text."]),
        ("# One\n\n```\n# comment\n```\n\nText.\n\nMore.", ["One", "Text."]),
    ],
)
def test_headline_forms(readme: str, expected: list[str]) -> None:
    found = headline(readme)
    assert all(part in found for part in expected)
    assert not any(part in found for part in ["More.", "Quote.", "comment", "b.svg"])
