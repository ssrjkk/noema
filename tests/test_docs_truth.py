"""The same tree statistics are retyped in the READMEs and on the storefront.

They drift the moment a module lands, and a stale number on a public page reads
as a fabricated one. The tree is the only source, so every published sentence is
matched against a fresh count of it.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "noema"

SUPERSEDED = (43463, 36815)


def _measure() -> dict[str, int]:
    files = sorted(SRC.rglob("*.py"))
    total = 0
    code = 0
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            total += 1
            stripped = line.strip()
            if stripped and not stripped.startswith("#"):
                code += 1
    modules = sum(1 for path in files if path.name != "__init__.py")
    return {
        "files": len(files),
        "modules": modules,
        "inits": len(files) - modules,
        "lines": total,
        "code": code,
    }


def _phrases(stats: dict[str, int]) -> dict[str, list[str]]:
    """The exact sentences that publish each count, in the page's own language."""
    m = stats
    grouped = lambda key: f"{m[key]:,}"  # noqa: E731
    spaced = lambda key: f"{m[key]:,}".replace(",", " ")  # noqa: E731
    return {
        "README.md": [
            rf"{m['files']} Python files under `noema/` \({m['modules']} modules \+ {m['inits']} package",
            rf"{grouped('lines')} lines, {grouped('code')} of them code",
        ],
        "README.ru.md": [
            rf"{m['files']} Python-файлов.*\({m['modules']} моду",
            rf"{spaced('lines')} всего, {spaced('code')} — код",
        ],
        "docs/index.html": [
            rf"{m['modules']} modules · {grouped('lines')} LOC",
            rf"{m['modules']} · {grouped('lines')} LOC",
        ],
    }


def test_published_statistics_match_the_tree() -> None:
    phrases = _phrases(_measure())
    for page, expected in phrases.items():
        text = (ROOT / page).read_text(encoding="utf-8")
        for pattern in expected:
            assert re.search(pattern, text), f"{page} is missing the measured claim /{pattern}/"


def test_superseded_statistics_are_gone() -> None:
    """An old count left in one of these pages is a second, contradictory claim."""
    for page in _phrases(_measure()):
        text = (ROOT / page).read_text(encoding="utf-8")
        for value in SUPERSEDED:
            for spelling in (re.escape(f"{value:,}"), re.escape(f"{value:,}".replace(",", " "))):
                assert not re.search(rf"(?<!\d){spelling}(?!\d)", text), (
                    f"{page} still publishes {value:,}"
                )
