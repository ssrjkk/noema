"""An in-page anchor is only real if both renderers of the file agree on it.

GitHub reads these files, mkdocs publishes them, and the two slugify headings
differently: a heading like ``### think — generate a solution`` becomes
``#think--generate-a-solution`` on GitHub and ``#think-generate-a-solution`` in
the built docs. A table of contents can satisfy at most one of them, so a linked
heading must produce the same slug for both.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)
LINK = re.compile(r"\]\(([^)\s#]*)#([^)\s]+)\)")


def _strip_markup(text: str) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]*)\*\*", r"\1", text)
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)


def _github_slug(heading: str) -> str:
    text = re.sub(r"[^\w -]", "", _strip_markup(heading.strip().lower()), flags=re.UNICODE)
    return text.replace(" ", "-")


def _mkdocs_slug(heading: str) -> str:
    text = re.sub(r"[^\w\s-]", "", _strip_markup(heading.strip().lower()), flags=re.UNICODE)
    return re.sub(r"[\s_]+", "-", text).strip("-")


@cache
def _slugs(path: Path) -> tuple[frozenset[str], frozenset[str]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    return (
        frozenset(_github_slug(m.group(2)) for m in HEADING.finditer(text)),
        frozenset(_mkdocs_slug(m.group(2)) for m in HEADING.finditer(text)),
    )


def test_every_markdown_anchor_resolves_on_both_renderers() -> None:
    files = sorted({*ROOT.glob("*.md"), *ROOT.glob("docs/**/*.md")})
    broken: list[str] = []
    for path in files:
        rel = path.relative_to(ROOT)
        for match in LINK.finditer(path.read_text(encoding="utf-8", errors="replace")):
            target, anchor = match.group(1), match.group(2).lower()
            if target:
                linked = (path.parent / target).resolve()
                if not linked.is_file():
                    broken.append(f"{rel}: link to {target}#{anchor} — file does not exist")
                    continue
            else:
                linked = path
            github, mkdocs = _slugs(linked)
            if anchor not in github:
                broken.append(f"{rel}: #{anchor} is not a heading GitHub generates")
            if anchor not in mkdocs:
                broken.append(f"{rel}: #{anchor} is not a heading the mkdocs build generates")
    assert not broken, "broken documentation anchors:\n" + "\n".join(sorted(broken))
