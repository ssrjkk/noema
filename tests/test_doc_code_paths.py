"""Docs point at files as if the reader could open them, so the files have to exist.

A sentence like "the central orchestrator at `noema/core/noema.py`" survives a refactor for as long
as nobody checks it — the reader just concludes the docs are decoration. Every tree-relative path a
page cites is resolved against the working tree; the changelog is excluded because it describes the
tree of the release it documents.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOTS = ("noema", "tests", "scripts", "deploy", "docs", ".github", ".husky", "experiments")
PATTERN = re.compile(
    rf"(?<![\w./-])(?:{'|'.join(map(re.escape, ROOTS))})/[A-Za-z0-9_./-]*[A-Za-z0-9_-]"
    r"(?::[0-9]+(?:,[0-9]+)*)?"
)
LINE_SUFFIX = re.compile(r":(\d+(?:,\d+)*)$")
SKIP_PAGES = {"changelog.md"}


@cache
def _resolve(target: str) -> Path | None:
    for candidate in (target, f"noema/{target}"):
        path = ROOT / candidate
        if path.exists():
            return path
    return None


def _citations() -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for page in sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").rglob("*.md")):
        if page.name in SKIP_PAGES:
            continue
        text = page.read_text(encoding="utf-8", errors="replace")
        for target in PATTERN.findall(text):
            if "*" in target or "?" in target or target.endswith(("/", ".", "-")):
                continue
            pairs.append((target, str(page.relative_to(ROOT))))
    return pairs


def test_every_cited_repo_path_exists() -> None:
    broken = sorted(
        {
            f"{target.split(':')[0]} (cited in {page})"
            for target, page in _citations()
            if _resolve(LINE_SUFFIX.sub("", target)) is None
        }
    )
    assert not broken, "docs reference paths that are not in the tree: " + ", ".join(broken)


def test_cited_line_numbers_are_in_range() -> None:
    """A `file.py:412` pointer survives a refactor only while the file is that long."""
    stale = []
    for target, page in _citations():
        match = LINE_SUFFIX.search(target)
        if not match:
            continue
        path = _resolve(target[: match.start()])
        if path is None:
            continue  # reported by the path test
        length = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
        for number in (int(n) for n in match.group(1).split(",")):
            if not 1 <= number <= length:
                stale.append(f"{target} (cited in {page}; file is {length} lines)")
    assert not stale, "docs point past the end of the cited files: " + ", ".join(sorted(set(stale)))
