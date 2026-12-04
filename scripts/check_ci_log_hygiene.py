"""Fail a run whose logs contain an upload rejection that its step ignored.

Codecov uploads in this repository printed ``Token required - not valid tokenless
upload`` in all six matrix jobs while every step stayed green, because the action
ran with ``fail_ci_if_error: false``. The check list cannot see that, so this
script reads the finished job logs of a run and fails when a rejected upload is
hidden inside them.

Usage::

    python scripts/check_ci_log_hygiene.py <run-logs.zip | extracted-dir>

Exit code is 1 when a marker is found or when no log text could be read at all (an
empty scan proves nothing), 0 otherwise.
"""

from __future__ import annotations

import pathlib
import sys
import zipfile

# Verbatim tail of the Codecov CLI line: the step printed this and exited 0.
MARKERS = ("Token required - not valid tokenless upload",)


def log_texts(target: pathlib.Path) -> list[tuple[str, str]]:
    """Every readable log inside ``target``, as ``(source name, text)`` pairs."""
    if target.is_dir():
        return [
            (str(path.relative_to(target)), path.read_text(encoding="utf-8", errors="replace"))
            for path in sorted(target.rglob("*"))
            if path.is_file()
        ]
    with zipfile.ZipFile(target) as archive:
        return [
            (name, archive.read(name).decode("utf-8", "replace"))
            for name in sorted(archive.namelist())
            if not name.endswith("/")
        ]


def find_ignored_failures(texts: list[tuple[str, str]]) -> list[str]:
    """Return ``"<log>: <marker>"`` for every rejected upload found in ``texts``."""
    return [f"{name}: {marker}" for name, text in texts for marker in MARKERS if marker in text]


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    target = pathlib.Path(argv[1])
    if not target.exists():
        print(f"FAIL  {target} does not exist")
        return 1
    texts = log_texts(target)
    if not texts:
        print(f"FAIL  {target} held no log files, so nothing was checked")
        return 1
    failures = find_ignored_failures(texts)
    if failures:
        print(f"FAIL  {len(failures)} ignored upload failure(s) across {len(texts)} log file(s):")
        for failure in failures:
            print(f"  {failure}")
        print(
            "A step reported success while the service rejected its payload. Drop the dead "
            "uploader or give it real credentials; do not silence it a third time."
        )
        return 1
    print(f"OK  {len(texts)} log file(s) scanned, no ignored upload failures")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
