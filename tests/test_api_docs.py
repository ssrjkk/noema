"""The documentation lists endpoints, and only the app decides which ones exist.

`docs/usage-guide.md`, `docs/api-examples.md` and both READMEs quote `METHOD /path` pairs and curl
examples. A pair the app does not mount is a 404 handed to a reader, and an operation nobody
documents looks like work that never shipped. Both directions are measured against the OpenAPI
schema the app renders, because `app.routes` still holds deferred include placeholders.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from fastapi.testclient import TestClient

from noema.api.server import app

ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = sorted(ROOT.glob("*.md")) + sorted(ROOT.glob("docs/**/*.md"))
METHODS = ("GET", "POST", "PUT", "DELETE", "PATCH")
DECLARED = re.compile(rf"\b({'|'.join(METHODS)})\b[^\n`]*`(/[^\s`|]+)`")
CURL = re.compile(r"curl[^\n]*?localhost:8000(/[^\s'\"\\#]+)")
CURL_METHOD = re.compile(r"-X\s+(" + "|".join(METHODS) + r")")
V1 = ("api", "v1")


def _segments(path: str) -> tuple[str, ...]:
    target = path.split("?", 1)[0].split("#", 1)[0]
    return tuple(
        "{}" if seg[0] in "{<" else seg for seg in target.strip("/").split("/") if seg.strip("/{<")
    )


@cache
def _operations() -> frozenset[tuple[str, tuple[str, ...]]]:
    schema = TestClient(app).get("/openapi.json").json()
    return frozenset(
        (method.upper(), _segments(path))
        for path, ops in schema["paths"].items()
        for method in ops
        if method in (m.lower() for m in METHODS)
    )


def _matches(documented: tuple[str, ...], mounted: tuple[str, ...]) -> bool:
    return len(documented) == len(mounted) and all(
        a == b or a == "{}" or b == "{}" for a, b in zip(documented, mounted, strict=True)
    )


def _references() -> list[tuple[str, str, str]]:
    refs: list[tuple[str, str, str]] = []
    for doc in DOC_FILES:
        text = doc.read_text(encoding="utf-8", errors="replace")
        for match in DECLARED.finditer(text):
            refs.append((match.group(1), match.group(2), str(doc.relative_to(ROOT))))
        for match in CURL.finditer(text):
            method = CURL_METHOD.search(match.group(0))
            refs.append(
                (method.group(1) if method else "GET", match.group(1), str(doc.relative_to(ROOT)))
            )
    return refs


def _strip_v1(segments: tuple[str, ...]) -> tuple[str, ...]:
    return segments[len(V1) :] if segments[: len(V1)] == V1 else segments


def test_documented_endpoints_exist() -> None:
    """A mirrored path is only documented when the mirror really exists."""
    operations = _operations()
    phantom = sorted(
        {
            f"{doc}: {method} {path}"
            for method, path, doc in _references()
            if not any(m == method and _matches(_segments(path), segs) for m, segs in operations)
        }
    )
    message = "documentation offers endpoints the app does not mount:" + "".join(
        "\n  " + entry for entry in phantom
    )
    assert not phantom, message


def test_every_mounted_operation_is_documented() -> None:
    referenced = [(method, _strip_v1(_segments(path))) for method, path, _ in _references()]
    mounted = {(method, _strip_v1(segs)) for method, segs in _operations()}
    missing = sorted(
        f"{method} /{'/'.join(segs)}"
        for method, segs in mounted
        if not any(m == method and _matches(docs, segs) for m, docs in referenced)
    )
    assert not missing, "mounted operations no document mentions: " + ", ".join(missing)
