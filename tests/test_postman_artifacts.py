"""The shipped Postman/OpenAPI artifacts are promises too, so they are pinned to the app.

`deploy/postman/` is hand-maintained: a vendored OpenAPI document and a collection nobody
regenerates. Those drift silently — a router lands and stays absent from the artifact a release
later. Both files are compared against the OpenAPI schema the app renders, in both directions,
together with the version the vendored document declares.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

import noema

ROOT = Path(__file__).resolve().parents[1]
POSTMAN = ROOT / "deploy" / "postman"
SPEC_METHODS = {"get", "post", "put", "delete", "patch"}
V1_PREFIX = "/api/v1/"


def _ops(pairs: list[tuple[str, str]]) -> set[str]:
    return {f"{method.upper()} {_canonical(path)}" for method, path in pairs}


def _canonical(path: str) -> str:
    return "/".join(
        "{}" if segment.startswith(("{", "{{", "<")) else segment
        for segment in path.strip("/").split("/")
    )


def _live_root_ops() -> set[str]:
    from noema.api.server import app

    schema = TestClient(app).get("/openapi.json").json()
    return _ops(
        (method, path)
        for path, ops in schema["paths"].items()
        if not path.startswith(V1_PREFIX)
        for method in ops
        if method in SPEC_METHODS
    )


def _spec_ops(document: dict) -> set[str]:
    return _ops(
        (method, path)
        for path, ops in document["paths"].items()
        for method in ops
        if method in SPEC_METHODS
    )


def test_vendored_openapi_matches_the_app() -> None:
    document = yaml.safe_load((POSTMAN / "noema-openapi.yaml").read_text(encoding="utf-8"))
    vendored, live = _spec_ops(document), _live_root_ops()
    phantom = sorted(vendored - live)
    missing = sorted(live - vendored)
    assert not phantom, f"noema-openapi.yaml documents unmounted operations: {phantom}"
    assert not missing, f"noema-openapi.yaml is missing operations: {missing}"


def test_postman_collection_matches_the_app() -> None:
    collection = json.loads((POSTMAN / "Noema.postman_collection.json").read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []

    def walk(items: list[dict]) -> None:
        for entry in items:
            if "item" in entry:
                walk(entry["item"])
            elif "request" in entry:
                request = entry["request"]
                pairs.append((request["method"], "/" + "/".join(request["url"]["path"])))

    walk(collection["item"])
    documented, live = _ops(pairs), _live_root_ops()
    phantom = sorted(documented - live)
    missing = sorted(live - documented)
    assert not phantom, f"collection calls unmounted operations: {phantom}"
    assert not missing, f"collection is missing operations: {missing}"


def test_vendored_openapi_declares_the_current_version() -> None:
    document = yaml.safe_load((POSTMAN / "noema-openapi.yaml").read_text(encoding="utf-8"))
    declared = document["info"]["version"]
    assert declared == noema.__version__, (
        f"noema-openapi.yaml declares {declared}, the app declares {noema.__version__}"
    )
