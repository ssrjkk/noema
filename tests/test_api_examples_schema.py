"""Doc code blocks are copy-pasteable, so their payloads are pinned to the app's schema.

`docs/api-examples.md`, `docs/usage-guide.md` and both READMEs show curl bodies, and
`docs/api-examples.md` reads a field out of an httpx response. A body that 422s, a field the
model never declares, or a `.json()["key"]` path the response does not have is a broken example
rather than a style problem, and none of it shows up until someone pastes it. The OpenAPI
document rendered by the running app is the authority, in both directions. `POST /experiments`
reads the raw body so it has no request schema; its examples are checked against
`parse_experiment` instead.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from noema.api.server import app
from noema.experiments.runner import parse_experiment

ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = sorted(ROOT.glob("*.md")) + sorted(ROOT.glob("docs/**/*.md"))
SPEC_METHODS = {"get", "post", "put", "delete", "patch"}

BLOCK = re.compile(r"```(\w*)[ \t]*\n(.*?)\n```", re.S)
CURL_STATEMENT = re.compile(r"(?=curl\s)")
URL = re.compile(r"(?:localhost:8000|\$\{?BASE_URL\}?)(/[^\s'\"]*)")
EXPLICIT_METHOD = re.compile(r"-X\s+(GET|POST|PUT|DELETE|PATCH)\b", re.I)
DATA_FLAG = re.compile(
    r"""(?:-d|--data(?:-raw)?|--data-binary)\s+("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')""",
    re.S,
)
CODE_TOKEN = re.compile(
    r"""\.(?P<verb>get|post|put|delete|patch)\(\s*["'](?P<path>/[^"']*)["']"""
    r"""|\.json\(\)\s*\[\s*(?P<q>["'])(?P<field>[A-Za-z_]\w*)(?P=q)\s*\]""",
    re.I,
)
EXPERIMENTS_PATH = re.compile(r"(^|/)experiments$")
CURL_LANGUAGES = {"", "bash", "sh", "shell", "console", "text", "http"}
CODE_LANGUAGES = {"python", "py", "javascript", "js", "typescript", "ts"}


def _canonical(path: str) -> str:
    return "/".join(
        "{}" if segment.startswith(("{", "{{", "<")) else segment
        for segment in path.strip("/").split("/")
    )


def _blocks(doc: Path) -> list[tuple[str, str]]:
    text = doc.read_text(encoding="utf-8")
    fences = text.count("```")
    assert fences % 2 == 0, f"{doc.relative_to(ROOT)}: {fences} fence markers, an unclosed block"
    return [(lang, body) for lang, body in BLOCK.findall(text)]


@cache
def _schema() -> dict:
    return TestClient(app).get("/openapi.json").json()


@cache
def _operations() -> dict[tuple[str, str], dict]:
    return {
        (method.upper(), _canonical(path)): op
        for path, item in _schema()["paths"].items()
        for method, op in item.items()
        if method in SPEC_METHODS
    }


def _resolved(node: object) -> dict | None:
    """The model a schema node points at, when it declares object properties."""
    if isinstance(node, dict) and "$ref" in node:
        node = _schema()["components"]["schemas"].get(node["$ref"].split("/")[-1])
    if isinstance(node, dict) and node.get("properties"):
        return node
    return None


def _request_model(op: dict) -> dict | None:
    content = op.get("requestBody", {}).get("content", {})
    return _resolved(content.get("application/json", {}).get("schema"))


def _response_model(op: dict) -> dict | None:
    content = op.get("responses", {}).get("200", {}).get("content", {})
    return _resolved(content.get("application/json", {}).get("schema"))


def _payload(raw: str) -> dict | None:
    body = raw[1:-1]
    try:
        data = json.loads(body)
    except ValueError:
        try:
            data = yaml.safe_load(body)
        except yaml.YAMLError:
            return None
    return data if isinstance(data, dict) else None


def _curl_calls(doc: Path) -> list[tuple[str, str, dict]]:
    """Every ``(METHOD, path, body)`` triple a curl example in ``doc`` posts."""
    calls: list[tuple[str, str, dict]] = []
    for lang, code in _blocks(doc):
        if lang not in CURL_LANGUAGES:
            continue
        for statement in CURL_STATEMENT.split(code.replace("\\\n", " ")):
            if not statement.lstrip().startswith("curl"):
                continue
            url = URL.search(statement)
            flag = DATA_FLAG.search(statement)
            if not url or not flag:
                continue
            payload = _payload(flag.group(1))
            if payload is None:
                continue
            verb = EXPLICIT_METHOD.search(statement)
            method = verb.group(1) if verb else "post"
            calls.append((method.upper(), _canonical(url.group(1)), payload))
    return calls


def _check_keys(where: str, payload: dict, model: dict, findings: list[str]) -> None:
    props = model["properties"]
    unknown = sorted(key for key in payload if key not in props)
    missing = sorted(set(model.get("required", [])) - set(payload))
    if unknown:
        findings.append(f"{where} posts {unknown}, which its request model does not declare")
    if missing:
        findings.append(f"{where} omits the required fields {missing}")
    for key, value in payload.items():
        nested = _resolved((props.get(key) or {}).get("items"))
        if nested and isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict):
                    _check_keys(f"{where}.{key}[]", entry, nested, findings)


def test_curl_bodies_match_their_request_models() -> None:
    findings: list[str] = []
    for doc in DOC_FILES:
        stem = str(doc.relative_to(ROOT))
        for verb, path, payload in _curl_calls(doc):
            where = f"{stem}: {verb} /{path}"
            op = _operations().get((verb, path))
            if op is None:
                findings.append(f"{where} is not mounted")
                continue
            model = _request_model(op)
            if model is not None:
                _check_keys(where, payload, model, findings)
    assert not findings, "unrunnable curl bodies:\n" + "\n".join(findings)


def test_experiment_example_bodies_parse() -> None:
    findings: list[str] = []
    for doc in DOC_FILES:
        stem = str(doc.relative_to(ROOT))
        for verb, path, payload in _curl_calls(doc):
            if not EXPERIMENTS_PATH.search(path):
                continue
            try:
                parse_experiment(json.dumps(payload))
            except ValueError as exc:
                findings.append(f"{stem}: {verb} /{path} body -> {exc}")
    assert not findings, "doc experiment configs the runner rejects:\n" + "\n".join(findings)


def test_documented_response_fields_exist() -> None:
    findings: list[str] = []
    for doc in DOC_FILES:
        stem = str(doc.relative_to(ROOT))
        for lang, code in _blocks(doc):
            if lang not in CODE_LANGUAGES:
                continue
            current: tuple[str, str] | None = None
            for token in CODE_TOKEN.finditer(code):
                if token.group("verb"):
                    current = (token.group("verb").upper(), _canonical(token.group("path")))
                    continue
                if current is None:
                    continue
                verb, path = current
                where = f"{stem}: {verb} /{path}"
                op = _operations().get((verb, path))
                if op is None:
                    findings.append(f"{where} is not mounted")
                    continue
                model = _response_model(op)
                if model is None:
                    continue
                field = token.group("field")
                if field not in model["properties"]:
                    findings.append(f"{where} never answers with a top-level {field!r}")
    assert not findings, "doc response accesses name fields the app does not return:\n" + "\n".join(
        findings
    )
