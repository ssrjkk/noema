"""No weak-hash call in the package may assume a non-FIPS interpreter.

``hashlib.md5()`` raises ``ValueError`` on a FIPS-enabled build, so a content fingerprint
that omits ``usedforsecurity=False`` turns a legitimate dedup key into a crash for anyone
running noema under FIPS. The keyword is also the only machine-checkable place where "this
digest is a fingerprint, not a signature" is stated: ``# nosec B324`` silences bandit but
says nothing to a reader auditing the file, and the project's own scanner has a rule for
``hashlib.md5`` that the exemption comment does not satisfy.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "noema"
WEAK_ALGORITHMS = {"md5", "sha1"}


def _undeclared_lines(tree: ast.AST) -> list[int]:
    """Lines calling a weak hash without saying it is not for security."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        base = node.func.value
        if not (isinstance(base, ast.Name) and base.id == "hashlib"):
            continue
        algorithm = node.func.attr
        if algorithm == "new":
            if not node.args or not isinstance(node.args[0], ast.Constant):
                continue
            algorithm = str(node.args[0].value)
        if algorithm not in WEAK_ALGORITHMS:
            continue
        declared = any(
            kw.arg == "usedforsecurity"
            and isinstance(kw.value, ast.Constant)
            and kw.value.value is False
            for kw in node.keywords
        )
        if not declared:
            lines.append(node.lineno)
    return lines


def test_the_scan_finds_an_undeclared_weak_call() -> None:
    """A gate that matches nothing would report success for the wrong reason."""
    tree = ast.parse("import hashlib\n\nh = hashlib.md5(b'x').hexdigest()\n")
    assert _undeclared_lines(tree) == [3]


def test_the_scan_finds_hashlib_new_with_a_weak_algorithm() -> None:
    tree = ast.parse("import hashlib\n\nh = hashlib.new('sha1', b'x')\n")
    assert _undeclared_lines(tree) == [3]


def test_a_declared_weak_call_is_not_reported() -> None:
    tree = ast.parse("import hashlib\n\nh = hashlib.md5(b'x', usedforsecurity=False)\n")
    assert _undeclared_lines(tree) == []


def test_every_weak_hash_call_in_the_package_declares_usedforsecurity() -> None:
    offenders: list[str] = []
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        rel = path.relative_to(PACKAGE.parent).as_posix()
        offenders += [f"{rel}:{line}" for line in _undeclared_lines(tree)]
    assert not offenders, (
        "weak hash without usedforsecurity=False breaks a FIPS interpreter and hides "
        "that the digest is only a fingerprint: " + ", ".join(offenders)
    )
