"""The version and the published site URL are declared in several files at once.

Nothing in the build links them, so a release that updates one file leaves the
others lying. These checks hold the declarations together.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import noema

ROOT = Path(__file__).resolve().parents[1]
PAGES_URL = "https://ssrjkk.github.io/noema"

# The version is read by a client that never sees pyproject.toml.
OPS_SURFACES = (
    "noema/api/server.py",
    "noema/api/diagnostics.py",
    "noema/grpc/server.py",
    "noema/observability/metrics.py",
)


def _pyproject_version() -> str:
    pyproject = ROOT / "pyproject.toml"
    return tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]


def _chart_app_version() -> str:
    chart = ROOT / "deploy" / "helm" / "noema" / "Chart.yaml"
    match = re.search(
        r'^appVersion:\s*"?([\d.]+)"?', chart.read_text(encoding="utf-8"), re.MULTILINE
    )
    assert match, "deploy/helm/noema/Chart.yaml has no appVersion"
    return match.group(1)


def _changelog_version() -> str:
    changelog = ROOT / "docs" / "changelog.md"
    match = re.search(r"^## v(\d+\.\d+\.\d+)", changelog.read_text(encoding="utf-8"), re.MULTILINE)
    assert match, "docs/changelog.md has no released version heading"
    return match.group(1)


def test_version_is_declared_once() -> None:
    declared = noema.__version__
    assert _pyproject_version() == declared, "pyproject.toml drifted from noema/_version.py"
    assert _chart_app_version() == declared, "Helm appVersion drifted from noema/_version.py"
    assert _changelog_version() == declared, (
        "changelog's newest release drifted from noema/_version.py"
    )


def test_api_reports_the_declared_version() -> None:
    """/health used to answer 1.0.0 while /openapi.json answered something else."""
    from noema.api.server import app

    assert app.version == noema.__version__
    for path in OPS_SURFACES:
        source = (ROOT / path).read_text(encoding="utf-8")
        assert '"1.0.0"' not in source, f"{path} still hardcodes an invented version"
        assert "from noema._version import __version__" in source, f"{path} does not read _version"


def test_docs_publish_to_pages() -> None:
    """mkdocs writes absolute canonical URLs into every page; a domain we do not own ships 404s."""
    mkdocs = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    site_url = re.search(r"^site_url:\s*(\S+)", mkdocs, re.MULTILINE)
    assert site_url, "mkdocs.yml has no site_url"
    assert site_url.group(1) == PAGES_URL, (
        f"mkdocs site_url is {site_url.group(1)}, not the Pages URL"
    )


def test_version_reporting_tests_read_the_declared_version() -> None:
    """A test that pins a version literal fails on every release bump instead of catching drift.

    Three of them asserted that `/health`, `/diagnostics` and gRPC `Health` answered `1.0.0` —
    a value no released Noema ever had (`noema/__init__.py` said 1.3.0, pyproject said 1.4.1),
    so they were green only while the app was lying.
    """
    for rel in (
        "tests/test_grpc.py",
        "tests/test_refactor_api_server.py",
        "tests/test_diagnostics_main.py",
    ):
        source = (ROOT / rel).read_text(encoding="utf-8")
        assert '"1.0.0"' not in source, f"{rel} pins a version literal again"
        assert "from noema._version import __version__" in source, f"{rel} never reads _version"
