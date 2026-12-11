"""Every `NOEMA_*` name in the docs has to be a name the settings loader actually honors.

The override layer ignores variables that do not map onto a field, so a typo or a stale namespace
reads as "configured" and silently keeps the default. That is worse than an error: `NOEMA_NS__ENABLED`
sat in the README and three runbooks for months while the feature stayed off. Names read straight
from `os.environ` (the artifacts root, the MCP provider) count too, because they are real knobs.
"""

from __future__ import annotations

import re
from pathlib import Path

from pydantic_settings import BaseSettings

from noema.config.settings import NoemaSettings, _env_leaf_keys

ROOT = Path(__file__).resolve().parents[1]
NAME = re.compile(r"NOEMA_[A-Z0-9_]+")
ENV_READ = re.compile(r"""environ(?:\.get\(|\[)["'](NOEMA_[A-Z0-9_]+)["']""")
# A changelog records what older releases documented, not what this tree reads.
EXCLUDED = {"changelog.md"}
DOCUMENTED_IN = "configuration.md"


def _accepted_names() -> set[str]:
    accepted = {key.upper() for key in _env_leaf_keys()}
    for field in NoemaSettings.model_fields.values():
        annotation = field.annotation
        if not (isinstance(annotation, type) and issubclass(annotation, BaseSettings)):
            continue
        prefix = (annotation.model_config.get("env_prefix") or "NOEMA_").upper()
        for name in annotation.model_fields:
            accepted.add(f"{prefix}{name.upper()}")
    for path in (ROOT / "noema").rglob("*.py"):
        accepted.update(ENV_READ.findall(path.read_text(encoding="utf-8", errors="replace")))
    return accepted


def _doc_names() -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    pages = sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").glob("*.md"))
    for page in pages:
        if page.name in EXCLUDED:
            continue
        for name in NAME.findall(page.read_text(encoding="utf-8", errors="replace")):
            if name.endswith("_"):
                continue  # a prefix mention such as `NOEMA_API_*`
            found.setdefault(name, []).append(str(page.relative_to(ROOT)))
    return found


def test_documented_env_vars_are_honored() -> None:
    accepted = _accepted_names()
    phantom = {name: pages for name, pages in _doc_names().items() if name not in accepted}
    assert not phantom, "docs advertise env vars the settings loader ignores: " + ", ".join(
        f"{name} ({', '.join(sorted(pages))})" for name, pages in sorted(phantom.items())
    )


def test_every_settings_field_is_documented() -> None:
    configuration = (ROOT / "docs" / DOCUMENTED_IN).read_text(encoding="utf-8")
    listed = set(NAME.findall(configuration))
    missing: list[str] = []
    for group, field in NoemaSettings.model_fields.items():
        annotation = field.annotation
        if isinstance(annotation, type) and issubclass(annotation, BaseSettings):
            prefix = (annotation.model_config.get("env_prefix") or "NOEMA_").upper()
            for name in annotation.model_fields:
                spelling = f"{prefix}{name.upper()}"
                if spelling not in listed:
                    missing.append(spelling)
        elif f"NOEMA_{group.upper()}" not in listed:
            missing.append(f"NOEMA_{group.upper()}")
    assert not missing, f"{DOCUMENTED_IN} is missing rows for: {', '.join(sorted(missing))}"
