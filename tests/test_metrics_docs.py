"""Series names in the runbooks have to be series the exporter actually emits.

`docs/monitoring-setup.md` and `docs/performance-tuning.md` hand readers PromQL building blocks.
A name that never appears in the exposition (`noema_worker_queue_depth`) reads as a broken dashboard
three weeks into an outage, and a name that only looks wrong (`noema_pr_cost_usd_total` — the
prometheus_client `_total` suffix on counters) is easy to "fix" into a lie. The exporter's own
`/metrics` output is the source, not the literal passed to `Counter()`. The inventory in
`monitoring-setup.md` claims to be complete, so the check runs in both directions: every exported
family has to be listed there too.
"""

from __future__ import annotations

import re
from functools import cache
from pathlib import Path

from fastapi.testclient import TestClient

from noema.api.server import app

ROOT = Path(__file__).resolve().parents[1]
SERIES = re.compile(r"(?<![\w./])noema_[a-z0-9_]+(?!\.(?:md|py|yml|yaml|json|txt))")
FAMILY = re.compile(r"^# TYPE (noema_[a-z0-9_]+)\s", re.M)
SKIP_PAGES = {"changelog.md"}


@cache
def _exported_families() -> set[str]:
    body = TestClient(app).get("/metrics").text
    # prometheus_client appends _total to counters and _created to summaries; the base
    # family name is what a query starts from, so keep every spelling it printed.
    return set(FAMILY.findall(body))


def _doc_series() -> tuple[set[str], set[str]]:
    """Series names the docs use, split into exact mentions and `noema_x_*` wildcards."""
    exact: set[str] = set()
    wildcards: set[str] = set()
    for page in sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").glob("*.md")):
        if page.name in SKIP_PAGES:
            continue
        text = page.read_text(encoding="utf-8", errors="replace")
        for name in SERIES.findall(text):
            if name.endswith("_"):
                wildcards.add(name)  # a family wildcard such as `noema_memory_*`
            else:
                exact.add(name)
    return exact, wildcards


def test_documented_series_exist_in_the_exporter() -> None:
    exported = _exported_families()
    phantom: dict[str, list[str]] = {}
    for page in sorted(ROOT.glob("*.md")) + sorted((ROOT / "docs").glob("*.md")):
        if page.name in SKIP_PAGES:
            continue
        text = page.read_text(encoding="utf-8", errors="replace")
        for name in SERIES.findall(text):
            if name.endswith("_"):
                continue  # a family wildcard such as `noema_memory_*`
            if name not in exported:
                phantom.setdefault(name, []).append(str(page.relative_to(ROOT)))
    assert not phantom, "docs cite metric series the exporter never prints: " + ", ".join(
        f"{name} ({', '.join(sorted(pages))})" for name, pages in sorted(phantom.items())
    )


def test_every_exported_family_is_documented() -> None:
    """`monitoring-setup.md` claims to list everything, so it has to list everything.

    A family that quietly disappears from the inventory is how a dashboard loses a panel
    without anyone editing the dashboard.
    """
    exact, wildcards = _doc_series()
    undocumented = sorted(
        name
        for name in _exported_families()
        if not name.endswith("_created")
        and name not in exact
        and not any(name.startswith(prefix) for prefix in wildcards)
    )
    assert not undocumented, "exported families no doc mentions: " + ", ".join(undocumented)
