"""Fail-loud guards for the static storefront under ``docs/``.

Each assertion corresponds to a defect that was actually shipped and only showed up when the page
was opened in a browser: an SRI pin without ``crossorigin`` makes the browser refuse the script
(the 3D connectome replaced itself with a fallback message), a redirect stub built on
``meta refresh`` alone drops the query and fragment of a deep link, and a tab icon that is
referenced but not committed is a 404 nobody sees.
"""

from __future__ import annotations

import base64
import hashlib
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
PAGES = ("index.html",)

_VERSIONED = re.compile(r"/r\d+/|@\d+\.\d+\.\d+")
PUBLISHED_LOCS = ("https://ssrjkk.github.io/noema/",)


def _page(name: str) -> str:
    path = DOCS / name
    assert path.is_file(), f"{name} is missing from docs/"
    return path.read_text(encoding="utf-8")


def _script_tags(html: str) -> list[str]:
    """Opening ``<script>`` tags, however the page spells the name."""
    return re.findall(r"<script\b[^>]*>", html, re.IGNORECASE)


def test_script_tags_match_markup_of_any_case() -> None:
    assert _script_tags("<script src=a>") == ["<script src=a>"]
    assert _script_tags("<SCRIPT SRC=a>") == ["<SCRIPT SRC=a>"]
    assert _script_tags("<ScRiPt INTEGRITY=x>") == ["<ScRiPt INTEGRITY=x>"]
    assert _script_tags("<scripts></scripts>") == []


def test_pinned_scripts_are_cors_enabled() -> None:
    """An integrity attribute on a no-CORS subresource is a hard block, not a warning."""
    for name in PAGES:
        for tag in _script_tags(_page(name)):
            attrs = tag.lower()
            if "integrity=" not in attrs:
                continue
            assert "crossorigin=" in attrs, f"{name}: pinned script without crossorigin: {tag}"


def test_pinned_cdns_are_versioned() -> None:
    """A pin is only safe on an immutable URL; an unversioned payload changes under the hash, and
    an immutable one shipped unpinned is a pin waiting to be forgotten."""
    for name in PAGES:
        html = _page(name)
        pinned: list[str] = []
        unpinned: list[str] = []
        for tag in _script_tags(html):
            src = re.search(r'src="(https://[^"]+)"', tag, re.IGNORECASE)
            if src is None:
                continue
            (pinned if "integrity=" in tag.lower() else unpinned).append(src.group(1))
        for url in pinned:
            assert _VERSIONED.search(url), f"{name}: pin on an unversioned URL {url}"
        for url in unpinned:
            assert not _VERSIONED.search(url), f"{name}: immutable URL shipped without a pin: {url}"


def test_tab_icons_exist_and_are_linked() -> None:
    for filename in ("favicon.ico", "apple-touch-icon.png"):
        icon = DOCS / filename
        assert icon.is_file(), f"docs/{filename} is referenced but not committed"
        assert icon.stat().st_size > 0, f"docs/{filename} is empty"
    for name in PAGES:
        html = _page(name)
        assert re.search(r'rel="icon"[^>]+href="(\.\./)?favicon\.ico"', html), name
        assert re.search(
            r'rel="apple-touch-icon"[^>]+href="(\.\./)?apple-touch-icon\.png"', html
        ), name


def test_redirect_stub_preserves_query_and_fragment() -> None:
    stub = _page("noema.html")
    assert "location.replace(" in stub, "stub must replace, so the back button skips it"
    assert "window.location.search" in stub and "window.location.hash" in stub, (
        "stub drops the deep-link query/fragment"
    )
    assert 'http-equiv="refresh"' in stub, "stub needs a no-JS path to the storefront"


def test_sitemap_lists_published_pages() -> None:
    sitemap = _page("sitemap.xml")
    robots = _page("robots.txt")
    for loc in PUBLISHED_LOCS:
        assert f"<loc>{loc}</loc>" in sitemap, f"{loc} missing from docs/sitemap.xml"
    listed = set(re.findall(r"<loc>([^<]+)</loc>", sitemap))
    assert listed == set(PUBLISHED_LOCS), (
        f"docs/sitemap.xml advertises {sorted(listed - set(PUBLISHED_LOCS))}"
    )
    assert "https://ssrjkk.github.io/noema/sitemap.xml" in robots


def test_brain_has_a_dependency_free_fallback() -> None:
    html = _page("index.html")
    assert 'id="brainFallback"' in html
    assert 'id="brainUnavailableNotice"' in html
    assert "function drawBrainFallback()" in html
    assert "fallbackCanvas.hidden = true" in html
    assert "fallbackCanvas.hidden = false" in html
    assert "container.textContent = message" not in html


def test_relative_links_resolve() -> None:
    """A relative link to a file that is not published is a 404 the page never shows you."""
    for name in PAGES:
        html = _page(name)
        for target in re.findall(r'href="([^"]+)"', html, re.IGNORECASE):
            file = target.split("#")[0].split("?")[0]
            if not file or file.startswith(("http://", "https://", "mailto:", "data:", "//")):
                continue
            assert (DOCS / file).is_file(), f"{name}: link to unpublished docs/{file}"


def test_pipeline_walkthrough_is_loaded_before_the_webgl_renderer() -> None:
    """A renderer startup failure must not prevent the text walkthrough from binding."""
    html = _page("index.html")
    demo_tag = '<script src="./pipeline-demo.js"></script>'
    assert demo_tag in html
    assert html.index(demo_tag) < html.index("new THREE.WebGLRenderer")
    demo = _page("pipeline-demo.js")
    assert "new THREE." not in demo and "getContext(" not in demo
    assert "btnToggleInspector" in demo and "btnRunLiveThink" in demo


def test_product_entrypoints_and_simulation_disclosure() -> None:
    html = _page("index.html")
    assert "https://github.com/ssrjkk/noema#quick-start" in html
    assert "https://github.com/ssrjkk/noema/blob/main/docs/architecture.md" in html
    assert "не работающая нейросеть или live-проверка" in html


def test_hidden_tab_stops_rendering() -> None:
    html = _page("index.html")
    assert "visibilitychange" in html
    assert "if (document.hidden || glLost) return;" in html
    assert "cancelAnimationFrame(rafId)" in html


def test_product_links_and_walkthrough_are_independent_of_webgl() -> None:
    html = _page("index.html")
    demo = _page("pipeline-demo.js")
    assert 'href="#storyColumn"' in html
    assert 'id="btnStartWalkthrough"' in html
    assert "getElementById('btnStartWalkthrough')" in demo
    assert "runLocalDemoSimulation();" in demo
    assert 'aria-current="location"' in html
    assert "Z3 подтверждает только закодированные ограничения" in html
    assert "https://github.com/ssrjkk/noema/actions" in html


def test_walkthrough_has_independent_verdict_and_stop_control() -> None:
    html = _page("index.html")
    demo = _page("pipeline-demo.js")
    assert '<select id="liveTaskInput"' in html
    assert 'value="precision"' in html
    assert "9007199254740993n" in demo
    assert "function stopSimulation()" in demo
    assert "if (currentRun !== simRunId) return;" in demo
    assert "LIVE_DOM.z3Badge.textContent" in demo
    assert "LIVE_DOM.z3Details.textContent" in demo


def test_showcase_uses_local_stylesheet_not_runtime_tailwind() -> None:
    html = _page("index.html")
    assert 'href="./showcase.css"' in html
    assert "cdn.tailwindcss.com" not in html
    assert ".grid" in _page("showcase.css")


def test_brain_uses_the_vendored_pinned_renderer() -> None:
    html = _page("index.html")
    renderer = DOCS / "vendor" / "three-r128.min.js"
    digest = base64.b64encode(hashlib.sha384(renderer.read_bytes()).digest()).decode("ascii")
    assert 'src="./vendor/three-r128.min.js"' in html
    assert f'integrity="sha384-{digest}"' in html
    assert "MIT License" in _page("vendor/three-LICENSE.txt")
    assert "cdnjs.cloudflare.com/ajax/libs/three.js/" not in html


def test_render_budget_does_not_reduce_neuron_count() -> None:
    html = _page("index.html")
    assert "const TOTAL_NEURONS = 95000;" in html
    assert "const PIXEL_BUDGET = 3_000_000;" in html
    assert "renderer.setPixelRatio(renderScale)" in html
    assert 'document.body.toggleAttribute("data-brain-view"' in html or (
        "document.body.toggleAttribute('data-brain-view'" in html
    )


def test_reading_scroll_holds_the_webgl_frame_until_scroll_settles() -> None:
    html = _page("index.html")
    assert "function readingScrollChanged()" in html
    assert "if (readingScroll) return;" in html
    assert "scrollSettleId = setTimeout(" in html
    assert "if (!rafId && !readingScroll && !glLost && !document.hidden)" in html
    assert "toggleAttribute('data-brain-view'" in html
    assert "backdrop-filter:" not in html


def test_brain_stays_visibly_animated_without_scroll_draws() -> None:
    html = _page("index.html")
    assert "@media (prefers-reduced-motion: no-preference)" in html
    assert "animation: connectome-drift" in html
    assert "@keyframes connectome-drift" in html
    assert "function scheduleBrainPulse()" in html
    assert "cancelBrainPulse();" in html
    assert "if (readingScroll) return;" in html
