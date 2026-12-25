"""UI/UX and Streamlit AppTest regression tests for CIRCUIT-MAS v0.4."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from cpatv.ui.components import CLASSIFICATION_COLORS, NAV_PAGES, render_classification_badge

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def test_nav_pages_and_classification_badges() -> None:
    assert len(NAV_PAGES) == 9
    assert NAV_PAGES[0] == "01. OVERVIEW"
    assert NAV_PAGES[-1] == "09. SYSTEM SETTINGS"
    for cls_name in (
        "CONFIRMED_SHARED_ORIGIN",
        "POSSIBLE_SHARED_ORIGIN",
        "NO_SHARED_ORIGIN_OBSERVED",
        "INSUFFICIENT_PROVENANCE",
    ):
        assert cls_name in CLASSIFICATION_COLORS
        badge = render_classification_badge(cls_name)
        assert cls_name in badge


def test_streamlit_app_renders_overview_and_loads_demo() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["active_page"] == "01. OVERVIEW"

    # Click "Load Demo Scenario" in sidebar
    load_btn = [b for b in at.sidebar.button if b.label == "Load Demo Scenario"][0]
    load_btn.click().run()
    assert not at.exception
    assert at.session_state["cpatv_state"].demo_loaded is True
    assert len(at.session_state["cpatv_state"].provenance_graph.claims) == 4


def test_streamlit_app_navigation_across_all_pages_and_reset() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    [b for b in at.sidebar.button if b.label == "Load Demo Scenario"][0].click().run()
    assert not at.exception

    for page in NAV_PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, f"Exception on page {page}: {at.exception}"
        assert at.session_state["active_page"] == page

    # Test Reset Workspace
    [b for b in at.sidebar.button if b.label == "Reset Workspace"][0].click().run()
    assert not at.exception
    assert at.session_state["cpatv_state"].demo_loaded is False
    assert len(at.session_state["cpatv_state"].provenance_graph.claims) == 0
