"""Integration tests for the Streamlit dashboard using Streamlit's AppTest runner."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.pipeline import ensure_database_ready


def test_streamlit_app_renders_without_exceptions() -> None:
    """Verify app.py initializes, renders all tabs, and handles interactive filters cleanly."""
    ensure_database_ready()
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()

    assert not at.exception
    assert len(at.title) == 2  # Main title + sidebar title
    assert "Business Process Risk" in at.title[0].value
    assert len(at.info) >= 1
    assert "100% synthetic" in at.info[0].value
    assert len(at.metric) >= 6

    initial_invoices = int(at.metric[0].value.replace(",", ""))
    assert initial_invoices > 0

    # Test interactive sidebar filter: narrow Risk Tiers to Critical & High and rerun
    at.sidebar.multiselect[0].select(["Critical", "High"]).run()
    assert not at.exception
    filtered_invoices = int(at.metric[0].value.replace(",", ""))
    assert filtered_invoices <= initial_invoices

    # Restore all tiers and toggle a rule checkbox in sidebar
    at.sidebar.multiselect[0].select(["Critical", "High", "Medium", "Low", "No Issues Flagged"]).run()
    assert not at.exception
    at.sidebar.checkbox[0].uncheck().run()
    assert not at.exception
