"""Tests for downloadable Markdown, HTML, and CSV risk assessment reports."""

from __future__ import annotations

import io

import pandas as pd

from src.pipeline import setup_and_run_pipeline
from src.reporting import (
    build_html_report,
    build_markdown_report,
    export_flagged_csv,
    export_full_csv,
)


def test_reports_and_csv_exports(tmp_path) -> None:
    result = setup_and_run_pipeline(
        n_invoices=90,
        seed=42,
        raw_dir=tmp_path / "raw",
        db_path=tmp_path / "ap.db",
    )

    md_report = build_markdown_report(result, filter_context="Full Synthetic Test Run")
    assert "100% Synthetic Accounts Payable" in md_report
    assert "not** confirmed fraud" in md_report
    assert f"{result['summary_metrics']['total_invoices']:,}" in md_report
    assert "Full Synthetic Test Run" in md_report

    html_report = build_html_report(result, filter_context="All Departments")
    assert "<!DOCTYPE html>" in html_report
    assert "not</strong> constitute confirmed fraud" in html_report

    full_csv_bytes = export_full_csv(result["scored_transactions"])
    flagged_csv_bytes = export_flagged_csv(result["scored_transactions"])

    full_df = pd.read_csv(io.BytesIO(full_csv_bytes))
    flagged_df = pd.read_csv(io.BytesIO(flagged_csv_bytes))

    assert "rule_breakdown" not in full_df.columns
    assert len(full_df) == result["summary_metrics"]["total_invoices"]
    assert len(flagged_df) == result["summary_metrics"]["flagged_count"]
    assert flagged_df["is_flagged"].all()
