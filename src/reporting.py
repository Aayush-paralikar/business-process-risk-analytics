"""Downloadable Markdown, HTML, and CSV risk assessment report generators."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any

import pandas as pd


def _prepare_export_dataframe(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Drop nested object columns so CSV exports are clean and tabular."""
    if scored_df.empty:
        return scored_df.copy()
    cols_to_drop = [col for col in ("rule_breakdown",) if col in scored_df.columns]
    return scored_df.drop(columns=cols_to_drop).copy()


def export_full_csv(scored_df: pd.DataFrame) -> bytes:
    """Serialize all evaluated transactions to UTF-8 CSV bytes."""
    clean_df = _prepare_export_dataframe(scored_df)
    return clean_df.to_csv(index=False).encode("utf-8")


def export_flagged_csv(scored_df: pd.DataFrame) -> bytes:
    """Serialize only flagged transactions to UTF-8 CSV bytes."""
    clean_df = _prepare_export_dataframe(scored_df)
    if not clean_df.empty and "is_flagged" in clean_df.columns:
        clean_df = clean_df[clean_df["is_flagged"].fillna(False).astype(bool)]
    return clean_df.to_csv(index=False).encode("utf-8")


def build_markdown_report(
    analysis_result: dict[str, Any],
    filter_context: str | None = None,
    max_top_findings: int = 20,
) -> str:
    """Generate a structured, audit-ready Markdown risk assessment report."""
    metrics = analysis_result.get("summary_metrics", {})
    tier_df: pd.DataFrame = analysis_result.get("tier_breakdown", pd.DataFrame())
    cat_df: pd.DataFrame = analysis_result.get("category_breakdown", pd.DataFrame())
    scored_df: pd.DataFrame = analysis_result.get("scored_transactions", pd.DataFrame())
    vendor_df: pd.DataFrame = analysis_result.get("vendor_summary", pd.DataFrame())
    config: dict[str, Any] = analysis_result.get("config", {})

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines: list[str] = [
        "# Business Process Risk & Internal Controls Assessment Report",
        "",
        f"- **Generated:** {timestamp}",
        "- **Data Provenance:** 100% Synthetic Accounts Payable & Vendor Master Dataset",
        "- **Scope Notice:** Findings represent potential internal control gaps, data-quality issues, "
        "and statistical outliers flagged for audit verification. They are **not** confirmed fraud.",
    ]
    if filter_context:
        lines.append(f"- **Active Filter Scope:** {filter_context}")
    lines.append("")

    # Executive Summary
    lines.extend(
        [
            "## 1. Executive Summary",
            "",
            "| Metric | Value |",
            "| :--- | ---: |",
            f"| Total Invoices Analyzed | {metrics.get('total_invoices', 0):,} |",
            f"| Total Billed Spend | ${metrics.get('total_billed', 0.0):,.2f} |",
            f"| Total Active Payments | ${metrics.get('total_paid', 0.0):,.2f} |",
            f"| Flagged Transactions | {metrics.get('flagged_count', 0):,} ({metrics.get('flagged_pct', 0.0):.1f}%) |",
            f"| Total Flagged Dollar Exposure | ${metrics.get('flagged_exposure', 0.0):,.2f} |",
            f"| Critical / High Risk Invoices | {metrics.get('critical_count', 0):,} Critical / {metrics.get('high_count', 0):,} High |",
            f"| Vendors with Master Data or Status Gaps | {metrics.get('vendors_with_gaps', 0):,} |",
            "",
        ]
    )

    # Risk Tier Breakdown
    lines.extend(["## 2. Risk Tier Distribution", ""])
    if not tier_df.empty:
        lines.extend(
            [
                "| Risk Tier | Invoice Count | % of Invoices | Total Amount ($) |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for _, row in tier_df.iterrows():
            lines.append(
                f"| {row['risk_tier']} | {int(row['invoice_count']):,} | "
                f"{float(row['pct_of_invoices']):.1f}% | ${float(row['total_amount']):,.2f} |"
            )
    else:
        lines.append("_No transaction data available for risk tier summary._")
    lines.append("")

    # Category Breakdown
    lines.extend(["## 3. Control Gap Breakdown by Category", ""])
    if not cat_df.empty:
        lines.extend(
            [
                "| Control Category | Flagged Invoices | Flagged Exposure ($) |",
                "| :--- | ---: | ---: |",
            ]
        )
        for _, row in cat_df.iterrows():
            lines.append(
                f"| {row['category']} | {int(row['flagged_invoices']):,} | "
                f"${float(row['flagged_exposure']):,.2f} |"
            )
    else:
        lines.append("_No control categories triggered under current rules._")
    lines.append("")

    # Top Flagged Transactions
    lines.extend(["## 4. Priority Transactions Flagged for Review", ""])
    flagged_df = (
        scored_df[scored_df["is_flagged"] == True].head(max_top_findings)  # noqa: E712
        if not scored_df.empty
        else pd.DataFrame()
    )
    if not flagged_df.empty:
        lines.extend(
            [
                "| Invoice ID | Vendor | Date | Amount ($) | Score | Tier | Triggered Rules | Audit Explanation |",
                "| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- |",
            ]
        )
        for _, row in flagged_df.iterrows():
            safe_expl = str(row["explanation"]).replace("|", "/").replace("\n", " ")
            safe_rules = str(row["triggered_rules"]).replace("|", "/")
            lines.append(
                f"| {row['invoice_id']} | {row['vendor_name']} ({row['vendor_id']}) | "
                f"{row['invoice_date']} | ${float(row['amount']):,.2f} | {int(row['risk_score'])} | "
                f"{row['risk_tier']} | `{safe_rules}` | {safe_expl} |"
            )
    else:
        lines.append("_No flagged transactions match the current filter scope._")
    lines.append("")

    # Vendor Master Data Quality
    lines.extend(["## 5. Vendor Master Data Quality & Status Gaps", ""])
    if not vendor_df.empty and "has_data_quality_gap" in vendor_df.columns:
        gap_vendors = vendor_df[vendor_df["has_data_quality_gap"] == True]  # noqa: E712
    else:
        gap_vendors = pd.DataFrame()

    if not gap_vendors.empty:
        lines.extend(
            [
                "| Vendor ID | Vendor Name | Status | Missing Fields | Invoices | Total Billed ($) |",
                "| :--- | :--- | :--- | :--- | ---: | ---: |",
            ]
        )
        for _, row in gap_vendors.iterrows():
            missing_parts = []
            if pd.isna(row.get("tax_id")) or str(row.get("tax_id") or "").strip() == "":
                missing_parts.append("Tax ID")
            if pd.isna(row.get("bank_account_last4")) or str(row.get("bank_account_last4") or "").strip() == "":
                missing_parts.append("Bank Last4")
            if pd.isna(row.get("email")) or str(row.get("email") or "").strip() == "":
                missing_parts.append("Email")
            missing_label = ", ".join(missing_parts) if missing_parts else "None (Status Flag)"
            lines.append(
                f"| {row['vendor_id']} | {row['vendor_name']} | {row['status']} | "
                f"{missing_label} | {int(row['invoice_count']):,} | ${float(row['total_billed']):,.2f} |"
            )
    else:
        lines.append("_All evaluated vendors have complete master records and Active status._")
    lines.append("")

    # Active Business Rules Snapshot
    lines.extend(["## 6. Active Business Rule Configuration", ""])
    rules = config.get("rules", {})
    if rules:
        lines.extend(
            [
                "| Rule Code | Enabled | Category | Severity | Points | Description |",
                "| :--- | :---: | :--- | :--- | ---: | :--- |",
            ]
        )
        for rule_id, rule in rules.items():
            enabled_str = "Yes" if rule.get("enabled") else "No"
            lines.append(
                f"| `{rule_id}` | {enabled_str} | {rule.get('category')} | "
                f"{rule.get('severity')} | {rule.get('points')} | {rule.get('description')} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_html_report(
    analysis_result: dict[str, Any],
    filter_context: str | None = None,
    max_top_findings: int = 20,
) -> str:
    """Generate a self-contained HTML risk assessment report suitable for browser viewing or PDF print."""
    metrics = analysis_result.get("summary_metrics", {})
    tier_df: pd.DataFrame = analysis_result.get("tier_breakdown", pd.DataFrame())
    cat_df: pd.DataFrame = analysis_result.get("category_breakdown", pd.DataFrame())
    scored_df: pd.DataFrame = analysis_result.get("scored_transactions", pd.DataFrame())
    vendor_df: pd.DataFrame = analysis_result.get("vendor_summary", pd.DataFrame())

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    flagged_df = (
        scored_df[scored_df["is_flagged"] == True].head(max_top_findings)  # noqa: E712
        if not scored_df.empty
        else pd.DataFrame()
    )

    def esc(val: Any) -> str:
        return html.escape("" if val is None else str(val))

    tier_rows_html = "".join(
        f"<tr><td>{esc(r['risk_tier'])}</td><td class='num'>{int(r['invoice_count']):,}</td>"
        f"<td class='num'>{float(r['pct_of_invoices']):.1f}%</td>"
        f"<td class='num'>${float(r['total_amount']):,.2f}</td></tr>"
        for _, r in tier_df.iterrows()
    ) if not tier_df.empty else "<tr><td colspan='4'>No data</td></tr>"

    cat_rows_html = "".join(
        f"<tr><td>{esc(r['category'])}</td><td class='num'>{int(r['flagged_invoices']):,}</td>"
        f"<td class='num'>${float(r['flagged_exposure']):,.2f}</td></tr>"
        for _, r in cat_df.iterrows()
    ) if not cat_df.empty else "<tr><td colspan='3'>No categories triggered</td></tr>"

    finding_rows_html = "".join(
        f"<tr><td>{esc(r['invoice_id'])}</td><td>{esc(r['vendor_name'])} ({esc(r['vendor_id'])})</td>"
        f"<td>{esc(r['invoice_date'])}</td><td class='num'>${float(r['amount']):,.2f}</td>"
        f"<td class='num'>{int(r['risk_score'])}</td><td><span class='badge {esc(r['risk_tier']).lower().replace(' ', '-')}'>{esc(r['risk_tier'])}</span></td>"
        f"<td><code>{esc(r['triggered_rules'])}</code></td><td>{esc(r['explanation'])}</td></tr>"
        for _, r in flagged_df.iterrows()
    ) if not flagged_df.empty else "<tr><td colspan='8'>No flagged transactions in scope.</td></tr>"

    gap_vendors = (
        vendor_df[vendor_df["has_data_quality_gap"] == True]  # noqa: E712
        if not vendor_df.empty and "has_data_quality_gap" in vendor_df.columns
        else pd.DataFrame()
    )
    vendor_rows_html = ""
    for _, r in gap_vendors.iterrows():
        missing_parts = []
        if pd.isna(r.get("tax_id")) or str(r.get("tax_id") or "").strip() == "":
            missing_parts.append("Tax ID")
        if pd.isna(r.get("bank_account_last4")) or str(r.get("bank_account_last4") or "").strip() == "":
            missing_parts.append("Bank Last4")
        if pd.isna(r.get("email")) or str(r.get("email") or "").strip() == "":
            missing_parts.append("Email")
        missing_str = ", ".join(missing_parts) if missing_parts else "Status Non-Active"
        vendor_rows_html += (
            f"<tr><td>{esc(r['vendor_id'])}</td><td>{esc(r['vendor_name'])}</td>"
            f"<td>{esc(r['status'])}</td><td>{esc(missing_str)}</td>"
            f"<td class='num'>{int(r['invoice_count']):,}</td>"
            f"<td class='num'>${float(r['total_billed']):,.2f}</td></tr>"
        )
    if not vendor_rows_html:
        vendor_rows_html = "<tr><td colspan='6'>All vendors have complete master records and Active status.</td></tr>"

    filter_html = f"<p><strong>Active Filter Scope:</strong> {esc(filter_context)}</p>" if filter_context else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Business Process Risk &amp; Internal Controls Report</title>
<style>
  body {{ font-family: Segoe UI, Arial, sans-serif; margin: 32px; color: #1f2937; line-height: 1.5; }}
  h1, h2 {{ color: #0f172a; }}
  .notice {{ background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 16px; margin: 16px 0; border-radius: 4px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 20px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .kpi .label {{ font-size: 12px; color: #475569; text-transform: uppercase; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #0f172a; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 24px 0; font-size: 13px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  td.num {{ text-align: right; white-space: nowrap; }}
  code {{ background: #f1f5f9; padding: 2px 4px; border-radius: 3px; font-size: 12px; }}
  .badge {{ padding: 2px 8px; border-radius: 12px; font-size: 11px; font-weight: 600; white-space: nowrap; }}
  .badge.critical {{ background: #fee2e2; color: #991b1b; }}
  .badge.high {{ background: #ffedd5; color: #9a3412; }}
  .badge.medium {{ background: #fef9c3; color: #854d0e; }}
  .badge.low {{ background: #e0f2fe; color: #075985; }}
</style>
</head>
<body>
  <h1>Business Process Risk &amp; Internal Controls Assessment Report</h1>
  <p><strong>Generated:</strong> {esc(timestamp)} | <strong>Data Source:</strong> Synthetic Accounts Payable Dataset</p>
  {filter_html}
  <div class="notice">
    <strong>Analytical Disclaimer:</strong> All records in this report are synthetic sample data.
    Triggered rules represent potential internal control gaps, data-quality issues, or statistical anomalies
    requiring human audit review — they do <strong>not</strong> constitute confirmed fraud.
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="label">Invoices Analyzed</div><div class="val">{metrics.get('total_invoices', 0):,}</div></div>
    <div class="kpi"><div class="label">Total Billed Spend</div><div class="val">${metrics.get('total_billed', 0.0):,.2f}</div></div>
    <div class="kpi"><div class="label">Flagged Invoices</div><div class="val">{metrics.get('flagged_count', 0):,} ({metrics.get('flagged_pct', 0.0):.1f}%)</div></div>
    <div class="kpi"><div class="label">Flagged Exposure</div><div class="val">${metrics.get('flagged_exposure', 0.0):,.2f}</div></div>
    <div class="kpi"><div class="label">Critical / High</div><div class="val">{metrics.get('critical_count', 0):,} / {metrics.get('high_count', 0):,}</div></div>
  </div>

  <h2>Risk Tier Distribution</h2>
  <table>
    <thead><tr><th>Risk Tier</th><th>Invoices</th><th>Share</th><th>Total Amount</th></tr></thead>
    <tbody>{tier_rows_html}</tbody>
  </table>

  <h2>Control Gap Breakdown by Category</h2>
  <table>
    <thead><tr><th>Control Category</th><th>Flagged Invoices</th><th>Flagged Exposure</th></tr></thead>
    <tbody>{cat_rows_html}</tbody>
  </table>

  <h2>Priority Flagged Transactions (Top {max_top_findings})</h2>
  <table>
    <thead>
      <tr><th>Invoice ID</th><th>Vendor</th><th>Date</th><th>Amount</th><th>Score</th><th>Tier</th><th>Rules</th><th>Explanation</th></tr>
    </thead>
    <tbody>{finding_rows_html}</tbody>
  </table>

  <h2>Vendor Master Data Quality &amp; Status Gaps</h2>
  <table>
    <thead><tr><th>Vendor ID</th><th>Vendor Name</th><th>Status</th><th>Gaps</th><th>Invoices</th><th>Total Billed</th></tr></thead>
    <tbody>{vendor_rows_html}</tbody>
  </table>
</body>
</html>
"""
