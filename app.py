"""Streamlit dashboard for Business Process Risk and Internal Controls Analytics."""

from __future__ import annotations

import copy
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config_loader import ConfigValidationError, load_risk_config, validate_risk_config
from src.data_generator import DEFAULT_RAW_DIR, generate_synthetic_dataset
from src.database import (
    DEFAULT_DB_PATH,
    DatabaseError,
    load_dataframes_to_sqlite,
    load_named_queries,
    read_ap_csvs,
    run_named_query,
)
from src.pipeline import ensure_database_ready
from src.reporting import (
    build_html_report,
    build_markdown_report,
    export_flagged_csv,
    export_full_csv,
)
from src.risk_engine import evaluate_transactions

TIER_ORDER = ["Critical", "High", "Medium", "Low", "No Issues Flagged"]
TIER_COLORS = {
    "Critical": "#DC2626",
    "High": "#EA580C",
    "Medium": "#D97706",
    "Low": "#0284C7",
    "No Issues Flagged": "#16A34A",
}


def _init_session_state(default_config: dict[str, Any]) -> None:
    """Initialize Streamlit session state defaults safely."""
    if "active_config" not in st.session_state:
        st.session_state["active_config"] = copy.deepcopy(default_config)
    if "data_version" not in st.session_state:
        st.session_state["data_version"] = 0
    if "dataset_seed" not in st.session_state:
        st.session_state["dataset_seed"] = 42
    if "dataset_invoices" not in st.session_state:
        st.session_state["dataset_invoices"] = 500


@st.cache_data(show_spinner=False)
def _cached_evaluate(config_snapshot: dict[str, Any], data_version: int) -> dict[str, Any]:
    """Run risk evaluation against SQLite, invalidated on rule or data changes."""
    _ = data_version
    return evaluate_transactions(db_path=DEFAULT_DB_PATH, config=config_snapshot)


def _compute_filtered_analysis(
    full_result: dict[str, Any],
    filtered_df: pd.DataFrame,
    search_text: str,
    selected_vendor_categories: list[str],
) -> dict[str, Any]:
    """Recompute KPIs, tier breakdown, category exposure, and monthly trend for filtered rows."""
    vendor_df = full_result["vendor_summary"].copy()
    if selected_vendor_categories:
        vendor_df = vendor_df[vendor_df["category"].isin(selected_vendor_categories)]
    if search_text.strip():
        needle = search_text.strip().lower()
        vendor_df = vendor_df[
            vendor_df["vendor_name"].str.lower().str.contains(needle, na=False)
            | vendor_df["vendor_id"].str.lower().str.contains(needle, na=False)
        ]

    if filtered_df.empty:
        return {
            "scored_transactions": filtered_df,
            "vendor_summary": vendor_df,
            "summary_metrics": {
                "total_invoices": 0,
                "total_billed": 0.0,
                "total_paid": 0.0,
                "flagged_count": 0,
                "flagged_pct": 0.0,
                "flagged_exposure": 0.0,
                "critical_count": 0,
                "high_count": 0,
                "medium_count": 0,
                "low_count": 0,
                "clean_count": 0,
                "vendors_with_gaps": int(vendor_df["has_data_quality_gap"].sum()) if not vendor_df.empty else 0,
            },
            "tier_breakdown": pd.DataFrame(columns=["risk_tier", "invoice_count", "total_amount", "pct_of_invoices"]),
            "category_breakdown": pd.DataFrame(columns=["category", "flagged_invoices", "flagged_exposure"]),
            "monthly_summary": pd.DataFrame(columns=["invoice_month", "total_billed", "flagged_exposure", "invoice_count"]),
            "config": full_result["config"],
        }

    flagged_mask = filtered_df["is_flagged"].fillna(False).astype(bool)
    flagged_df = filtered_df[flagged_mask]

    tier_rows = []
    for tier in TIER_ORDER:
        sub = filtered_df[filtered_df["risk_tier"] == tier]
        tier_rows.append(
            {
                "risk_tier": tier,
                "invoice_count": int(len(sub)),
                "total_amount": round(float(sub["amount"].sum()), 2),
                "pct_of_invoices": round(100.0 * len(sub) / len(filtered_df), 1),
            }
        )
    tier_breakdown = pd.DataFrame(tier_rows)

    cat_counts: dict[str, dict[str, Any]] = {}
    for _, row in flagged_df.iterrows():
        cats = [c.strip() for c in str(row["control_categories"]).split(";") if c.strip()]
        for cat in cats:
            entry = cat_counts.setdefault(
                cat, {"category": cat, "flagged_invoices": 0, "flagged_exposure": 0.0}
            )
            entry["flagged_invoices"] += 1
            entry["flagged_exposure"] += float(row["amount"])

    category_breakdown = (
        pd.DataFrame(list(cat_counts.values()))
        if cat_counts
        else pd.DataFrame(columns=["category", "flagged_invoices", "flagged_exposure"])
    )
    if not category_breakdown.empty:
        category_breakdown["flagged_exposure"] = category_breakdown["flagged_exposure"].round(2)
        category_breakdown = category_breakdown.sort_values(
            by=["flagged_invoices", "flagged_exposure"], ascending=[False, False]
        ).reset_index(drop=True)

    monthly_tmp = filtered_df.copy()
    monthly_tmp["invoice_month"] = monthly_tmp["invoice_date"].astype(str).str.slice(0, 7)
    monthly_tmp["flagged_amt"] = np.where(flagged_mask, monthly_tmp["amount"], 0.0)
    monthly_summary = (
        monthly_tmp.groupby("invoice_month", as_index=False)
        .agg(
            invoice_count=("invoice_id", "count"),
            total_billed=("amount", "sum"),
            flagged_exposure=("flagged_amt", "sum"),
            flagged_count=("is_flagged", "sum"),
        )
        .sort_values("invoice_month")
        .reset_index(drop=True)
    )

    summary_metrics = {
        "total_invoices": int(len(filtered_df)),
        "total_billed": round(float(filtered_df["amount"].sum()), 2),
        "total_paid": round(float(filtered_df["total_paid_amount"].sum()), 2),
        "flagged_count": int(len(flagged_df)),
        "flagged_pct": round(100.0 * len(flagged_df) / len(filtered_df), 1),
        "flagged_exposure": round(float(flagged_df["amount"].sum()), 2),
        "critical_count": int((filtered_df["risk_tier"] == "Critical").sum()),
        "high_count": int((filtered_df["risk_tier"] == "High").sum()),
        "medium_count": int((filtered_df["risk_tier"] == "Medium").sum()),
        "low_count": int((filtered_df["risk_tier"] == "Low").sum()),
        "clean_count": int((filtered_df["risk_tier"] == "No Issues Flagged").sum()),
        "vendors_with_gaps": int(vendor_df["has_data_quality_gap"].sum()) if not vendor_df.empty else 0,
    }

    return {
        "scored_transactions": filtered_df.reset_index(drop=True),
        "vendor_summary": vendor_df.reset_index(drop=True),
        "summary_metrics": summary_metrics,
        "tier_breakdown": tier_breakdown,
        "category_breakdown": category_breakdown,
        "monthly_summary": monthly_summary,
        "config": full_result["config"],
    }


def _render_sidebar(full_df: pd.DataFrame, default_config: dict[str, Any]) -> dict[str, Any]:
    """Render sidebar controls for data generation, business rules, and filters."""
    st.sidebar.title("Controls & Filters")

    # 1. Synthetic Dataset Controls
    with st.sidebar.expander("1. Synthetic Data & Ingestion", expanded=False):
        st.caption("Regenerate deterministic synthetic AP data and reload SQLite.")
        seed = st.number_input(
            "Random Seed",
            min_value=1,
            max_value=99999,
            value=int(st.session_state["dataset_seed"]),
            step=1,
        )
        n_invoices = st.slider(
            "Synthetic Invoice Count",
            min_value=100,
            max_value=1000,
            value=int(st.session_state["dataset_invoices"]),
            step=50,
        )
        if st.button("Regenerate Synthetic Dataset", width="stretch"):
            try:
                generated = generate_synthetic_dataset(
                    n_invoices=int(n_invoices),
                    seed=int(seed),
                    output_dir=DEFAULT_RAW_DIR,
                    save_csv=True,
                )
                load_dataframes_to_sqlite(
                    generated["vendors"],
                    generated["invoices"],
                    generated["payments"],
                    db_path=DEFAULT_DB_PATH,
                )
                st.session_state["dataset_seed"] = int(seed)
                st.session_state["dataset_invoices"] = int(n_invoices)
                st.session_state["data_version"] += 1
                st.cache_data.clear()
                st.success(f"Loaded {n_invoices} synthetic invoices (seed={seed}).")
                st.rerun()
            except (ValueError, DatabaseError) as exc:
                st.error(f"Data generation failed: {exc}")

        st.markdown("---")
        st.caption("Optional: Load custom CSV files (vendors, invoices, payments)")
        up_vendors = st.file_uploader("vendors.csv", type=["csv"], key="up_vendors")
        up_invoices = st.file_uploader("invoices.csv", type=["csv"], key="up_invoices")
        up_payments = st.file_uploader("payments.csv", type=["csv"], key="up_payments")
        if st.button("Load Uploaded CSVs into SQLite", width="stretch"):
            if not (up_vendors and up_invoices and up_payments):
                st.warning("Please upload all three CSV files before loading.")
            else:
                try:
                    v_df, i_df, p_df = read_ap_csvs(up_vendors, up_invoices, up_payments)
                    counts = load_dataframes_to_sqlite(v_df, i_df, p_df, db_path=DEFAULT_DB_PATH)
                    st.session_state["data_version"] += 1
                    st.cache_data.clear()
                    st.success(f"Loaded custom CSVs into SQLite: {counts}")
                    st.rerun()
                except (ValueError, DatabaseError, Exception) as exc:
                    st.error(f"Validation or load error: {exc}")

    # 2. Configurable Business Rules
    with st.sidebar.expander("2. Configurable Business Rules", expanded=False):
        cfg = copy.deepcopy(st.session_state["active_config"])
        rules = cfg["rules"]

        st.caption("Toggle control rules or tune thresholds below (updates immediately).")
        for rule_id, rule in rules.items():
            rule["enabled"] = st.checkbox(
                f"{rule_id} ({int(rule['points'])} pts)",
                value=bool(rule["enabled"]),
                help=rule["description"],
                key=f"chk_{rule_id}",
            )

        st.markdown("**Rule Thresholds**")
        if "DUP_SAME_AMOUNT_WINDOW" in rules:
            rules["DUP_SAME_AMOUNT_WINDOW"]["window_days"] = int(
                st.slider(
                    "Same-Amount Duplicate Window (Days)",
                    min_value=1,
                    max_value=30,
                    value=int(rules["DUP_SAME_AMOUNT_WINDOW"]["window_days"]),
                    key="rule_window_days",
                )
            )
        if "HIGH_VALUE_STAT_OUTLIER" in rules:
            rules["HIGH_VALUE_STAT_OUTLIER"]["hard_amount_threshold"] = float(
                st.number_input(
                    "Hard High-Value Threshold ($)",
                    min_value=5000.0,
                    max_value=500000.0,
                    value=float(rules["HIGH_VALUE_STAT_OUTLIER"]["hard_amount_threshold"]),
                    step=2500.0,
                    key="rule_hard_threshold",
                )
            )
            rules["HIGH_VALUE_STAT_OUTLIER"]["modified_z_threshold"] = float(
                st.slider(
                    "Category Modified Z-Score Threshold",
                    min_value=2.0,
                    max_value=6.0,
                    value=float(rules["HIGH_VALUE_STAT_OUTLIER"]["modified_z_threshold"]),
                    step=0.25,
                    key="rule_mod_z",
                )
            )
        if "HIGH_VALUE_NO_PO" in rules:
            rules["HIGH_VALUE_NO_PO"]["amount_threshold"] = float(
                st.number_input(
                    "Missing-PO Threshold ($)",
                    min_value=1000.0,
                    max_value=100000.0,
                    value=float(rules["HIGH_VALUE_NO_PO"]["amount_threshold"]),
                    step=1000.0,
                    key="rule_no_po_threshold",
                )
            )

        try:
            validated_cfg = validate_risk_config(cfg)
            if validated_cfg != st.session_state["active_config"]:
                st.session_state["active_config"] = validated_cfg
                st.rerun()
        except ConfigValidationError as exc:
            st.error(f"Invalid rule configuration: {exc}")

        if st.button("Reset Rules to Defaults", width="stretch"):
            st.session_state["active_config"] = copy.deepcopy(default_config)
            for key in list(st.session_state.keys()):
                if key.startswith("chk_") or key.startswith("rule_"):
                    del st.session_state[key]
            st.rerun()

    # 3. Transaction Filters
    st.sidebar.subheader("3. Transaction Filters")
    if full_df.empty:
        return {
            "date_range": None,
            "tiers": TIER_ORDER,
            "categories": [],
            "departments": [],
            "vendor_categories": [],
            "search_text": "",
        }

    parsed_dates = pd.to_datetime(full_df["invoice_date"]).dt.date
    min_dt, max_dt = parsed_dates.min(), parsed_dates.max()
    selected_dates = st.sidebar.date_input(
        "Invoice Date Range",
        value=(min_dt, max_dt),
        min_value=min_dt,
        max_value=max_dt,
    )

    selected_tiers = st.sidebar.multiselect(
        "Risk Tier",
        options=TIER_ORDER,
        default=TIER_ORDER,
    )

    all_control_cats = sorted(
        {
            cat.strip()
            for raw in full_df["control_categories"].dropna()
            for cat in str(raw).split(";")
            if cat.strip()
        }
    )
    selected_control_cats = st.sidebar.multiselect(
        "Control Category (optional filter)",
        options=all_control_cats,
        default=[],
    )

    all_depts = sorted(full_df["department"].dropna().unique().tolist())
    selected_depts = st.sidebar.multiselect("Department", options=all_depts, default=all_depts)

    all_vcats = sorted(full_df["vendor_category"].dropna().unique().tolist())
    selected_vcats = st.sidebar.multiselect("Vendor Category", options=all_vcats, default=all_vcats)

    search_text = st.sidebar.text_input("Search Invoice / Vendor", placeholder="e.g. INV-2026 or Northstar")

    return {
        "date_range": selected_dates,
        "tiers": selected_tiers,
        "categories": selected_control_cats,
        "departments": selected_depts,
        "vendor_categories": selected_vcats,
        "search_text": search_text,
    }


def _apply_filters(full_df: pd.DataFrame, filters: dict[str, Any]) -> pd.DataFrame:
    """Apply sidebar filters cleanly without mutating the source DataFrame."""
    if full_df.empty:
        return full_df.copy()

    mask = pd.Series(True, index=full_df.index)

    dr = filters["date_range"]
    if isinstance(dr, (tuple, list)) and len(dr) == 2:
        start_dt, end_dt = dr[0], dr[1]
        inv_dates = pd.to_datetime(full_df["invoice_date"]).dt.date
        mask &= (inv_dates >= start_dt) & (inv_dates <= end_dt)
    elif isinstance(dr, date):
        inv_dates = pd.to_datetime(full_df["invoice_date"]).dt.date
        mask &= inv_dates == dr

    if filters["tiers"]:
        mask &= full_df["risk_tier"].isin(filters["tiers"])
    else:
        mask &= False

    if filters["departments"]:
        mask &= full_df["department"].isin(filters["departments"])
    else:
        mask &= False

    if filters["vendor_categories"]:
        mask &= full_df["vendor_category"].isin(filters["vendor_categories"])
    else:
        mask &= False

    if filters["categories"]:
        selected_set = set(filters["categories"])
        mask &= full_df["control_categories"].apply(
            lambda val: bool(selected_set.intersection({c.strip() for c in str(val).split(";") if c.strip()}))
        )

    needle = filters["search_text"].strip().lower()
    if needle:
        mask &= (
            full_df["invoice_id"].astype(str).str.lower().str.contains(needle, na=False)
            | full_df["invoice_number"].astype(str).str.lower().str.contains(needle, na=False)
            | full_df["vendor_id"].astype(str).str.lower().str.contains(needle, na=False)
            | full_df["vendor_name"].astype(str).str.lower().str.contains(needle, na=False)
        )

    return full_df[mask].copy()


def _render_overview_tab(view_result: dict[str, Any]) -> None:
    """Render Executive Risk Overview KPIs and interactive Plotly visuals."""
    m = view_result["summary_metrics"]
    scored_df: pd.DataFrame = view_result["scored_transactions"]
    tier_df: pd.DataFrame = view_result["tier_breakdown"]
    cat_df: pd.DataFrame = view_result["category_breakdown"]
    monthly_df: pd.DataFrame = view_result["monthly_summary"]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Invoices Analyzed", f"{m['total_invoices']:,}")
    k2.metric("Total Billed Spend", f"${m['total_billed']:,.0f}")
    k3.metric("Flagged Transactions", f"{m['flagged_count']:,}", f"{m['flagged_pct']:.1f}% of scope")
    k4.metric("Flagged Exposure", f"${m['flagged_exposure']:,.0f}")
    k5.metric("Critical / High Risk", f"{m['critical_count']:,} / {m['high_count']:,}")
    k6.metric("Vendors w/ Gaps", f"{m['vendors_with_gaps']:,}")

    if scored_df.empty:
        st.info("No transactions match the current filter criteria.")
        return

    col_left, col_right = st.columns(2)

    with col_left:
        fig_tier = px.bar(
            tier_df,
            x="risk_tier",
            y="invoice_count",
            color="risk_tier",
            color_discrete_map=TIER_COLORS,
            custom_data=["total_amount", "pct_of_invoices"],
            title="Transaction Count by Risk Tier",
            labels={"risk_tier": "Risk Tier", "invoice_count": "Invoices"},
        )
        fig_tier.update_traces(
            hovertemplate="<b>%{x}</b><br>Invoices: %{y:,} (%{customdata[1]:.1f}%)<br>Exposure: $%{customdata[0]:,.2f}<extra></extra>"
        )
        fig_tier.update_layout(showlegend=False, margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_tier, width="stretch")

    with col_right:
        if not cat_df.empty:
            fig_cat = px.bar(
                cat_df.sort_values("flagged_exposure", ascending=True),
                x="flagged_exposure",
                y="category",
                orientation="h",
                custom_data=["flagged_invoices"],
                title="Flagged Dollar Exposure by Control Category",
                labels={"flagged_exposure": "Flagged Exposure ($)", "category": "Control Category"},
                color_discrete_sequence=["#2563EB"],
            )
            fig_cat.update_traces(
                hovertemplate="<b>%{y}</b><br>Exposure: $%{x:,.2f}<br>Flagged Invoices: %{customdata[0]:,}<extra></extra>"
            )
            fig_cat.update_layout(margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_cat, width="stretch")
        else:
            st.info("No control categories triggered in the filtered selection.")

    col_m1, col_m2 = st.columns(2)

    with col_m1:
        fig_month = go.Figure()
        fig_month.add_trace(
            go.Bar(
                x=monthly_df["invoice_month"],
                y=monthly_df["total_billed"],
                name="Total Billed ($)",
                marker_color="#94A3B8",
            )
        )
        fig_month.add_trace(
            go.Bar(
                x=monthly_df["invoice_month"],
                y=monthly_df["flagged_exposure"],
                name="Flagged Exposure ($)",
                marker_color="#EA580C",
            )
        )
        fig_month.update_layout(
            barmode="overlay",
            title="Monthly Spend vs. Flagged Risk Exposure",
            xaxis_title="Invoice Month",
            yaxis_title="Amount ($)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=55, b=20, l=20, r=20),
        )
        st.plotly_chart(fig_month, width="stretch")

    with col_m2:
        plot_df = scored_df.copy()
        plot_df["Flag Status"] = np.where(plot_df["is_flagged"].astype(bool), "Flagged", "Clean")
        fig_box = px.box(
            plot_df,
            x="vendor_category",
            y="amount",
            color="Flag Status",
            color_discrete_map={"Flagged": "#DC2626", "Clean": "#0284C7"},
            points="all",
            hover_data=["invoice_id", "vendor_name", "risk_score", "modified_z_score"],
            title="Invoice Amounts & Outliers by Vendor Category",
            labels={"vendor_category": "Vendor Category", "amount": "Invoice Amount ($)"},
        )
        fig_box.update_layout(margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_box, width="stretch")


def _render_transactions_tab(view_result: dict[str, Any]) -> None:
    """Render filterable transaction table and single-invoice explainability card."""
    scored_df: pd.DataFrame = view_result["scored_transactions"]
    if scored_df.empty:
        st.info("No transactions available for the active filter selection.")
        return

    flagged_only = st.checkbox("Show flagged transactions only", value=True)
    display_df = (
        scored_df[scored_df["is_flagged"].fillna(False).astype(bool)].copy()
        if flagged_only
        else scored_df.copy()
    )

    st.caption(f"Displaying {len(display_df):,} transaction(s) ordered by Risk Score descending.")

    if display_df.empty:
        st.success("No flagged transactions found in this filtered subset.")
        return

    table_cols = [
        "invoice_id", "invoice_number", "vendor_id", "vendor_name", "vendor_category",
        "department", "invoice_date", "amount", "approval_status", "po_number",
        "total_paid_amount", "risk_score", "risk_tier", "triggered_rules", "explanation",
    ]
    st.dataframe(
        display_df[table_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "amount": st.column_config.NumberColumn("Amount ($)", format="$%,.2f"),
            "total_paid_amount": st.column_config.NumberColumn("Paid ($)", format="$%,.2f"),
            "risk_score": st.column_config.ProgressColumn(
                "Risk Score", min_value=0, max_value=100, format="%d"
            ),
        },
    )

    st.markdown("---")
    st.subheader("Explainable Transaction Audit Inspector")
    selected_id = st.selectbox(
        "Select an Invoice ID to inspect its full control rationale:",
        options=display_df["invoice_id"].tolist(),
    )
    row = display_df[display_df["invoice_id"] == selected_id].iloc[0]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Invoice Details**")
        st.write(f"- **Invoice ID:** `{row['invoice_id']}` (Ext: `{row['invoice_number']}`)")
        st.write(f"- **Date / Due:** {row['invoice_date']} / {row['due_date']}")
        st.write(f"- **Amount:** ${float(row['amount']):,.2f} ({row['currency']})")
        st.write(f"- **Department:** {row['department']}")
        st.write(f"- **PO Number:** {row['po_number'] or 'Missing'}")
        st.write(f"- **Approval:** {row['approval_status']} (Approver: {row['approver_id'] or 'Missing'})")
        st.write(f"- **Submitted By:** {row['submitted_by']}")

    with c2:
        st.markdown("**Payment Settlement Summary**")
        st.write(f"- **Active Payments:** {int(row['active_payment_count'])} (Total rows: {int(row['payment_count'])})")
        st.write(f"- **Total Paid:** ${float(row['total_paid_amount']):,.2f}")
        st.write(f"- **Payment IDs:** {row['payment_ids'] or 'Unpaid / Open'}")
        st.write(f"- **Methods:** {row['payment_methods'] or 'N/A'}")
        st.write(f"- **Statuses:** {row['payment_statuses'] or 'N/A'}")
        st.write(f"- **Released By:** {row['released_by_list'] or 'N/A'}")

    with c3:
        st.markdown("**Vendor Master & Category Baseline**")
        st.write(f"- **Vendor:** {row['vendor_name']} (`{row['vendor_id']}`)")
        st.write(f"- **Status:** {row['vendor_status']} | **Category:** {row['vendor_category']}")
        st.write(f"- **Tax ID:** {row['vendor_tax_id'] or 'MISSING'}")
        st.write(f"- **Bank Last4:** {row['vendor_bank_last4'] or 'MISSING'}")
        st.write(f"- **Email:** {row['vendor_email'] or 'MISSING'}")
        st.write(
            f"- **Category Median / Mod-Z:** ${float(row['category_median']):,.2f} / "
            f"{float(row['modified_z_score']):.2f}"
        )

    st.markdown(
        f"**Risk Assessment:** Score **{int(row['risk_score'])} / 100** "
        f"(Raw sum: {int(row['raw_risk_score'])}) — Tier: **{row['risk_tier']}**"
    )
    breakdown = row["rule_breakdown"]
    if breakdown:
        st.dataframe(pd.DataFrame(breakdown), width="stretch", hide_index=True)
    else:
        st.success("No control rules were triggered for this transaction.")


def _render_vendor_tab(view_result: dict[str, Any]) -> None:
    """Render Vendor Master Data Quality scorecard and risk exposure charts."""
    vendor_df: pd.DataFrame = view_result["vendor_summary"]
    if vendor_df.empty:
        st.info("No vendors match the current filter selection.")
        return

    missing_tax = int(vendor_df["tax_id"].isna().sum())
    missing_bank = int(vendor_df["bank_account_last4"].isna().sum())
    missing_email = int(vendor_df["email"].isna().sum())
    non_active = int((vendor_df["status"] != "Active").sum())

    v1, v2, v3, v4, v5 = st.columns(5)
    v1.metric("Vendors in Scope", f"{len(vendor_df):,}")
    v2.metric("Missing Tax ID", f"{missing_tax:,}")
    v3.metric("Missing Bank Last4", f"{missing_bank:,}")
    v4.metric("Missing Email", f"{missing_email:,}")
    v5.metric("Inactive / Pending", f"{non_active:,}")

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        top_vendors = (
            vendor_df[vendor_df["flagged_exposure"] > 0]
            .sort_values("flagged_exposure", ascending=False)
            .head(10)
        )
        if not top_vendors.empty:
            fig_v = px.bar(
                top_vendors.sort_values("flagged_exposure", ascending=True),
                x="flagged_exposure",
                y="vendor_name",
                orientation="h",
                color="max_risk_score",
                color_continuous_scale="OrRd",
                hover_data=["vendor_id", "status", "flagged_invoice_count", "missing_field_count"],
                title="Top 10 Vendors by Flagged Dollar Exposure",
                labels={
                    "flagged_exposure": "Flagged Exposure ($)",
                    "vendor_name": "Vendor",
                    "max_risk_score": "Max Risk Score",
                },
            )
            fig_v.update_layout(margin=dict(t=45, b=20, l=20, r=20))
            st.plotly_chart(fig_v, width="stretch")
        else:
            st.info("No vendors currently have flagged exposure.")

    with col_v2:
        dq_summary = pd.DataFrame(
            [
                {"Check": "Tax ID Present", "Vendors": len(vendor_df) - missing_tax, "Status": "Complete"},
                {"Check": "Tax ID Present", "Vendors": missing_tax, "Status": "Missing"},
                {"Check": "Bank Last4 Present", "Vendors": len(vendor_df) - missing_bank, "Status": "Complete"},
                {"Check": "Bank Last4 Present", "Vendors": missing_bank, "Status": "Missing"},
                {"Check": "Billing Email Present", "Vendors": len(vendor_df) - missing_email, "Status": "Complete"},
                {"Check": "Billing Email Present", "Vendors": missing_email, "Status": "Missing"},
                {"Check": "Vendor Status Active", "Vendors": len(vendor_df) - non_active, "Status": "Complete"},
                {"Check": "Vendor Status Active", "Vendors": non_active, "Status": "Missing"},
            ]
        )
        fig_dq = px.bar(
            dq_summary,
            x="Check",
            y="Vendors",
            color="Status",
            color_discrete_map={"Complete": "#16A34A", "Missing": "#DC2626"},
            title="Vendor Master Completeness & Status Controls",
            barmode="stack",
        )
        fig_dq.update_layout(margin=dict(t=45, b=20, l=20, r=20))
        st.plotly_chart(fig_dq, width="stretch")

    st.subheader("Vendor Master Scorecard")
    st.dataframe(
        vendor_df.sort_values(
            by=["flagged_exposure", "missing_field_count", "total_billed"],
            ascending=[False, False, False],
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "total_billed": st.column_config.NumberColumn("Total Billed ($)", format="$%,.2f"),
            "total_paid": st.column_config.NumberColumn("Total Paid ($)", format="$%,.2f"),
            "flagged_exposure": st.column_config.NumberColumn("Flagged Exposure ($)", format="$%,.2f"),
        },
    )


def _render_sql_rules_tab(active_config: dict[str, Any]) -> None:
    """Display and execute named SQL queries live against SQLite plus active rule catalog."""
    st.subheader("Live SQLite Analytics Query Explorer")
    st.caption("Queries loaded directly from `sql/analytics_queries.sql` and executed against `data/db/ap_controls.db`.")

    queries = load_named_queries()
    query_names = list(queries.keys())
    selected_q = st.selectbox("Select Named SQL Query", options=query_names, index=1 if len(query_names) > 1 else 0)

    st.code(queries[selected_q], language="sql")

    rules = active_config["rules"]
    params: dict[str, Any] = {}
    if ":window_days" in queries[selected_q]:
        params["window_days"] = int(rules["DUP_SAME_AMOUNT_WINDOW"]["window_days"])
    if ":hard_threshold" in queries[selected_q]:
        params["hard_threshold"] = float(rules["HIGH_VALUE_STAT_OUTLIER"]["hard_amount_threshold"])
    if ":no_po_threshold" in queries[selected_q]:
        params["no_po_threshold"] = float(rules["HIGH_VALUE_NO_PO"]["amount_threshold"])
    if ":tolerance" in queries[selected_q]:
        params["tolerance"] = float(rules["OVERPAYMENT_OR_SPLIT_EXCESS"]["tolerance"])

    try:
        q_df = run_named_query(selected_q, db_path=DEFAULT_DB_PATH, params=params)
        st.write(f"Query returned **{len(q_df):,}** row(s).")
        st.dataframe(q_df, width="stretch", hide_index=True)
    except (DatabaseError, KeyError, FileNotFoundError) as exc:
        st.error(f"SQL execution error: {exc}")

    st.markdown("---")
    st.subheader("Active Business Rules & Risk Tier Thresholds")
    rules_rows = [
        {
            "Rule ID": r_id,
            "Enabled": r["enabled"],
            "Category": r["category"],
            "Severity": r["severity"],
            "Points": r["points"],
            "Description": r["description"],
        }
        for r_id, r in rules.items()
    ]
    st.dataframe(pd.DataFrame(rules_rows), width="stretch", hide_index=True)
    tiers = active_config["risk_tiers"]
    st.caption(
        f"Tier Cutoffs -> No Issues Flagged: 0 | Low: 1-{tiers['low_max']} | "
        f"Medium: {tiers['low_max'] + 1}-{tiers['medium_max']} | "
        f"High: {tiers['medium_max'] + 1}-{tiers['high_max']} | "
        f"Critical: {tiers['high_max'] + 1}-100"
    )


def _render_report_tab(view_result: dict[str, Any], filter_context: str) -> None:
    """Render report preview and downloadable report/CSV artifacts."""
    st.subheader("Downloadable Risk Assessment Deliverables")

    md_text = build_markdown_report(view_result, filter_context=filter_context)
    html_text = build_html_report(view_result, filter_context=filter_context)
    flagged_csv = export_flagged_csv(view_result["scored_transactions"])
    full_csv = export_full_csv(view_result["scored_transactions"])

    d1, d2, d3, d4 = st.columns(4)
    d1.download_button(
        label="Download Report (.md)",
        data=md_text.encode("utf-8"),
        file_name="risk_assessment_report.md",
        mime="text/markdown",
        width="stretch",
    )
    d2.download_button(
        label="Download Report (.html)",
        data=html_text.encode("utf-8"),
        file_name="risk_assessment_report.html",
        mime="text/html",
        width="stretch",
    )
    d3.download_button(
        label="Download Flagged (.csv)",
        data=flagged_csv,
        file_name="flagged_transactions.csv",
        mime="text/csv",
        width="stretch",
    )
    d4.download_button(
        label="Download Full Scored (.csv)",
        data=full_csv,
        file_name="full_scored_transactions.csv",
        mime="text/csv",
        width="stretch",
    )

    with st.expander("Preview Markdown Risk Assessment Report", expanded=True):
        st.markdown(md_text)


def main() -> None:
    """Main Streamlit dashboard application entrypoint."""
    st.set_page_config(
        page_title="Business Process Risk & Internal Controls Analytics",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("Business Process Risk and Internal Controls Analytics")
    st.info(
        "**Synthetic Data & Audit Notice:** All transactions and vendor records shown here are **100% synthetic** "
        "for demonstration purposes. Flagged items highlight potential financial irregularities, data-quality gaps, "
        "or internal control exceptions for human audit review — they do **not** represent confirmed fraud."
    )

    try:
        default_config = load_risk_config()
    except (FileNotFoundError, ConfigValidationError) as exc:
        st.error(f"Failed to load risk rules configuration: {exc}")
        st.stop()

    _init_session_state(default_config)

    try:
        ensure_database_ready(
            db_path=DEFAULT_DB_PATH,
            raw_dir=DEFAULT_RAW_DIR,
            default_invoices=int(st.session_state["dataset_invoices"]),
            default_seed=int(st.session_state["dataset_seed"]),
        )
        full_result = _cached_evaluate(
            st.session_state["active_config"],
            int(st.session_state["data_version"]),
        )
    except Exception as exc:
        st.error(f"Application initialization or SQLite analytics error: {exc}")
        st.stop()

    full_df = full_result["scored_transactions"]
    filters = _render_sidebar(full_df, default_config)
    filtered_df = _apply_filters(full_df, filters)
    view_result = _compute_filtered_analysis(
        full_result=full_result,
        filtered_df=filtered_df,
        search_text=filters["search_text"],
        selected_vendor_categories=filters["vendor_categories"],
    )

    filter_context = (
        f"Showing {len(filtered_df):,} of {len(full_df):,} invoices | "
        f"Tiers: {', '.join(filters['tiers']) if filters['tiers'] else 'None'}"
    )
    st.caption(filter_context)

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Executive Risk Overview",
            "Flagged Transactions & Explainability",
            "Vendor Master & Data Quality",
            "SQL Analytics & Rules",
            "Risk Assessment Report",
        ]
    )

    with tab1:
        _render_overview_tab(view_result)
    with tab2:
        _render_transactions_tab(view_result)
    with tab3:
        _render_vendor_tab(view_result)
    with tab4:
        _render_sql_rules_tab(st.session_state["active_config"])
    with tab5:
        _render_report_tab(view_result, filter_context=filter_context)


if __name__ == "__main__":
    main()
