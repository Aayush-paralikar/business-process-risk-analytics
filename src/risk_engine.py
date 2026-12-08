"""Explainable business risk evaluation engine combining SQLite analytics and NumPy statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config_loader import classify_risk_tier, load_risk_config, validate_risk_config
from src.database import DEFAULT_DB_PATH, run_named_query

SEVERITY_ORDER = {"Critical": 4, "High": 3, "Medium": 2, "Low": 1, "None": 0}


def _compute_category_outlier_stats(
    df: pd.DataFrame,
    modified_z_threshold: float,
    iqr_multiplier: float,
    min_category_samples: int,
    hard_amount_threshold: float,
) -> pd.DataFrame:
    """Compute per-category robust outlier metrics (Median, MAD Modified Z-score, IQR fence)."""
    result = pd.DataFrame(index=df.index)
    result["category_median"] = np.nan
    result["category_mad"] = np.nan
    result["iqr_upper_fence"] = np.nan
    result["modified_z_score"] = 0.0
    result["is_stat_outlier"] = False
    result["is_hard_threshold_outlier"] = df["amount"] >= hard_amount_threshold

    for _, grp in df.groupby("vendor_category", sort=False):
        idx = grp.index
        amounts = grp["amount"].to_numpy(dtype=float)
        n_samples = len(amounts)
        median = float(np.median(amounts))
        mad = float(np.median(np.abs(amounts - median)))
        q1 = float(np.percentile(amounts, 25))
        q3 = float(np.percentile(amounts, 75))
        iqr = q3 - q1
        iqr_fence = q3 + iqr_multiplier * iqr

        result.loc[idx, "category_median"] = round(median, 2)
        result.loc[idx, "category_mad"] = round(mad, 2)
        result.loc[idx, "iqr_upper_fence"] = round(iqr_fence, 2)

        if n_samples < min_category_samples:
            continue

        if mad > 0:
            mod_z = 0.6745 * (amounts - median) / mad
        else:
            std = float(np.std(amounts, ddof=1)) if n_samples > 1 else 0.0
            scale = std if std > 0 else max(median * 0.25, 1.0)
            mod_z = np.where(amounts > median, (amounts - median) / scale, 0.0)

        result.loc[idx, "modified_z_score"] = np.round(mod_z, 2)
        stat_flag = (mod_z >= modified_z_threshold) & (amounts > iqr_fence)
        result.loc[idx, "is_stat_outlier"] = stat_flag

    result["is_high_value_outlier"] = result["is_stat_outlier"] | result["is_hard_threshold_outlier"]
    return result


def evaluate_transactions(
    db_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run SQL analytics and configurable business rules to produce explainable risk scores."""
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    active_config = validate_risk_config(config) if config is not None else load_risk_config()
    rules = active_config["rules"]
    risk_tiers = active_config["risk_tiers"]

    base_df = run_named_query("transaction_audit_base", db_path=target_db)
    vendor_summary_sql = run_named_query("vendor_master_summary", db_path=target_db)

    if base_df.empty:
        return {
            "scored_transactions": base_df,
            "vendor_summary": vendor_summary_sql,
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
                "vendors_with_gaps": 0,
            },
            "category_breakdown": pd.DataFrame(),
            "tier_breakdown": pd.DataFrame(),
            "sql_snapshots": {},
            "config": active_config,
        }

    # Ensure clean numeric and string types from SQLite
    base_df["amount"] = pd.to_numeric(base_df["amount"], errors="coerce").fillna(0.0)
    base_df["total_paid_amount"] = pd.to_numeric(base_df["total_paid_amount"], errors="coerce").fillna(0.0)
    base_df["active_payment_count"] = pd.to_numeric(base_df["active_payment_count"], errors="coerce").fillna(0).astype(int)

    # Execute SQL detection queries with configured rule parameters
    dup_window_days = int(rules.get("DUP_SAME_AMOUNT_WINDOW", {}).get("window_days", 7))
    hard_threshold = float(rules.get("HIGH_VALUE_STAT_OUTLIER", {}).get("hard_amount_threshold", 50000.0))
    no_po_threshold = float(rules.get("HIGH_VALUE_NO_PO", {}).get("amount_threshold", 15000.0))
    overpay_tolerance = float(rules.get("OVERPAYMENT_OR_SPLIT_EXCESS", {}).get("tolerance", 0.01))

    dup_exact_df = run_named_query("duplicate_exact_invoices", db_path=target_db)
    dup_window_df = run_named_query(
        "duplicate_same_amount_window",
        db_path=target_db,
        params={"window_days": dup_window_days},
    )
    unapproved_df = run_named_query("unapproved_payments", db_path=target_db)
    high_val_sql_df = run_named_query(
        "high_value_candidates",
        db_path=target_db,
        params={"hard_threshold": hard_threshold, "no_po_threshold": no_po_threshold},
    )
    missing_vendor_df = run_named_query("missing_vendor_information", db_path=target_db)
    inactive_vendor_df = run_named_query("inactive_vendor_transactions", db_path=target_db)
    overpay_df = run_named_query(
        "overpayments_and_split_excess",
        db_path=target_db,
        params={"tolerance": overpay_tolerance},
    )
    sod_df = run_named_query("segregation_of_duties_gaps", db_path=target_db)
    monthly_df = run_named_query("monthly_spend_summary", db_path=target_db)

    # Index SQL findings by invoice_id for O(1) lookup during explainable scoring
    exact_dup_map = {
        row["invoice_id"]: row for _, row in dup_exact_df.iterrows()
    }
    window_dup_map = {
        row["invoice_id"]: row for _, row in dup_window_df.iterrows()
    }
    unapproved_map: dict[str, list[dict[str, Any]]] = {}
    for _, row in unapproved_df.iterrows():
        unapproved_map.setdefault(row["invoice_id"], []).append(dict(row))

    inactive_set = set(inactive_vendor_df["invoice_id"].tolist())
    overpay_map = {
        row["invoice_id"]: row for _, row in overpay_df.iterrows()
    }
    sod_map = {
        row["invoice_id"]: row for _, row in sod_df.iterrows()
    }

    # NumPy statistical outlier computation per vendor category
    stat_cfg = rules.get("HIGH_VALUE_STAT_OUTLIER", {})
    outlier_df = _compute_category_outlier_stats(
        base_df,
        modified_z_threshold=float(stat_cfg.get("modified_z_threshold", 3.5)),
        iqr_multiplier=float(stat_cfg.get("iqr_multiplier", 2.0)),
        min_category_samples=int(stat_cfg.get("min_category_samples", 5)),
        hard_amount_threshold=hard_threshold,
    )
    enriched_df = pd.concat([base_df, outlier_df], axis=1)

    # Evaluate every transaction against enabled rules
    scored_records: list[dict[str, Any]] = []
    category_counts: dict[str, dict[str, Any]] = {}

    def is_blank(val: Any) -> bool:
        return val is None or (isinstance(val, float) and np.isnan(val)) or str(val).strip() == ""

    for _, row in enriched_df.iterrows():
        inv_id = str(row["invoice_id"])
        amt = float(row["amount"])
        triggered: list[dict[str, Any]] = []

        def add_trigger(rule_id: str, reason: str) -> None:
            rule = rules.get(rule_id)
            if not rule or not rule.get("enabled", False):
                return
            pts = int(round(float(rule["points"])))
            triggered.append(
                {
                    "rule_id": rule_id,
                    "category": rule["category"],
                    "severity": rule["severity"],
                    "points": pts,
                    "reason": f"{reason} [+{pts} pts]",
                }
            )

        # 1. Duplicate exact invoice number
        if inv_id in exact_dup_map:
            d = exact_dup_map[inv_id]
            add_trigger(
                "DUP_EXACT_INVOICE_NUMBER",
                f"External invoice number '{row['invoice_number']}' appears {int(d['duplicate_group_count'])} times "
                f"for vendor {row['vendor_name']} ({row['vendor_id']}).",
            )

        # 2. Duplicate same amount within day window (distinct invoice numbers)
        if inv_id in window_dup_map:
            w = window_dup_map[inv_id]
            add_trigger(
                "DUP_SAME_AMOUNT_WINDOW",
                f"Billed amount ${amt:,.2f} matches invoice(s) {w['matching_invoice_ids']} "
                f"for {row['vendor_name']} within {int(w['min_days_apart'])} day(s) "
                f"(configured window: {dup_window_days} days).",
            )

        # 3. Payment without valid approval
        if inv_id in unapproved_map:
            pay_items = unapproved_map[inv_id]
            pay_ids = ", ".join(p["payment_id"] for p in pay_items)
            pay_total = sum(float(p["payment_amount"]) for p in pay_items)
            apr_text = row["approver_id"] if not is_blank(row["approver_id"]) else "missing"
            add_trigger(
                "PAYMENT_WITHOUT_APPROVAL",
                f"Active payment(s) [{pay_ids}] totaling ${pay_total:,.2f} were released while "
                f"approval_status='{row['approval_status']}' and approver_id={apr_text}.",
            )

        # 4. High-value statistical or hard-threshold outlier
        if bool(row["is_high_value_outlier"]):
            reasons_parts: list[str] = []
            if bool(row["is_stat_outlier"]):
                reasons_parts.append(
                    f"Modified Z-score={float(row['modified_z_score']):.2f} above '{row['vendor_category']}' "
                    f"median ${float(row['category_median']):,.2f} and IQR fence ${float(row['iqr_upper_fence']):,.2f}"
                )
            if bool(row["is_hard_threshold_outlier"]):
                reasons_parts.append(f"exceeds absolute threshold ${hard_threshold:,.2f}")
            add_trigger(
                "HIGH_VALUE_STAT_OUTLIER",
                f"Invoice amount ${amt:,.2f} flagged as high-value outlier ({'; '.join(reasons_parts)}).",
            )

        # 5. High-value invoice missing purchase order
        if amt >= no_po_threshold and is_blank(row["po_number"]):
            add_trigger(
                "HIGH_VALUE_NO_PO",
                f"Invoice amount ${amt:,.2f} meets/exceeds ${no_po_threshold:,.2f} threshold without a PO number.",
            )

        # 6. Missing vendor master data fields
        if is_blank(row["vendor_tax_id"]):
            add_trigger(
                "MISSING_VENDOR_TAX_ID",
                f"Vendor {row['vendor_id']} ({row['vendor_name']}) is missing a Tax ID.",
            )
        if is_blank(row["vendor_bank_last4"]):
            add_trigger(
                "MISSING_VENDOR_BANK",
                f"Vendor {row['vendor_id']} ({row['vendor_name']}) is missing bank account verification digits.",
            )
        if is_blank(row["vendor_email"]):
            add_trigger(
                "MISSING_VENDOR_EMAIL",
                f"Vendor {row['vendor_id']} ({row['vendor_name']}) is missing a billing contact email.",
            )

        # 7. Inactive or Pending Review vendor activity
        if inv_id in inactive_set:
            add_trigger(
                "INACTIVE_VENDOR_ACTIVITY",
                f"Transaction recorded against vendor {row['vendor_id']} whose status is '{row['vendor_status']}'.",
            )

        # 8. Overpayment / split-payment excess
        if inv_id in overpay_map:
            ov = overpay_map[inv_id]
            add_trigger(
                "OVERPAYMENT_OR_SPLIT_EXCESS",
                f"Total active payments (${float(ov['total_paid_amount']):,.2f} across "
                f"{int(ov['active_payment_count'])} payment(s)) exceed billed invoice amount "
                f"(${amt:,.2f}) by ${float(ov['excess_amount']):,.2f}.",
            )

        # 9. Segregation of duties
        if inv_id in sod_map:
            s = sod_map[inv_id]
            roles = []
            if int(s["self_approved"]) == 1:
                roles.append("submitter == approver")
            if int(s["self_released"]) == 1:
                roles.append("submitter == payment releaser")
            add_trigger(
                "SELF_APPROVAL_SOD",
                f"Potential segregation-of-duties conflict for actor '{row['submitted_by']}' ({', '.join(roles)}).",
            )

        raw_score = sum(t["points"] for t in triggered)
        risk_score = int(min(100, raw_score))
        risk_tier = classify_risk_tier(risk_score, risk_tiers)
        is_flagged = len(triggered) > 0

        if triggered:
            highest_sev = max(triggered, key=lambda item: SEVERITY_ORDER[item["severity"]])["severity"]
            rule_ids_str = "; ".join(t["rule_id"] for t in triggered)
            categories_list = list(dict.fromkeys(t["category"] for t in triggered))
            categories_str = "; ".join(categories_list)
            explanation = " | ".join(t["reason"] for t in triggered)
            for cat in categories_list:
                entry = category_counts.setdefault(
                    cat, {"category": cat, "flagged_invoices": 0, "flagged_exposure": 0.0}
                )
                entry["flagged_invoices"] += 1
                entry["flagged_exposure"] += amt
        else:
            highest_sev = "None"
            rule_ids_str = ""
            categories_str = ""
            explanation = "No configured control rule exceptions detected."

        rec = dict(row)
        rec.update(
            {
                "raw_risk_score": raw_score,
                "risk_score": risk_score,
                "risk_tier": risk_tier,
                "is_flagged": is_flagged,
                "triggered_rule_count": len(triggered),
                "triggered_rules": rule_ids_str,
                "control_categories": categories_str,
                "highest_severity": highest_sev,
                "explanation": explanation,
                "rule_breakdown": triggered,
            }
        )
        scored_records.append(rec)

    scored_df = pd.DataFrame(scored_records).sort_values(
        by=["risk_score", "amount", "invoice_date"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    # Enrich vendor_summary with risk engine outputs
    scored_df["_flagged_amount"] = np.where(scored_df["is_flagged"].astype(bool), scored_df["amount"], 0.0)
    vendor_risk_agg = (
        scored_df.groupby("vendor_id", as_index=False)
        .agg(
            flagged_invoice_count=("is_flagged", "sum"),
            flagged_exposure=("_flagged_amount", "sum"),
            max_risk_score=("risk_score", "max"),
            avg_risk_score=("risk_score", "mean"),
        )
    )
    scored_df = scored_df.drop(columns=["_flagged_amount"])
    vendor_summary = vendor_summary_sql.merge(vendor_risk_agg, on="vendor_id", how="left")
    vendor_summary["flagged_invoice_count"] = vendor_summary["flagged_invoice_count"].fillna(0).astype(int)
    vendor_summary["flagged_exposure"] = vendor_summary["flagged_exposure"].fillna(0.0).round(2)
    vendor_summary["max_risk_score"] = vendor_summary["max_risk_score"].fillna(0).astype(int)
    vendor_summary["avg_risk_score"] = vendor_summary["avg_risk_score"].fillna(0.0).round(1)
    vendor_summary["has_data_quality_gap"] = (
        (vendor_summary["missing_field_count"] > 0) | (vendor_summary["status"] != "Active")
    )

    # Tier breakdown
    tier_order = ["Critical", "High", "Medium", "Low", "No Issues Flagged"]
    tier_rows = []
    for tier in tier_order:
        sub = scored_df[scored_df["risk_tier"] == tier]
        tier_rows.append(
            {
                "risk_tier": tier,
                "invoice_count": int(len(sub)),
                "total_amount": round(float(sub["amount"].sum()), 2),
                "pct_of_invoices": round(100.0 * len(sub) / len(scored_df), 1),
            }
        )
    tier_breakdown = pd.DataFrame(tier_rows)

    category_breakdown = (
        pd.DataFrame(list(category_counts.values()))
        if category_counts
        else pd.DataFrame(columns=["category", "flagged_invoices", "flagged_exposure"])
    )
    if not category_breakdown.empty:
        category_breakdown["flagged_exposure"] = category_breakdown["flagged_exposure"].round(2)
        category_breakdown = category_breakdown.sort_values(
            by=["flagged_invoices", "flagged_exposure"], ascending=[False, False]
        ).reset_index(drop=True)

    flagged_df = scored_df[scored_df["is_flagged"]]
    summary_metrics = {
        "total_invoices": int(len(scored_df)),
        "total_billed": round(float(scored_df["amount"].sum()), 2),
        "total_paid": round(float(scored_df["total_paid_amount"].sum()), 2),
        "flagged_count": int(len(flagged_df)),
        "flagged_pct": round(100.0 * len(flagged_df) / len(scored_df), 1),
        "flagged_exposure": round(float(flagged_df["amount"].sum()), 2),
        "critical_count": int((scored_df["risk_tier"] == "Critical").sum()),
        "high_count": int((scored_df["risk_tier"] == "High").sum()),
        "medium_count": int((scored_df["risk_tier"] == "Medium").sum()),
        "low_count": int((scored_df["risk_tier"] == "Low").sum()),
        "clean_count": int((scored_df["risk_tier"] == "No Issues Flagged").sum()),
        "vendors_with_gaps": int(vendor_summary["has_data_quality_gap"].sum()),
    }

    return {
        "scored_transactions": scored_df,
        "vendor_summary": vendor_summary,
        "summary_metrics": summary_metrics,
        "category_breakdown": category_breakdown,
        "tier_breakdown": tier_breakdown,
        "monthly_summary": monthly_df,
        "sql_snapshots": {
            "duplicate_exact_invoices": dup_exact_df,
            "duplicate_same_amount_window": dup_window_df,
            "unapproved_payments": unapproved_df,
            "high_value_candidates": high_val_sql_df,
            "missing_vendor_information": missing_vendor_df,
            "inactive_vendor_transactions": inactive_vendor_df,
            "overpayments_and_split_excess": overpay_df,
            "segregation_of_duties_gaps": sod_df,
        },
        "config": active_config,
    }
