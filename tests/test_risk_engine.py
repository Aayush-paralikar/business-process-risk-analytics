"""Tests for configurable risk rules validation and explainable risk scoring."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src.config_loader import ConfigValidationError, classify_risk_tier, load_risk_config, validate_risk_config
from src.database import load_dataframes_to_sqlite
from src.risk_engine import evaluate_transactions


def _build_controlled_fixture_db(tmp_path):
    """Create a deterministic micro-dataset isolating every control rule."""
    vendors = pd.DataFrame(
        [
            {
                "vendor_id": "V-CLEAN",
                "vendor_name": "Clean Vendor Inc",
                "tax_id": "11-1111111",
                "bank_account_last4": "1234",
                "email": "ap@clean.example.test",
                "category": "Office Supplies",
                "status": "Active",
                "country": "USA",
                "created_date": "2024-01-01",
            },
            {
                "vendor_id": "V-GAPS",
                "vendor_name": "Missing Info Vendor",
                "tax_id": None,
                "bank_account_last4": None,
                "email": None,
                "category": "Office Supplies",
                "status": "Inactive",
                "country": "USA",
                "created_date": "2024-02-01",
            },
        ]
    )

    # 6 normal Office Supplies invoices around $300-$420 to establish statistical baseline
    invoices = []
    payments = []
    for idx, amt in enumerate([310.0, 340.0, 355.0, 380.0, 395.0, 410.0], start=1):
        inv_id = f"INV-NORM-{idx}"
        invoices.append(
            {
                "invoice_id": inv_id,
                "invoice_number": f"N-{idx}",
                "vendor_id": "V-CLEAN",
                "department": "Operations",
                "invoice_date": f"2026-03-{10 + idx:02d}",
                "due_date": "2026-04-20",
                "amount": amt,
                "currency": "USD",
                "po_number": f"PO-{idx}",
                "approval_status": "Approved",
                "approver_id": "APR-1",
                "description": "Normal supplies",
                "submitted_by": "EMP-1",
            }
        )
        payments.append(
            {
                "payment_id": f"PAY-NORM-{idx}",
                "invoice_id": inv_id,
                "payment_date": f"2026-03-{20 + idx:02d}",
                "payment_amount": amt,
                "payment_method": "ACH",
                "payment_status": "Settled",
                "released_by": "FIN-1",
            }
        )

    # Exact duplicate invoice number pair
    for idx, inv_dt in [(1, "2026-04-01"), (2, "2026-04-05")]:
        inv_id = f"INV-EXACTDUP-{idx}"
        invoices.append(
            {
                "invoice_id": inv_id,
                "invoice_number": "DUP-999",
                "vendor_id": "V-CLEAN",
                "department": "Operations",
                "invoice_date": inv_dt,
                "due_date": "2026-05-01",
                "amount": 360.0,
                "currency": "USD",
                "po_number": "PO-DUP",
                "approval_status": "Approved",
                "approver_id": "APR-1",
                "description": "Exact duplicate test",
                "submitted_by": "EMP-2",
            }
        )
        payments.append(
            {
                "payment_id": f"PAY-EXACTDUP-{idx}",
                "invoice_id": inv_id,
                "payment_date": "2026-04-10",
                "payment_amount": 360.0,
                "payment_method": "ACH",
                "payment_status": "Settled",
                "released_by": "FIN-1",
            }
        )

    # Same-amount within window (distinct invoice numbers, 3 days apart)
    for idx, inv_dt, ext_num in [(1, "2026-05-01", "WIN-100"), (2, "2026-05-04", "WIN-100A")]:
        inv_id = f"INV-WINDUP-{idx}"
        invoices.append(
            {
                "invoice_id": inv_id,
                "invoice_number": ext_num,
                "vendor_id": "V-CLEAN",
                "department": "Finance",
                "invoice_date": inv_dt,
                "due_date": "2026-06-01",
                "amount": 512.34,
                "currency": "USD",
                "po_number": "PO-WIN",
                "approval_status": "Approved",
                "approver_id": "APR-2",
                "description": "Window duplicate test",
                "submitted_by": "EMP-3",
            }
        )
        payments.append(
            {
                "payment_id": f"PAY-WINDUP-{idx}",
                "invoice_id": inv_id,
                "payment_date": "2026-05-12",
                "payment_amount": 512.34,
                "payment_method": "ACH",
                "payment_status": "Settled",
                "released_by": "FIN-2",
            }
        )

    # Unapproved payment
    invoices.append(
        {
            "invoice_id": "INV-UNAPPROVED",
            "invoice_number": "UNAP-1",
            "vendor_id": "V-CLEAN",
            "department": "Engineering",
            "invoice_date": "2026-06-01",
            "due_date": "2026-06-30",
            "amount": 420.0,
            "currency": "USD",
            "po_number": "PO-U1",
            "approval_status": "Pending",
            "approver_id": None,
            "description": "Unapproved payment test",
            "submitted_by": "EMP-4",
        }
    )
    payments.append(
        {
            "payment_id": "PAY-UNAPPROVED",
            "invoice_id": "INV-UNAPPROVED",
            "payment_date": "2026-06-05",
            "payment_amount": 420.0,
            "payment_method": "Wire",
            "payment_status": "Settled",
            "released_by": "FIN-1",
        }
    )

    # High-value statistical outlier + missing PO
    invoices.append(
        {
            "invoice_id": "INV-OUTLIER",
            "invoice_number": "OUT-1",
            "vendor_id": "V-CLEAN",
            "department": "Marketing",
            "invoice_date": "2026-06-15",
            "due_date": "2026-07-15",
            "amount": 22000.0,
            "currency": "USD",
            "po_number": None,
            "approval_status": "Approved",
            "approver_id": "APR-1",
            "description": "High value missing PO outlier",
            "submitted_by": "EMP-5",
        }
    )
    payments.append(
        {
            "payment_id": "PAY-OUTLIER",
            "invoice_id": "INV-OUTLIER",
            "payment_date": "2026-06-20",
            "payment_amount": 22000.0,
            "payment_method": "Wire",
            "payment_status": "Settled",
            "released_by": "FIN-1",
        }
    )

    # Inactive vendor + all missing vendor fields (should cap at 100 and classify Critical)
    invoices.append(
        {
            "invoice_id": "INV-VGAPS",
            "invoice_number": "VG-1",
            "vendor_id": "V-GAPS",
            "department": "HR",
            "invoice_date": "2026-07-01",
            "due_date": "2026-07-31",
            "amount": 400.0,
            "currency": "USD",
            "po_number": "PO-VG",
            "approval_status": "Approved",
            "approver_id": "APR-1",
            "description": "Vendor gaps + inactive",
            "submitted_by": "EMP-6",
        }
    )

    # Overpayment + Self-approval SoD
    invoices.append(
        {
            "invoice_id": "INV-OVERPAY-SOD",
            "invoice_number": "OV-1",
            "vendor_id": "V-CLEAN",
            "department": "Operations",
            "invoice_date": "2026-07-10",
            "due_date": "2026-08-10",
            "amount": 400.0,
            "currency": "USD",
            "po_number": "PO-OV",
            "approval_status": "Approved",
            "approver_id": "EMP-99",
            "description": "Overpayment and self approval",
            "submitted_by": "EMP-99",
        }
    )
    payments.extend(
        [
            {
                "payment_id": "PAY-OV-1",
                "invoice_id": "INV-OVERPAY-SOD",
                "payment_date": "2026-07-12",
                "payment_amount": 400.0,
                "payment_method": "ACH",
                "payment_status": "Settled",
                "released_by": "FIN-1",
            },
            {
                "payment_id": "PAY-OV-2",
                "invoice_id": "INV-OVERPAY-SOD",
                "payment_date": "2026-07-14",
                "payment_amount": 250.0,
                "payment_method": "ACH",
                "payment_status": "Settled",
                "released_by": "FIN-2",
            },
        ]
    )

    db_path = tmp_path / "controlled.db"
    load_dataframes_to_sqlite(vendors, pd.DataFrame(invoices), pd.DataFrame(payments), db_path=db_path)
    return db_path


def test_risk_engine_detects_all_rules_with_explainability(tmp_path) -> None:
    db_path = _build_controlled_fixture_db(tmp_path)
    result = evaluate_transactions(db_path=db_path)
    df = result["scored_transactions"].set_index("invoice_id")

    # Normal clean baseline row
    assert df.loc["INV-NORM-1", "risk_score"] == 0
    assert df.loc["INV-NORM-1", "risk_tier"] == "No Issues Flagged"
    assert not bool(df.loc["INV-NORM-1", "is_flagged"])

    # Exact duplicate invoice number (without triggering window dup since invoice_number matches)
    assert "DUP_EXACT_INVOICE_NUMBER" in df.loc["INV-EXACTDUP-1", "triggered_rules"]
    assert "DUP_SAME_AMOUNT_WINDOW" not in df.loc["INV-EXACTDUP-1", "triggered_rules"]

    # Window duplicate (distinct invoice_numbers within 7 days)
    assert "DUP_SAME_AMOUNT_WINDOW" in df.loc["INV-WINDUP-1", "triggered_rules"]
    assert "DUP_SAME_AMOUNT_WINDOW" in df.loc["INV-WINDUP-2", "triggered_rules"]

    # Unapproved payment
    assert "PAYMENT_WITHOUT_APPROVAL" in df.loc["INV-UNAPPROVED", "triggered_rules"]
    assert "PAY-UNAPPROVED" in df.loc["INV-UNAPPROVED", "explanation"]

    # Statistical outlier + missing PO
    assert "HIGH_VALUE_STAT_OUTLIER" in df.loc["INV-OUTLIER", "triggered_rules"]
    assert "HIGH_VALUE_NO_PO" in df.loc["INV-OUTLIER", "triggered_rules"]

    # Vendor gaps + inactive vendor -> raw score 20+30+10+40 = 100
    assert "MISSING_VENDOR_TAX_ID" in df.loc["INV-VGAPS", "triggered_rules"]
    assert "MISSING_VENDOR_BANK" in df.loc["INV-VGAPS", "triggered_rules"]
    assert "MISSING_VENDOR_EMAIL" in df.loc["INV-VGAPS", "triggered_rules"]
    assert "INACTIVE_VENDOR_ACTIVITY" in df.loc["INV-VGAPS", "triggered_rules"]
    assert df.loc["INV-VGAPS", "risk_score"] == 100
    assert df.loc["INV-VGAPS", "risk_tier"] == "Critical"

    # Overpayment + SoD
    assert "OVERPAYMENT_OR_SPLIT_EXCESS" in df.loc["INV-OVERPAY-SOD", "triggered_rules"]
    assert "SELF_APPROVAL_SOD" in df.loc["INV-OVERPAY-SOD", "triggered_rules"]

    # Explainability invariant: breakdown points always sum to raw_risk_score
    for _, row in df.iterrows():
        breakdown_pts = sum(item["points"] for item in row["rule_breakdown"])
        assert breakdown_pts == row["raw_risk_score"]
        assert row["risk_score"] == min(100, row["raw_risk_score"])


def test_disabling_rule_or_narrowing_window_updates_scores(tmp_path) -> None:
    db_path = _build_controlled_fixture_db(tmp_path)
    cfg = load_risk_config()
    cfg["rules"]["PAYMENT_WITHOUT_APPROVAL"]["enabled"] = False
    cfg["rules"]["DUP_SAME_AMOUNT_WINDOW"]["window_days"] = 1  # WIN-100 & WIN-100A are 3 days apart

    result = evaluate_transactions(db_path=db_path, config=cfg)
    df = result["scored_transactions"].set_index("invoice_id")

    assert df.loc["INV-UNAPPROVED", "risk_score"] == 0
    assert df.loc["INV-WINDUP-1", "risk_score"] == 0


def test_config_validation_rejects_invalid_thresholds() -> None:
    cfg = load_risk_config()
    bad_tiers = copy.deepcopy(cfg)
    bad_tiers["risk_tiers"]["low_max"] = 80  # violates low_max < medium_max
    with pytest.raises(ConfigValidationError):
        validate_risk_config(bad_tiers)

    bad_points = copy.deepcopy(cfg)
    bad_points["rules"]["PAYMENT_WITHOUT_APPROVAL"]["points"] = 150
    with pytest.raises(ConfigValidationError):
        validate_risk_config(bad_points)


def test_classify_risk_tier_boundaries() -> None:
    tiers = {"low_max": 24, "medium_max": 49, "high_max": 74}
    assert classify_risk_tier(0, tiers) == "No Issues Flagged"
    assert classify_risk_tier(24, tiers) == "Low"
    assert classify_risk_tier(25, tiers) == "Medium"
    assert classify_risk_tier(49, tiers) == "Medium"
    assert classify_risk_tier(50, tiers) == "High"
    assert classify_risk_tier(74, tiers) == "High"
    assert classify_risk_tier(75, tiers) == "Critical"
