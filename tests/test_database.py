"""Tests for SQLite schema initialization, data validation, and SQL analytics queries."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generator import generate_synthetic_dataset
from src.database import (
    load_csvs_to_sqlite,
    load_dataframes_to_sqlite,
    load_named_queries,
    run_named_query,
)


def test_load_named_queries_contains_core_analytics() -> None:
    queries = load_named_queries()
    expected = {
        "transaction_audit_base",
        "duplicate_exact_invoices",
        "duplicate_same_amount_window",
        "unapproved_payments",
        "high_value_candidates",
        "missing_vendor_information",
        "inactive_vendor_transactions",
        "overpayments_and_split_excess",
        "segregation_of_duties_gaps",
        "monthly_spend_summary",
        "vendor_master_summary",
    }
    assert expected.issubset(set(queries.keys()))


def test_csv_load_preserves_leading_zeros_and_runs_queries(tmp_path) -> None:
    raw_dir = tmp_path / "raw"
    db_path = tmp_path / "test.db"

    vendors_df = pd.DataFrame(
        [
            {
                "vendor_id": "VND-1",
                "vendor_name": "Zero Pad Vendor",
                "tax_id": "12-3456789",
                "bank_account_last4": "0042",
                "email": "ap@zeropad.example.test",
                "category": "IT Services",
                "status": "Active",
                "country": "USA",
                "created_date": "2025-01-01",
            }
        ]
    )
    invoices_df = pd.DataFrame(
        [
            {
                "invoice_id": "INV-1",
                "invoice_number": "EXT-001",
                "vendor_id": "VND-1",
                "department": "Engineering",
                "invoice_date": "2026-01-10",
                "due_date": "2026-02-09",
                "amount": 1200.50,
                "currency": "USD",
                "po_number": "PO-100",
                "approval_status": "Approved",
                "approver_id": "APR-1",
                "description": "Cloud hosting",
                "submitted_by": "EMP-1",
            }
        ]
    )
    payments_df = pd.DataFrame(
        [
            {
                "payment_id": "PAY-1",
                "invoice_id": "INV-1",
                "payment_date": "2026-01-20",
                "payment_amount": 1200.50,
                "payment_method": "ACH",
                "payment_status": "Settled",
                "released_by": "FIN-1",
            }
        ]
    )

    raw_dir.mkdir(parents=True, exist_ok=True)
    vendors_df.to_csv(raw_dir / "vendors.csv", index=False, encoding="utf-8")
    invoices_df.to_csv(raw_dir / "invoices.csv", index=False, encoding="utf-8")
    payments_df.to_csv(raw_dir / "payments.csv", index=False, encoding="utf-8")

    counts = load_csvs_to_sqlite(raw_dir=raw_dir, db_path=db_path)
    assert counts == {"vendors": 1, "invoices": 1, "payments": 1}

    base = run_named_query("transaction_audit_base", db_path=db_path)
    assert len(base) == 1
    assert base.loc[0, "vendor_bank_last4"] == "0042"


def test_validate_rejects_orphan_foreign_keys_and_negative_amounts(tmp_path) -> None:
    sample = generate_synthetic_dataset(n_invoices=40, seed=11, save_csv=False)
    bad_invoices = sample["invoices"].copy()
    bad_invoices.loc[0, "vendor_id"] = "VND-UNKNOWN"

    with pytest.raises(ValueError, match="unknown vendor_id"):
        load_dataframes_to_sqlite(sample["vendors"], bad_invoices, sample["payments"], db_path=tmp_path / "bad.db")

    neg_invoices = sample["invoices"].copy()
    neg_invoices.loc[0, "amount"] = -10.0
    with pytest.raises(ValueError, match="amount"):
        load_dataframes_to_sqlite(sample["vendors"], neg_invoices, sample["payments"], db_path=tmp_path / "bad2.db")


def test_sql_queries_execute_on_synthetic_db(tmp_path) -> None:
    sample = generate_synthetic_dataset(n_invoices=150, seed=42, save_csv=False)
    db_path = tmp_path / "synthetic.db"
    load_dataframes_to_sqlite(sample["vendors"], sample["invoices"], sample["payments"], db_path=db_path)

    assert not run_named_query("duplicate_exact_invoices", db_path=db_path).empty
    assert not run_named_query("duplicate_same_amount_window", db_path=db_path, params={"window_days": 7}).empty
    assert not run_named_query("unapproved_payments", db_path=db_path).empty
    assert not run_named_query("missing_vendor_information", db_path=db_path).empty
    assert not run_named_query("monthly_spend_summary", db_path=db_path).empty
