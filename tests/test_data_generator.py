"""Tests for synthetic Accounts Payable dataset generation."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data_generator import generate_synthetic_dataset


def test_generate_synthetic_dataset_reproducible(tmp_path) -> None:
    run1 = generate_synthetic_dataset(n_invoices=120, seed=42, output_dir=tmp_path / "r1", save_csv=True)
    run2 = generate_synthetic_dataset(n_invoices=120, seed=42, output_dir=tmp_path / "r2", save_csv=True)

    pd.testing.assert_frame_equal(run1["vendors"], run2["vendors"])
    pd.testing.assert_frame_equal(run1["invoices"], run2["invoices"])
    pd.testing.assert_frame_equal(run1["payments"], run2["payments"])

    assert (tmp_path / "r1" / "vendors.csv").exists()
    assert (tmp_path / "r1" / "invoices.csv").exists()
    assert (tmp_path / "r1" / "payments.csv").exists()
    assert run1["metadata"]["synthetic"] is True


def test_generate_synthetic_dataset_integrity_and_scenarios() -> None:
    result = generate_synthetic_dataset(n_invoices=200, seed=7, save_csv=False)
    vendors = result["vendors"]
    invoices = result["invoices"]
    payments = result["payments"]

    assert len(invoices) == 200
    assert vendors["vendor_id"].is_unique
    assert invoices["invoice_id"].is_unique
    assert payments["payment_id"].is_unique

    assert set(invoices["vendor_id"]).issubset(set(vendors["vendor_id"]))
    assert set(payments["invoice_id"]).issubset(set(invoices["invoice_id"]))
    assert (invoices["amount"] >= 0).all()
    assert (payments["payment_amount"] > 0).all()

    # Verify planted control scenarios exist in synthetic data
    assert invoices.duplicated(subset=["vendor_id", "invoice_number"], keep=False).any()
    merged_pay = payments.merge(invoices[["invoice_id", "approval_status", "approver_id"]], on="invoice_id")
    assert (
        (merged_pay["payment_status"].isin(["Settled", "Processing"]))
        & ((merged_pay["approval_status"] != "Approved") | merged_pay["approver_id"].isna())
    ).any()
    assert (
        vendors["tax_id"].isna().any()
        and vendors["bank_account_last4"].isna().any()
        and vendors["email"].isna().any()
    )


@pytest.mark.parametrize("bad_n", [0, 10, 29, -5, True])
def test_generate_synthetic_dataset_rejects_invalid_invoice_count(bad_n) -> None:
    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_invoices=bad_n, seed=42, save_csv=False)


def test_generate_synthetic_dataset_rejects_bool_seed() -> None:
    with pytest.raises(ValueError):
        generate_synthetic_dataset(n_invoices=50, seed=False, save_csv=False)
