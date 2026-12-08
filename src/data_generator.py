"""Synthetic Accounts Payable (AP) and Vendor Master dataset generator.

All generated records are 100% synthetic and intended strictly for demonstrating
internal controls analytics, SQL querying, and data-quality diagnostics.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"

VENDOR_PREFIXES = [
    "Northstar", "Cedar", "Summit", "Harbor", "Vertex", "Keystone", "Meridian",
    "Cascade", "Beacon", "Pinnacle", "Redwood", "Granite", "Sterling", "Atlas",
    "Horizon", "Bridgewater", "Ironwood", "Bluecrest", "Silverline", "Vanguard",
    "Oakridge", "Pacific", "Clearview", "Riverbend", "Crestview", "Fieldstone",
    "Broadleaf", "Foundry", "Trident", "Copperfield", "Alder", "Maple",
    "Crescent", "Timberline", "Lakeview", "Westgate", "Midtown", "Eastpoint",
    "Prairie", "Solstice", "Boreal", "Crown", "Anchor", "Sequoia", "Evergreen",
]

VENDOR_SUFFIXES = [
    "Systems LLC", "Logistics Inc.", "Advisory Group", "Supply Co.",
    "Technologies Ltd.", "Partners LLP", "Services Corp.", "Industrial Inc.",
]

VENDOR_CATEGORIES: dict[str, tuple[float, float]] = {
    "Office Supplies": (6.0, 0.45),   # median ~ $403
    "Facilities": (7.4, 0.40),        # median ~ $1,636
    "Logistics": (7.8, 0.42),         # median ~ $2,441
    "Marketing": (8.2, 0.45),         # median ~ $3,641
    "IT Services": (8.5, 0.40),       # median ~ $4,915
    "Cloud & SaaS": (8.6, 0.35),      # median ~ $5,432
    "Consulting": (8.9, 0.42),        # median ~ $7,332
}

DEPARTMENTS = ["Engineering", "Operations", "Finance", "Marketing", "Procurement", "HR"]
PAYMENT_METHODS = ["ACH", "Wire", "Check", "Corporate Card"]
COUNTRIES = ["USA", "USA", "USA", "USA", "Canada", "UK"]

DESCRIPTIONS_BY_CATEGORY = {
    "Office Supplies": "Quarterly office consumables and workstation accessories",
    "Facilities": "Building maintenance, HVAC servicing, and site security",
    "Logistics": "Regional freight distribution and warehouse fulfillment",
    "Marketing": "Digital campaign production and trade event sponsorship",
    "IT Services": "Managed network infrastructure and endpoint support",
    "Cloud & SaaS": "Annual platform licensing and cloud compute capacity",
    "Consulting": "Process optimization and compliance advisory retainer",
}


def _generate_vendors(rng: np.random.Generator, n_vendors: int) -> pd.DataFrame:
    """Create synthetic vendor master records with targeted master-data gaps."""
    categories = list(VENDOR_CATEGORIES.keys())
    rows: list[dict[str, Any]] = []
    base_created = date(2023, 1, 15)

    for idx in range(n_vendors):
        vendor_id = f"VND-{1001 + idx}"
        prefix = VENDOR_PREFIXES[idx % len(VENDOR_PREFIXES)]
        suffix = VENDOR_SUFFIXES[(idx // len(VENDOR_PREFIXES) + idx) % len(VENDOR_SUFFIXES)]
        if idx >= len(VENDOR_PREFIXES):
            vendor_name = f"{prefix} {idx - len(VENDOR_PREFIXES) + 2} {suffix}"
        else:
            vendor_name = f"{prefix} {suffix}"

        slug = prefix.lower() + str(1001 + idx)
        category = categories[idx % len(categories)]
        created_dt = base_created + timedelta(days=int(rng.integers(0, 900)))

        tax_id: str | None = f"{int(rng.integers(10, 99))}-{int(rng.integers(1000000, 9999999))}"
        bank_last4: str | None = f"{int(rng.integers(1000, 9999))}"
        email: str | None = f"ap-billing@{slug}.example.test"
        status = "Active"

        rows.append(
            {
                "vendor_id": vendor_id,
                "vendor_name": vendor_name,
                "tax_id": tax_id,
                "bank_account_last4": bank_last4,
                "email": email,
                "category": category,
                "status": status,
                "country": COUNTRIES[int(rng.integers(0, len(COUNTRIES)))],
                "created_date": created_dt.isoformat(),
            }
        )

    vendors_df = pd.DataFrame(rows)

    # Plant deterministic data-quality and vendor-status gaps across specific synthetic vendors.
    if n_vendors >= 12:
        vendors_df.loc[2, "tax_id"] = None
        vendors_df.loc[5, "bank_account_last4"] = None
        vendors_df.loc[7, "email"] = None
        vendors_df.loc[9, "tax_id"] = None
        vendors_df.loc[9, "bank_account_last4"] = None
        vendors_df.loc[11, "email"] = None
        vendors_df.loc[3, "status"] = "Inactive"
        vendors_df.loc[8, "status"] = "Pending Review"
        if n_vendors >= 25:
            vendors_df.loc[18, "bank_account_last4"] = None
            vendors_df.loc[22, "status"] = "Inactive"
            vendors_df.loc[24, "email"] = None

    return vendors_df


def generate_synthetic_dataset(
    n_invoices: int = 500,
    seed: int = 42,
    output_dir: str | Path | None = None,
    save_csv: bool = True,
) -> dict[str, Any]:
    """Generate a reproducible synthetic AP dataset (vendors, invoices, payments).

    Args:
        n_invoices: Total target invoice count (minimum 30).
        seed: Random seed for reproducible generation.
        output_dir: Directory where CSV files are saved when save_csv=True.
        save_csv: Whether to persist CSV files to output_dir.

    Returns:
        Dictionary with 'vendors', 'invoices', 'payments' DataFrames and 'metadata'.
    """
    if isinstance(n_invoices, bool) or not isinstance(n_invoices, int) or n_invoices < 30:
        raise ValueError("n_invoices must be an integer >= 30.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")

    rng = np.random.default_rng(seed)
    n_vendors = max(15, min(48, n_invoices // 10))
    vendors_df = _generate_vendors(rng, n_vendors)

    active_vendor_indices = vendors_df.index[vendors_df["status"] == "Active"].tolist()
    clean_active_indices = vendors_df.index[
        (vendors_df["status"] == "Active")
        & vendors_df["tax_id"].notna()
        & vendors_df["bank_account_last4"].notna()
        & vendors_df["email"].notna()
    ].tolist()
    if not clean_active_indices:
        clean_active_indices = active_vendor_indices

    submitters = [f"EMP-{101 + i}" for i in range(24)]
    approvers = [f"APR-{201 + i}" for i in range(10)]
    treasury_users = [f"FIN-{301 + i}" for i in range(6)]

    start_date = date(2025, 11, 1)
    date_span_days = 390

    # Reserve capacity for planted edge cases so total matches n_invoices cleanly.
    scale = max(1.0, n_invoices / 500.0)
    n_exact_dups = max(2, min(8, round(6 * scale)))
    n_window_dups = max(2, min(7, round(5 * scale)))
    n_unapproved = max(2, min(12, round(10 * scale)))
    n_outliers = max(2, min(10, round(8 * scale)))
    n_inactive_tx = max(1, min(6, round(5 * scale)))
    n_overpay = max(1, min(6, round(5 * scale)))
    n_sod = max(1, min(6, round(5 * scale)))

    planted_count = (
        n_exact_dups
        + n_window_dups
        + n_unapproved
        + n_outliers
        + n_inactive_tx
        + n_overpay
        + n_sod
    )
    n_baseline = max(10, n_invoices - planted_count)

    invoice_rows: list[dict[str, Any]] = []
    payment_rows: list[dict[str, Any]] = []

    inv_seq = 1
    pay_seq = 1

    def next_inv_id() -> str:
        nonlocal inv_seq
        val = f"INV-2026-{inv_seq:04d}"
        inv_seq += 1
        return val

    def next_pay_id() -> str:
        nonlocal pay_seq
        val = f"PAY-2026-{pay_seq:04d}"
        pay_seq += 1
        return val

    def make_invoice_and_payment(
        vendor_row: pd.Series,
        inv_date: date,
        amount: float,
        inv_num: str | None = None,
        approval_status: str = "Approved",
        approver_id: str | None = "AUTO",
        submitted_by: str | None = None,
        po_number: str | None = "AUTO",
        create_payment: bool = True,
        payment_status: str = "Settled",
        payment_amount: float | None = None,
        released_by: str | None = None,
    ) -> dict[str, Any]:
        inv_id = next_inv_id()
        sub = submitted_by or submitters[int(rng.integers(0, len(submitters)))]
        if approver_id == "AUTO":
            apr = approvers[int(rng.integers(0, len(approvers)))] if approval_status == "Approved" else None
        else:
            apr = approver_id
        if inv_num is None:
            inv_num = f"VN-{vendor_row['vendor_id'].split('-')[1]}-{1000 + inv_seq}"

        if po_number == "AUTO":
            po_val = f"PO-{2026}-{int(rng.integers(10000, 99999))}" if (
                amount >= 5000 or rng.random() < 0.72
            ) else None
        else:
            po_val = po_number

        due_dt = inv_date + timedelta(days=int(rng.choice([15, 30, 45])))
        inv_record = {
            "invoice_id": inv_id,
            "invoice_number": inv_num,
            "vendor_id": vendor_row["vendor_id"],
            "department": DEPARTMENTS[int(rng.integers(0, len(DEPARTMENTS)))],
            "invoice_date": inv_date.isoformat(),
            "due_date": due_dt.isoformat(),
            "amount": round(float(amount), 2),
            "currency": "USD",
            "po_number": po_val,
            "approval_status": approval_status,
            "approver_id": apr,
            "description": DESCRIPTIONS_BY_CATEGORY[vendor_row["category"]],
            "submitted_by": sub,
        }
        invoice_rows.append(inv_record)

        if create_payment:
            pay_dt = inv_date + timedelta(days=int(rng.integers(2, 22)))
            pay_amt = round(float(payment_amount if payment_amount is not None else amount), 2)
            rel = released_by or treasury_users[int(rng.integers(0, len(treasury_users)))]
            payment_rows.append(
                {
                    "payment_id": next_pay_id(),
                    "invoice_id": inv_id,
                    "payment_date": pay_dt.isoformat(),
                    "payment_amount": pay_amt,
                    "payment_method": PAYMENT_METHODS[int(rng.integers(0, len(PAYMENT_METHODS)))],
                    "payment_status": payment_status,
                    "released_by": rel,
                }
            )
        return inv_record

    # 1. Generate normal baseline transactions (and occasional missing-vendor-data vendors)
    incomplete_active_indices = vendors_df.index[
        (vendors_df["status"] == "Active")
        & (
            vendors_df["tax_id"].isna()
            | vendors_df["bank_account_last4"].isna()
            | vendors_df["email"].isna()
        )
    ].tolist()

    baseline_anchor_records: list[dict[str, Any]] = []
    for i in range(n_baseline):
        # ~8% of baseline invoices hit active vendors with master-data gaps; rest use clean active vendors
        if incomplete_active_indices and rng.random() < 0.08:
            v_idx = int(rng.choice(incomplete_active_indices))
        else:
            v_idx = int(rng.choice(clean_active_indices))

        v_row = vendors_df.iloc[v_idx]
        mu, sigma = VENDOR_CATEGORIES[v_row["category"]]
        raw_amt = float(rng.lognormal(mean=mu, sigma=sigma))
        # Clamp normal baseline so it does not accidentally masquerade as extreme hard outlier
        amt = min(raw_amt, 28000.0)
        inv_dt = start_date + timedelta(days=int(rng.integers(0, date_span_days)))

        roll = rng.random()
        if roll < 0.87:
            create_pay, p_status = True, "Settled"
        elif roll < 0.93:
            create_pay, p_status = True, "Processing"
        else:
            create_pay, p_status = False, "Settled"

        rec = make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=inv_dt,
            amount=amt,
            create_payment=create_pay,
            payment_status=p_status,
        )
        if v_idx in clean_active_indices and amt < 14000.0:
            baseline_anchor_records.append(rec)

    # 2. Plant Exact Duplicate Invoice Numbers (same vendor_id + same invoice_number)
    for k in range(n_exact_dups):
        src = baseline_anchor_records[k % len(baseline_anchor_records)]
        v_row = vendors_df[vendors_df["vendor_id"] == src["vendor_id"]].iloc[0]
        src_dt = date.fromisoformat(src["invoice_date"])
        dup_dt = src_dt + timedelta(days=int(rng.integers(2, 12)))
        make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=dup_dt,
            amount=float(src["amount"]),
            inv_num=src["invoice_number"],
            po_number=src["po_number"],
            create_payment=True,
            payment_status="Settled",
        )

    # 3. Plant Same-Vendor Identical-Amount Invoices Within Short Window (altered invoice_number)
    offset = n_exact_dups
    for k in range(n_window_dups):
        src = baseline_anchor_records[(offset + k) % len(baseline_anchor_records)]
        v_row = vendors_df[vendors_df["vendor_id"] == src["vendor_id"]].iloc[0]
        src_dt = date.fromisoformat(src["invoice_date"])
        near_dt = src_dt + timedelta(days=int(rng.integers(1, 5)))
        make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=near_dt,
            amount=float(src["amount"]),
            inv_num=f"{src['invoice_number']}-R1",
            po_number=src["po_number"],
            create_payment=True,
            payment_status="Settled",
        )

    # 4. Plant Payments Without Approval (Pending, Bypassed, Rejected, or missing approver_id)
    unapproved_modes = [
        ("Pending", None),
        ("Bypassed", None),
        ("Rejected", None),
        ("Approved", None),  # Marked Approved in status but missing approver_id
    ]
    for k in range(n_unapproved):
        # Mix mostly clean vendors and occasionally an incomplete-bank vendor for Critical tier
        if k == 0 and incomplete_active_indices:
            v_idx = incomplete_active_indices[0]
        else:
            v_idx = int(rng.choice(clean_active_indices))
        v_row = vendors_df.iloc[v_idx]
        mu, sigma = VENDOR_CATEGORIES[v_row["category"]]
        amt = min(float(rng.lognormal(mean=mu, sigma=sigma)) * 1.35, 24000.0)
        inv_dt = start_date + timedelta(days=int(rng.integers(15, date_span_days)))
        status_choice, apr_choice = unapproved_modes[k % len(unapproved_modes)]
        make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=inv_dt,
            amount=amt,
            approval_status=status_choice,
            approver_id=apr_choice,
            create_payment=True,
            payment_status="Settled" if k % 4 != 3 else "Processing",
        )

    # 5. Plant Unusually High-Value Statistical Outliers & High-Value Missing PO
    for k in range(n_outliers):
        v_idx = int(rng.choice(clean_active_indices))
        v_row = vendors_df.iloc[v_idx]
        inv_dt = start_date + timedelta(days=int(rng.integers(10, date_span_days)))
        if k % 2 == 0:
            # Extreme category outlier + above hard threshold + missing PO
            amt = float(rng.uniform(52000.0, 96000.0))
            po_num = None
        else:
            # Moderate/high outlier relative to Office Supplies / Facilities + missing PO
            low_cat_vendors = vendors_df[
                (vendors_df["status"] == "Active")
                & (vendors_df["category"].isin(["Office Supplies", "Facilities", "Logistics"]))
            ]
            if not low_cat_vendors.empty:
                v_row = low_cat_vendors.iloc[k % len(low_cat_vendors)]
            amt = float(rng.uniform(18500.0, 34000.0))
            po_num = None
        make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=inv_dt,
            amount=amt,
            po_number=po_num,
            create_payment=True,
            payment_status="Settled",
        )

    # 6. Plant Transactions Against Inactive / Pending Review Vendors
    inactive_indices = vendors_df.index[vendors_df["status"] != "Active"].tolist()
    for k in range(n_inactive_tx):
        if inactive_indices:
            v_row = vendors_df.iloc[inactive_indices[k % len(inactive_indices)]]
        else:
            v_row = vendors_df.iloc[0]
        inv_dt = start_date + timedelta(days=int(rng.integers(20, date_span_days)))
        amt = float(rng.uniform(2200.0, 14000.0))
        make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=inv_dt,
            amount=amt,
            create_payment=True,
            payment_status="Settled",
        )

    # 7. Plant Overpayments / Excess Split Payments
    for k in range(n_overpay):
        v_idx = int(rng.choice(clean_active_indices))
        v_row = vendors_df.iloc[v_idx]
        inv_dt = start_date + timedelta(days=int(rng.integers(20, date_span_days)))
        amt = round(float(rng.uniform(3200.0, 11500.0)), 2)
        rec = make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=inv_dt,
            amount=amt,
            create_payment=True,
            payment_status="Settled",
            payment_amount=amt,
        )
        # Second partial/duplicate payment creating an overpayment
        second_pay_amt = round(amt * float(rng.uniform(0.35, 1.0)), 2)
        payment_rows.append(
            {
                "payment_id": next_pay_id(),
                "invoice_id": rec["invoice_id"],
                "payment_date": (inv_dt + timedelta(days=int(rng.integers(8, 25)))).isoformat(),
                "payment_amount": second_pay_amt,
                "payment_method": "Wire",
                "payment_status": "Settled",
                "released_by": treasury_users[int(rng.integers(0, len(treasury_users)))],
            }
        )

    # 8. Plant Segregation of Duties (Self-Approval / Self-Release)
    for k in range(n_sod):
        v_idx = int(rng.choice(clean_active_indices))
        v_row = vendors_df.iloc[v_idx]
        inv_dt = start_date + timedelta(days=int(rng.integers(20, date_span_days)))
        amt = float(rng.uniform(4500.0, 14500.0))
        same_actor = f"EMP-{101 + (k % 5)}"
        make_invoice_and_payment(
            vendor_row=v_row,
            inv_date=inv_dt,
            amount=amt,
            approval_status="Approved",
            approver_id=same_actor,
            submitted_by=same_actor,
            create_payment=True,
            payment_status="Settled",
            released_by=same_actor if k % 2 == 0 else None,
        )

    invoices_df = pd.DataFrame(invoice_rows)
    payments_df = pd.DataFrame(payment_rows)

    if save_csv:
        target_dir = Path(output_dir) if output_dir is not None else DEFAULT_RAW_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        vendors_df.to_csv(target_dir / "vendors.csv", index=False, encoding="utf-8")
        invoices_df.to_csv(target_dir / "invoices.csv", index=False, encoding="utf-8")
        payments_df.to_csv(target_dir / "payments.csv", index=False, encoding="utf-8")

    return {
        "vendors": vendors_df,
        "invoices": invoices_df,
        "payments": payments_df,
        "metadata": {
            "synthetic": True,
            "seed": seed,
            "vendor_count": len(vendors_df),
            "invoice_count": len(invoices_df),
            "payment_count": len(payments_df),
            "disclaimer": (
                "Synthetic Accounts Payable dataset created solely for internal "
                "controls and analytics demonstration."
            ),
        },
    }
