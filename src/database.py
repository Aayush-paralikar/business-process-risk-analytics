"""SQLite database management, data validation, and SQL analytics query execution."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "db" / "ap_controls.db"
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"
QUERIES_PATH = PROJECT_ROOT / "sql" / "analytics_queries.sql"

VENDOR_REQUIRED_COLS = [
    "vendor_id", "vendor_name", "tax_id", "bank_account_last4",
    "email", "category", "status", "country", "created_date",
]
INVOICE_REQUIRED_COLS = [
    "invoice_id", "invoice_number", "vendor_id", "department",
    "invoice_date", "due_date", "amount", "currency", "po_number",
    "approval_status", "approver_id", "description", "submitted_by",
]
PAYMENT_REQUIRED_COLS = [
    "payment_id", "invoice_id", "payment_date", "payment_amount",
    "payment_method", "payment_status", "released_by",
]


class DatabaseError(RuntimeError):
    """Raised when SQLite schema setup, data loading, or query execution fails."""


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Create a SQLite connection with foreign-key enforcement enabled."""
    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def load_named_queries(queries_path: str | Path | None = None) -> dict[str, str]:
    """Parse '-- name: <query_name>' blocks from the analytics SQL file."""
    path = Path(queries_path) if queries_path is not None else QUERIES_PATH
    if not path.exists():
        raise FileNotFoundError(f"SQL queries file not found: {path}")

    content = path.read_text(encoding="utf-8")
    pattern = re.compile(r"^--\s*name:\s*([A-Za-z0-9_]+)\s*$", re.MULTILINE)
    matches = list(pattern.finditer(content))
    if not matches:
        raise DatabaseError(f"No named queries ('-- name: ...') found in {path}")

    queries: dict[str, str] = {}
    for idx, match in enumerate(matches):
        name = match.group(1)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(content)
        sql_body = content[start:end].strip()
        if not sql_body:
            raise DatabaseError(f"Named query '{name}' in {path} is empty.")
        queries[name] = sql_body
    return queries


def _clean_nullable_text(series: pd.Series) -> pd.Series:
    """Convert NaN/whitespace-only values to None while preserving string values."""
    def _clean_val(val: Any) -> str | None:
        if pd.isna(val):
            return None
        text = str(val).strip()
        return text if text and text.lower() != "nan" else None

    return series.map(_clean_val)


def validate_input_dataframes(
    vendors_df: pd.DataFrame,
    invoices_df: pd.DataFrame,
    payments_df: pd.DataFrame,
) -> None:
    """Validate schema, uniqueness, value bounds, and referential integrity before DB load."""
    for label, df, cols in (
        ("vendors", vendors_df, VENDOR_REQUIRED_COLS),
        ("invoices", invoices_df, INVOICE_REQUIRED_COLS),
        ("payments", payments_df, PAYMENT_REQUIRED_COLS),
    ):
        if not isinstance(df, pd.DataFrame):
            raise ValueError(f"{label} input must be a pandas DataFrame.")
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{label} DataFrame is missing required columns: {missing}")

    if vendors_df.empty:
        raise ValueError("vendors DataFrame cannot be empty.")
    if invoices_df.empty:
        raise ValueError("invoices DataFrame cannot be empty.")

    if vendors_df["vendor_id"].isna().any() or vendors_df["vendor_id"].duplicated().any():
        raise ValueError("vendors.vendor_id must be non-null and unique.")
    if invoices_df["invoice_id"].isna().any() or invoices_df["invoice_id"].duplicated().any():
        raise ValueError("invoices.invoice_id must be non-null and unique.")
    if not payments_df.empty and (
        payments_df["payment_id"].isna().any() or payments_df["payment_id"].duplicated().any()
    ):
        raise ValueError("payments.payment_id must be non-null and unique.")

    # Numeric validation
    inv_amounts = pd.to_numeric(invoices_df["amount"], errors="coerce")
    if inv_amounts.isna().any() or (inv_amounts < 0).any():
        raise ValueError("invoices.amount must be numeric and >= 0.")

    if not payments_df.empty:
        pay_amounts = pd.to_numeric(payments_df["payment_amount"], errors="coerce")
        if pay_amounts.isna().any() or (pay_amounts <= 0).any():
            raise ValueError("payments.payment_amount must be numeric and > 0.")

    # Foreign-key integrity checks before inserting
    vendor_ids = set(vendors_df["vendor_id"].astype(str))
    unknown_vendors = set(invoices_df["vendor_id"].astype(str)) - vendor_ids
    if unknown_vendors:
        sample = sorted(unknown_vendors)[:5]
        raise ValueError(f"invoices reference unknown vendor_id values: {sample}")

    if not payments_df.empty:
        invoice_ids = set(invoices_df["invoice_id"].astype(str))
        unknown_invoices = set(payments_df["invoice_id"].astype(str)) - invoice_ids
        if unknown_invoices:
            sample = sorted(unknown_invoices)[:5]
            raise ValueError(f"payments reference unknown invoice_id values: {sample}")


def initialize_database(
    db_path: str | Path | None = None,
    schema_path: str | Path | None = None,
) -> Path:
    """Create or recreate the SQLite database tables, indexes, and base view."""
    s_path = Path(schema_path) if schema_path is not None else SCHEMA_PATH
    if not s_path.exists():
        raise FileNotFoundError(f"Schema SQL file not found: {s_path}")

    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    schema_sql = s_path.read_text(encoding="utf-8")

    conn = get_connection(target)
    try:
        conn.executescript(schema_sql)
        conn.commit()
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to initialize SQLite schema: {exc}") from exc
    finally:
        conn.close()
    return target


def load_dataframes_to_sqlite(
    vendors_df: pd.DataFrame,
    invoices_df: pd.DataFrame,
    payments_df: pd.DataFrame,
    db_path: str | Path | None = None,
) -> dict[str, int]:
    """Validate and load vendors, invoices, and payments DataFrames into SQLite."""
    validate_input_dataframes(vendors_df, invoices_df, payments_df)
    target_db = initialize_database(db_path=db_path)

    v_clean = vendors_df[VENDOR_REQUIRED_COLS].copy()
    for col in ("tax_id", "bank_account_last4", "email"):
        v_clean[col] = _clean_nullable_text(v_clean[col])

    i_clean = invoices_df[INVOICE_REQUIRED_COLS].copy()
    i_clean["amount"] = pd.to_numeric(i_clean["amount"]).round(2)
    for col in ("po_number", "approver_id", "description"):
        i_clean[col] = _clean_nullable_text(i_clean[col])

    p_clean = payments_df[PAYMENT_REQUIRED_COLS].copy()
    if not p_clean.empty:
        p_clean["payment_amount"] = pd.to_numeric(p_clean["payment_amount"]).round(2)

    conn = get_connection(target_db)
    try:
        with conn:
            v_clean.to_sql("vendors", conn, if_exists="append", index=False)
            i_clean.to_sql("invoices", conn, if_exists="append", index=False)
            if not p_clean.empty:
                p_clean.to_sql("payments", conn, if_exists="append", index=False)
    except sqlite3.Error as exc:
        raise DatabaseError(f"Failed to load records into SQLite: {exc}") from exc
    finally:
        conn.close()

    return {
        "vendors": len(v_clean),
        "invoices": len(i_clean),
        "payments": len(p_clean),
    }


VENDOR_CSV_DTYPES = {
    "vendor_id": "string",
    "vendor_name": "string",
    "tax_id": "string",
    "bank_account_last4": "string",
    "email": "string",
    "category": "string",
    "status": "string",
    "country": "string",
    "created_date": "string",
}
INVOICE_CSV_DTYPES = {
    "invoice_id": "string",
    "invoice_number": "string",
    "vendor_id": "string",
    "department": "string",
    "invoice_date": "string",
    "due_date": "string",
    "currency": "string",
    "po_number": "string",
    "approval_status": "string",
    "approver_id": "string",
    "description": "string",
    "submitted_by": "string",
}
PAYMENT_CSV_DTYPES = {
    "payment_id": "string",
    "invoice_id": "string",
    "payment_date": "string",
    "payment_method": "string",
    "payment_status": "string",
    "released_by": "string",
}


def read_ap_csvs(
    vendors_source: Any,
    invoices_source: Any,
    payments_source: Any,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read vendors, invoices, and payments CSV files or streams with safe string dtypes."""
    vendors_df = pd.read_csv(vendors_source, dtype=VENDOR_CSV_DTYPES, encoding="utf-8")
    invoices_df = pd.read_csv(invoices_source, dtype=INVOICE_CSV_DTYPES, encoding="utf-8")
    payments_df = pd.read_csv(payments_source, dtype=PAYMENT_CSV_DTYPES, encoding="utf-8")
    return vendors_df, invoices_df, payments_df


def load_csvs_to_sqlite(
    raw_dir: str | Path | None = None,
    db_path: str | Path | None = None,
) -> dict[str, int]:
    """Read raw CSV exports safely with string preservation and load into SQLite."""
    source_dir = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    vendors_csv = source_dir / "vendors.csv"
    invoices_csv = source_dir / "invoices.csv"
    payments_csv = source_dir / "payments.csv"

    for path in (vendors_csv, invoices_csv, payments_csv):
        if not path.exists():
            raise FileNotFoundError(f"Required CSV file not found: {path}")

    vendors_df, invoices_df, payments_df = read_ap_csvs(
        vendors_csv, invoices_csv, payments_csv
    )
    return load_dataframes_to_sqlite(vendors_df, invoices_df, payments_df, db_path=db_path)


def run_named_query(
    query_name: str,
    db_path: str | Path | None = None,
    params: dict[str, Any] | None = None,
    queries_path: str | Path | None = None,
) -> pd.DataFrame:
    """Execute a named query from analytics_queries.sql and return a DataFrame."""
    queries = load_named_queries(queries_path=queries_path)
    if query_name not in queries:
        raise KeyError(f"Unknown SQL query name: '{query_name}'. Available: {sorted(queries)}")

    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if not target.exists():
        raise FileNotFoundError(f"SQLite database not found: {target}")

    conn = get_connection(target)
    try:
        return pd.read_sql_query(queries[query_name], conn, params=params or {})
    except sqlite3.Error as exc:
        raise DatabaseError(f"Error executing query '{query_name}': {exc}") from exc
    finally:
        conn.close()
