"""End-to-end pipeline orchestration and CLI entrypoint for AP risk analytics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.config_loader import load_risk_config
from src.data_generator import DEFAULT_RAW_DIR, generate_synthetic_dataset
from src.database import DEFAULT_DB_PATH, load_csvs_to_sqlite, load_dataframes_to_sqlite
from src.reporting import build_markdown_report
from src.risk_engine import evaluate_transactions


def setup_and_run_pipeline(
    n_invoices: int = 500,
    seed: int = 42,
    raw_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate synthetic AP CSVs, load into SQLite, and evaluate control risks."""
    target_raw = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH

    generated = generate_synthetic_dataset(
        n_invoices=n_invoices,
        seed=seed,
        output_dir=target_raw,
        save_csv=True,
    )
    load_counts = load_dataframes_to_sqlite(
        generated["vendors"],
        generated["invoices"],
        generated["payments"],
        db_path=target_db,
    )
    analysis = evaluate_transactions(db_path=target_db, config=config)
    analysis["load_counts"] = load_counts
    analysis["generation_metadata"] = generated["metadata"]
    return analysis


def ensure_database_ready(
    db_path: str | Path | None = None,
    raw_dir: str | Path | None = None,
    default_invoices: int = 500,
    default_seed: int = 42,
) -> Path:
    """Ensure the SQLite database exists and contains populated tables; bootstrap if missing."""
    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    target_raw = Path(raw_dir) if raw_dir is not None else DEFAULT_RAW_DIR

    if target_db.exists() and target_db.stat().st_size > 0:
        return target_db

    csv_paths = [
        target_raw / "vendors.csv",
        target_raw / "invoices.csv",
        target_raw / "payments.csv",
    ]
    if all(p.exists() for p in csv_paths):
        load_csvs_to_sqlite(raw_dir=target_raw, db_path=target_db)
    else:
        generated = generate_synthetic_dataset(
            n_invoices=default_invoices,
            seed=default_seed,
            output_dir=target_raw,
            save_csv=True,
        )
        load_dataframes_to_sqlite(
            generated["vendors"],
            generated["invoices"],
            generated["payments"],
            db_path=target_db,
        )
    return target_db


def main() -> None:
    """CLI entrypoint to regenerate synthetic data, populate SQLite, and print summary."""
    parser = argparse.ArgumentParser(
        description="Run Business Process Risk and Internal Controls Analytics pipeline."
    )
    parser.add_argument("--invoices", type=int, default=500, help="Number of synthetic invoices (>= 30).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic data generation.")
    parser.add_argument(
        "--export-report",
        type=str,
        default="",
        help="Optional output path to save a Markdown risk assessment report.",
    )
    args = parser.parse_args()

    cfg = load_risk_config()
    result = setup_and_run_pipeline(n_invoices=args.invoices, seed=args.seed, config=cfg)
    metrics = result["summary_metrics"]

    print("=== Business Process Risk & Internal Controls Analytics (Synthetic Data) ===")
    print(f"Loaded records: {result['load_counts']}")
    print(f"Invoices analyzed: {metrics['total_invoices']} | Total billed: ${metrics['total_billed']:,.2f}")
    print(
        f"Flagged invoices: {metrics['flagged_count']} ({metrics['flagged_pct']:.1f}%) | "
        f"Flagged exposure: ${metrics['flagged_exposure']:,.2f}"
    )
    print(
        f"Risk tiers -> Critical: {metrics['critical_count']}, High: {metrics['high_count']}, "
        f"Medium: {metrics['medium_count']}, Low: {metrics['low_count']}, Clean: {metrics['clean_count']}"
    )

    if args.export_report:
        out_path = Path(args.export_report)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(build_markdown_report(result), encoding="utf-8")
        print(f"Saved Markdown report to: {out_path}")


if __name__ == "__main__":
    main()
