"""Automated Kaggle dataset ingestion and DuckDB CSV-to-Parquet conversion."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import duckdb

from src.config import load_config

logger = logging.getLogger(__name__)

EXPECTED_TABLES: tuple[str, ...] = (
    "application_train",
    "application_test",
    "bureau",
    "bureau_balance",
    "previous_application",
    "pos_cash_balance",
    "credit_card_balance",
    "installments_payments",
)


def _sql_literal(path: Path) -> str:
    """Return a resolved POSIX path safely escaped for DuckDB single-quoted SQL literals."""
    return path.resolve().as_posix().replace("'", "''")


def ensure_kaggle_credentials() -> Path | None:
    """Ensure Kaggle API credentials are available via env vars or ``kaggle.json``.

    Checks ``KAGGLE_USERNAME`` + ``KAGGLE_KEY`` env vars first, then ``KAGGLE_CONFIG_DIR``,
    current working directory (``./kaggle.json``), and ``~/.kaggle/kaggle.json``.
    """
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        logger.info("Using Kaggle credentials from environment variables.")
        return None

    candidates: list[Path] = []
    if config_dir := os.environ.get("KAGGLE_CONFIG_DIR"):
        candidates.append(Path(config_dir) / "kaggle.json")
    cwd_token = Path.cwd() / "kaggle.json"
    home_token = Path.home() / ".kaggle" / "kaggle.json"
    candidates.extend([cwd_token, home_token])

    for candidate in candidates:
        if candidate.is_file():
            if candidate == cwd_token and not os.environ.get("KAGGLE_CONFIG_DIR"):
                os.environ["KAGGLE_CONFIG_DIR"] = str(Path.cwd())
            try:
                if os.name != "nt":
                    candidate.chmod(0o600)
            except OSError:
                pass
            logger.info("Found Kaggle credentials at %s", candidate)
            return candidate

    raise FileNotFoundError(
        "Kaggle credentials not found. Provide KAGGLE_USERNAME & KAGGLE_KEY env vars or place "
        "'kaggle.json' in ~/.kaggle/kaggle.json (or project root ./kaggle.json, or upload it "
        "in Google Colab)."
    )


def _find_existing_csvs(raw_dir: Path) -> dict[str, Path]:
    """Map canonical lowercase table names to matching CSV paths in ``raw_dir``."""
    expected_set = set(EXPECTED_TABLES)
    found: dict[str, Path] = {}
    for csv_path in sorted(raw_dir.glob("*.csv")):
        stem_lower = csv_path.stem.lower()
        if stem_lower in expected_set:
            found[stem_lower] = csv_path
    return found


def download_competition_data(competition: str, raw_dir: Path, force: bool = False) -> Path:
    """Download and extract Kaggle competition CSV files into ``raw_dir``."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    existing = _find_existing_csvs(raw_dir)
    if not force and len(existing) == len(EXPECTED_TABLES):
        logger.info(
            "All %d expected CSV files already exist in %s; skipping download.",
            len(EXPECTED_TABLES),
            raw_dir,
        )
        return raw_dir

    ensure_kaggle_credentials()

    kaggle_exe = shutil.which("kaggle")
    cmd = (
        [kaggle_exe]
        if kaggle_exe
        else [sys.executable, "-m", "kaggle.cli"]
    )
    cmd.extend(["competitions", "download", "-c", competition, "-p", str(raw_dir)])
    if force:
        cmd.append("--force")

    logger.info("Downloading Kaggle competition '%s' to %s...", competition, raw_dir)
    subprocess.run(cmd, check=True)

    # Extract main competition zip and any nested *.csv.zip archives.
    for archive_path in sorted(raw_dir.glob("*.zip")):
        logger.info("Extracting %s...", archive_path.name)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(raw_dir)
        archive_path.unlink()

    for nested_zip in sorted(raw_dir.glob("*.csv.zip")):
        logger.info("Extracting %s...", nested_zip.name)
        with zipfile.ZipFile(nested_zip, "r") as zf:
            zf.extractall(raw_dir)
        nested_zip.unlink()

    return raw_dir


def convert_csv_to_parquet(
    csv_path: Path,
    parquet_path: Path,
    compression: str = "zstd",
) -> dict[str, Any]:
    """Stream-convert a single CSV file to ZSTD Parquet via DuckDB."""
    csv_path = Path(csv_path)
    parquet_path = Path(parquet_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    csv_sql = _sql_literal(csv_path)
    pq_sql = _sql_literal(parquet_path)
    comp_upper = compression.upper()

    conn = duckdb.connect(":memory:")
    try:
        conn.execute(
            f"""
            COPY (
                SELECT * FROM read_csv_auto('{csv_sql}', sample_size=-1)
            ) TO '{pq_sql}' (FORMAT PARQUET, COMPRESSION {comp_upper})
            """
        )
        row_count_res = conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{pq_sql}')"
        ).fetchone()
        rows = int(row_count_res[0]) if row_count_res else 0
        cols = len(conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_sql}')").fetchall())
    finally:
        conn.close()

    csv_mb = csv_path.stat().st_size / (1024 * 1024)
    parquet_mb = parquet_path.stat().st_size / (1024 * 1024)
    reduction_pct = ((csv_mb - parquet_mb) / csv_mb * 100.0) if csv_mb > 0 else 0.0

    return {
        "table": parquet_path.stem,
        "csv_path": str(csv_path),
        "parquet_path": str(parquet_path),
        "rows": rows,
        "cols": cols,
        "csv_mb": round(csv_mb, 2),
        "parquet_mb": round(parquet_mb, 2),
        "size_reduction_pct": round(reduction_pct, 1),
    }


def _read_parquet_stats(parquet_path: Path, csv_path: Path) -> dict[str, Any]:
    """Read row/col counts and file sizes for an already-converted Parquet file."""
    pq_sql = _sql_literal(parquet_path)
    conn = duckdb.connect(":memory:")
    try:
        row_count_res = conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{pq_sql}')"
        ).fetchone()
        rows = int(row_count_res[0]) if row_count_res else 0
        cols = len(conn.execute(f"DESCRIBE SELECT * FROM read_parquet('{pq_sql}')").fetchall())
    finally:
        conn.close()

    csv_mb = csv_path.stat().st_size / (1024 * 1024) if csv_path.exists() else 0.0
    parquet_mb = parquet_path.stat().st_size / (1024 * 1024)
    reduction_pct = ((csv_mb - parquet_mb) / csv_mb * 100.0) if csv_mb > 0 else 0.0

    return {
        "table": parquet_path.stem,
        "csv_path": str(csv_path),
        "parquet_path": str(parquet_path),
        "rows": rows,
        "cols": cols,
        "csv_mb": round(csv_mb, 2),
        "parquet_mb": round(parquet_mb, 2),
        "size_reduction_pct": round(reduction_pct, 1),
    }


def convert_all_tables(
    raw_dir: Path,
    parquet_dir: Path,
    force: bool = False,
    delete_csv: bool = False,
) -> list[dict[str, Any]]:
    """Convert all recognized Home Credit CSV tables in ``raw_dir`` to Parquet."""
    raw_dir = Path(raw_dir)
    parquet_dir = Path(parquet_dir)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    found_csvs = _find_existing_csvs(raw_dir)
    if not found_csvs:
        raise FileNotFoundError(
            f"No expected Home Credit CSV files found in {raw_dir}. "
            f"Expected stems: {', '.join(EXPECTED_TABLES)}"
        )

    results: list[dict[str, Any]] = []
    for table_name in EXPECTED_TABLES:
        csv_path = found_csvs.get(table_name)
        if csv_path is None:
            logger.warning("Expected CSV for table '%s' not found in %s.", table_name, raw_dir)
            continue

        parquet_path = parquet_dir / f"{table_name}.parquet"
        if parquet_path.exists() and not force:
            logger.info("Parquet %s already exists; skipping conversion.", parquet_path.name)
            stats = _read_parquet_stats(parquet_path, csv_path)
            results.append(stats)
            continue

        logger.info("Converting %s -> %s...", csv_path.name, parquet_path.name)
        stats = convert_csv_to_parquet(csv_path, parquet_path)
        results.append(stats)
        logger.info(
            "Converted %s: %d rows, %d cols (%.2f MB -> %.2f MB, -%.1f%%)",
            table_name,
            stats["rows"],
            stats["cols"],
            stats["csv_mb"],
            stats["parquet_mb"],
            stats["size_reduction_pct"],
        )
        if delete_csv and csv_path.exists():
            csv_path.unlink()
            logger.info("Deleted raw CSV %s after Parquet conversion.", csv_path.name)

    return results


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for automated Kaggle download and Parquet conversion."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Download Home Credit dataset from Kaggle and convert CSVs to ZSTD Parquet."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip Kaggle download and convert CSV files already present in raw_data_dir.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download and/or re-conversion even if target files exist.",
    )
    parser.add_argument(
        "--delete-csv",
        action="store_true",
        help="Delete raw CSV files after successful Parquet conversion.",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if not args.skip_download:
        download_competition_data(
            competition=cfg.data.kaggle_competition,
            raw_dir=cfg.paths.raw_data_dir,
            force=args.force,
        )

    stats = convert_all_tables(
        raw_dir=cfg.paths.raw_data_dir,
        parquet_dir=cfg.paths.parquet_data_dir,
        force=args.force,
        delete_csv=args.delete_csv,
    )
    logger.info("Ingestion complete: %d table(s) ready in %s.", len(stats), cfg.paths.parquet_data_dir)


if __name__ == "__main__":
    main()
