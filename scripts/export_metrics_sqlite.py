from __future__ import annotations

import argparse
import sqlite3
from datetime import date, datetime
from pathlib import Path

import polars as pl


METRICS_ROOT = Path("data/analytics/metrics")
DEFAULT_OUTPUT = Path("data/exports/kyoto_bus_metrics.sqlite3")

TABLE_SOURCES = {
    "period_stop_delay": METRICS_ROOT / "period/stop_delay.parquet",
    "period_route_delay": METRICS_ROOT / "period/route_delay.parquet",
    "period_timeband_delay": METRICS_ROOT / "period/timeband_delay.parquet",
    "daily_stop_delay": METRICS_ROOT / "stop_delay",
    "daily_route_delay": METRICS_ROOT / "route_delay",
    "daily_timeband_delay": METRICS_ROOT / "timeband_delay",
}

INDEX_COLUMNS = {
    "period_stop_delay": ["static_route_id", "static_stop_id"],
    "period_route_delay": ["static_route_id"],
    "period_timeband_delay": ["static_route_id", "time_band"],
    "daily_stop_delay": ["service_date", "static_route_id", "static_stop_id"],
    "daily_route_delay": ["service_date", "static_route_id"],
    "daily_timeband_delay": ["service_date", "static_route_id", "time_band"],
}


def sqlite_type(dtype: pl.DataType) -> str:
    if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Boolean):
        return "INTEGER"
    if dtype in (pl.Float32, pl.Float64):
        return "REAL"
    return "TEXT"


def sql_value(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return value


def load_source(source: Path) -> pl.DataFrame:
    if source.is_dir():
        files = sorted(source.glob("date=*/data.parquet"))
        if not files:
            raise FileNotFoundError(f"No daily Parquet partitions in {source}")
        return pl.concat([pl.read_parquet(p) for p in files], how="diagonal")
    if not source.exists():
        raise FileNotFoundError(f"Required metrics file not found: {source}")
    return pl.read_parquet(source)


def write_table(conn: sqlite3.Connection, table: str, df: pl.DataFrame) -> None:
    if df.is_empty():
        raise ValueError(f"Refusing to export empty table: {table}")

    columns = df.columns
    definitions = ", ".join(
        f'"{col}" {sqlite_type(df.schema[col])}' for col in columns
    )
    quoted_columns = ", ".join(f'"{col}"' for col in columns)
    placeholders = ", ".join("?" for _ in columns)

    conn.execute(f'DROP TABLE IF EXISTS "{table}"')
    conn.execute(f'CREATE TABLE "{table}" ({definitions})')

    insert_sql = (
        f'INSERT INTO "{table}" ({quoted_columns}) '
        f'VALUES ({placeholders})'
    )
    conn.executemany(
        insert_sql,
        (
            tuple(sql_value(v) for v in row)
            for row in df.iter_rows()
        ),
    )

    for index, col in enumerate(INDEX_COLUMNS.get(table, [])):
        if col not in columns:
            continue
        conn.execute(
            f'CREATE INDEX "idx_{table}_{index}" '
            f'ON "{table}" ("{col}")'
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export daily and period delay metrics to SQLite for Flutter."
    )
    parser.add_argument("--metrics-root", type=Path, default=METRICS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.output.exists() and not args.force:
        raise SystemExit(
            f"Output already exists: {args.output}. Use --force to replace it."
        )

    sources = {
        name: (args.metrics_root / source.relative_to(METRICS_ROOT))
        for name, source in TABLE_SOURCES.items()
    }

    frames = {name: load_source(source) for name, source in sources.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.exists():
        args.output.unlink()

    with sqlite3.connect(args.output) as conn:
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("BEGIN")

        for table, frame in frames.items():
            write_table(conn, table, frame)
            count = conn.execute(
                f'SELECT COUNT(*) FROM "{table}"'
            ).fetchone()[0]
            print(f"{table}: {count:,} rows")

        conn.execute("""
            CREATE TABLE app_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        metadata = [
            ("schema_version", "1"),
            ("data_start_date", "2026-10-28"),
            ("data_end_date", "2026-12-02"),
            ("timezone", "Asia/Tokyo"),
            ("delay_unit", "seconds"),
            ("on_time_threshold_seconds", "300"),
            ("source", "GTFS-RT latest stop state + GTFS Static"),
        ]
        conn.executemany(
            "INSERT INTO app_metadata(key, value) VALUES (?, ?)",
            metadata,
        )
        conn.commit()

        check = conn.execute("PRAGMA integrity_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"SQLite integrity_check failed: {check}")

    print(f"SQLite integrity_check: ok")
    print(f"Database: {args.output}")
    print(f"Size: {args.output.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
