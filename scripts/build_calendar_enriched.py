from __future__ import annotations

import argparse
import csv
import io
import zipfile
from datetime import date, datetime
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DEDUP_DIR = ROOT / "data/analytics/deduplicated"
STATIC_DIR = ROOT / "data/raw/static_gtfs"
ASSIGNMENT_PATH = ROOT / "data/metadata/static_assignment.csv"
OUTPUT_DIR = ROOT / "data/analytics/calendar_enriched"
REPORT_PATH = ROOT / "reports/calendar_enriched_quality_summary.csv"
DATASETS = ("trip_updates", "vehicle_positions")
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def parse_gtfs_date(value: str | None) -> date | None:
    if not value:
        return None
    value = value.strip()
    for fmt in ("%Y%m%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            pass
    return None


def read_zip_csv(archive: zipfile.ZipFile, filename: str) -> pl.DataFrame:
    with archive.open(filename) as handle:
        return pl.read_csv(io.BytesIO(handle.read()), infer_schema_length=0)


def load_static_calendar(static_zip: Path) -> tuple[dict[str, dict], dict[tuple[str, date], int]]:
    """Return weekly calendar definitions and date-specific exceptions."""
    with zipfile.ZipFile(static_zip) as archive:
        names = set(archive.namelist())
        required = {"trips.txt", "calendar.txt", "calendar_dates.txt"}
        missing = required - names
        if missing:
            raise ValueError(f"{static_zip.name}: missing GTFS files: {sorted(missing)}")

        trips = read_zip_csv(archive, "trips.txt")
        calendar = read_zip_csv(archive, "calendar.txt")
        exceptions = read_zip_csv(archive, "calendar_dates.txt")

    weekly: dict[str, dict] = {}
    for row in calendar.iter_rows(named=True):
        service_id = row.get("service_id")
        if not service_id:
            continue
        weekly[service_id] = {
            "start_date": parse_gtfs_date(row.get("start_date")),
            "end_date": parse_gtfs_date(row.get("end_date")),
            "weekdays": tuple(str(row.get(day, "0")) == "1" for day in WEEKDAYS),
        }

    exception_map: dict[tuple[str, date], int] = {}
    for row in exceptions.iter_rows(named=True):
        service_id = row.get("service_id")
        exception_date = parse_gtfs_date(row.get("date"))
        if service_id and exception_date:
            exception_map[(service_id, exception_date)] = int(row["exception_type"])

    # Keep this set for diagnostics: service IDs present in trips but absent from
    # both calendar files should remain unknown, not be treated as inactive.
    trip_service_ids = set(trips.get_column("service_id").drop_nulls().to_list())
    return {
        "weekly": weekly,
        "exceptions": exception_map,
        "trip_service_ids": trip_service_ids,
    }, exception_map


def calendar_status(service_id: str | None, service_date: date | None, calendar_data: dict) -> tuple[bool | None, str]:
    if not service_id or not service_date:
        return None, "unknown_missing_key"

    exception = calendar_data["exceptions"].get((service_id, service_date))
    if exception == 1:
        return True, "exception_added"
    if exception == 2:
        return False, "exception_removed"

    definition = calendar_data["weekly"].get(service_id)
    if definition is None:
        return None, "unknown_no_calendar"

    start_date = definition["start_date"]
    end_date = definition["end_date"]
    if start_date is None or end_date is None or not (start_date <= service_date <= end_date):
        return None, "unknown_outside_calendar_range"

    return definition["weekdays"][service_date.weekday()], "weekly_calendar"


def resolve_static_zip(static_date: str) -> Path:
    candidates = sorted(STATIC_DIR.glob(f"*{static_date.replace('-', '')}*.zip"))
    if not candidates:
        raise FileNotFoundError(f"No Static GTFS ZIP found for static_date={static_date}")
    if len(candidates) > 1:
        # Prefer the exact date match; fail rather than choose ambiguously.
        exact = [p for p in candidates if static_date.replace("-", "") in p.name]
        if len(exact) != 1:
            raise RuntimeError(f"Ambiguous Static GTFS ZIP for {static_date}: {candidates}")
        return exact[0]
    return candidates[0]


def build_partition(dataset: str, rt_date: str, static_date: str, static_zip: Path, force: bool) -> dict:
    input_path = DEDUP_DIR / dataset / f"date={rt_date}" / "data.parquet"
    output_path = OUTPUT_DIR / dataset / f"date={rt_date}" / "data.parquet"
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if output_path.exists() and not force:
        existing = pl.read_parquet(output_path)
        return {
            "dataset": dataset,
            "rt_date": rt_date,
            "static_date": static_date,
            "status": "skipped",
            "input_rows": None,
            "output_rows": existing.height,
            "active_rows": existing.filter(pl.col("service_calendar_active") == True).height,
            "inactive_rows": existing.filter(pl.col("service_calendar_active") == False).height,
            "unknown_rows": existing.filter(pl.col("service_calendar_active").is_null()).height,
            "output_path": str(output_path.relative_to(ROOT)),
        }

    df = pl.read_parquet(input_path)
    calendar_data, _ = load_static_calendar(static_zip)

    # start_date is the GTFS-RT service date. Fall back to the file partition date
    # only when it is absent or malformed.
    df = df.with_columns(
        pl.coalesce(
            pl.col("start_date").cast(pl.String).str.strptime(pl.Date, "%Y%m%d", strict=False),
            pl.col("start_date").cast(pl.String).str.strptime(pl.Date, "%Y-%m-%d", strict=False),
            pl.lit(date.fromisoformat(rt_date)),
        ).alias("service_date")
    )

    keys = df.select("static_service_id", "service_date").unique()
    lookup_rows = []
    for row in keys.iter_rows(named=True):
        service_id = row["static_service_id"]
        service_date = row["service_date"]
        active, source = calendar_status(service_id, service_date, calendar_data)
        lookup_rows.append({
            "static_service_id": service_id,
            "service_date": service_date,
            "service_calendar_active": active,
            "service_calendar_source": source,
        })

    lookup = pl.DataFrame(
        lookup_rows,
        schema={
            "static_service_id": pl.String,
            "service_date": pl.Date,
            "service_calendar_active": pl.Boolean,
            "service_calendar_source": pl.String,
        },
    )
    result = df.join(lookup, on=["static_service_id", "service_date"], how="left")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp.parquet")
    result.write_parquet(temp_path, compression="zstd")
    temp_path.replace(output_path)

    active_rows = result.filter(pl.col("service_calendar_active") == True).height
    inactive_rows = result.filter(pl.col("service_calendar_active") == False).height
    unknown_rows = result.filter(pl.col("service_calendar_active").is_null()).height
    if active_rows + inactive_rows + unknown_rows != df.height:
        raise AssertionError(f"Calendar status row counts do not reconcile: {dataset} {rt_date}")

    return {
        "dataset": dataset,
        "rt_date": rt_date,
        "static_date": static_date,
        "status": "created",
        "input_rows": df.height,
        "output_rows": result.height,
        "active_rows": active_rows,
        "inactive_rows": inactive_rows,
        "unknown_rows": unknown_rows,
        "output_path": str(output_path.relative_to(ROOT)),
    }


def load_assignments() -> dict[str, str]:
    with ASSIGNMENT_PATH.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    required = {"rt_date", "static_date"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"{ASSIGNMENT_PATH} must contain columns {sorted(required)}")
    return {row["rt_date"]: row["static_date"] for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply GTFS service calendars to deduplicated GTFS-RT data.")
    parser.add_argument("--date", help="Process one RT date (YYYY-MM-DD).")
    parser.add_argument("--dataset", choices=DATASETS, help="Process one dataset.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing outputs.")
    args = parser.parse_args()

    assignments = load_assignments()
    datasets = [args.dataset] if args.dataset else list(DATASETS)
    dates = [args.date] if args.date else sorted(assignments)
    summaries = []

    for rt_date in dates:
        if rt_date not in assignments:
            raise ValueError(f"No Static assignment found for RT date {rt_date}")
        static_date = assignments[rt_date]
        static_zip = resolve_static_zip(static_date)
        for dataset in datasets:
            print(f"Processing: {dataset} / date={rt_date} (Static={static_date})")
            summary = build_partition(dataset, rt_date, static_date, static_zip, args.force)
            summaries.append(summary)
            print(
                f"  status={summary['status']}, rows={summary['output_rows']:,}, "
                f"active={summary['active_rows']:,}, inactive={summary['inactive_rows']:,}, "
                f"unknown={summary['unknown_rows']:,}"
            )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(summaries).write_csv(REPORT_PATH)
    print(f"\nSaved report: {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
