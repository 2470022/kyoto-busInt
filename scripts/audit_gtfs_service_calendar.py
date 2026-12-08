from __future__ import annotations

import csv
import io
import re
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "data/raw/static_gtfs"
RT_DIR = ROOT / "data/processed"
ASSIGNMENT_PATH = ROOT / "data/metadata/static_assignment.csv"
REPORT_DIR = ROOT / "reports"

WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)


def parse_date(value: str | None) -> date | None:
    """YYYYMMDD または YYYY-MM-DD を date に変換する。"""
    if value is None:
        return None

    value = str(value).strip()
    if not value:
        return None

    value = value.removesuffix(".0")

    try:
        if "-" in value:
            return date.fromisoformat(value)
        return date(
            int(value[0:4]),
            int(value[4:6]),
            int(value[6:8]),
        )
    except (ValueError, TypeError):
        return None


def read_csv_from_zip(
    archive: zipfile.ZipFile,
    filename: str,
) -> list[dict[str, str]]:
    """ZIP内のGTFS CSVを読み込む。"""
    with archive.open(filename) as f:
        text = io.TextIOWrapper(f, encoding="utf-8-sig", newline="")
        return list(csv.DictReader(text))


def load_static(zip_path: Path) -> tuple[dict, dict, dict]:
    """Static ZIPから便・運行カレンダーを読み込む。"""
    with zipfile.ZipFile(zip_path) as archive:
        names = set(archive.namelist())

        required = {"trips.txt", "calendar.txt", "calendar_dates.txt"}
        missing = required - names
        if missing:
            raise ValueError(f"{zip_path.name}: 不足ファイル {sorted(missing)}")

        trips_rows = read_csv_from_zip(archive, "trips.txt")
        calendar_rows = read_csv_from_zip(archive, "calendar.txt")
        exception_rows = read_csv_from_zip(archive, "calendar_dates.txt")

    trips = {
        row["trip_id"]: row["service_id"]
        for row in trips_rows
    }

    calendars = {}
    for row in calendar_rows:
        calendars[row["service_id"]] = row

    exceptions = {}
    for row in exception_rows:
        service_date = parse_date(row["date"])
        if service_date is None:
            continue

        key = (row["service_id"], service_date)
        exceptions[key] = row["exception_type"]

    return trips, calendars, exceptions


def is_service_active(
    service_id: str,
    service_date: date,
    calendars: dict,
    exceptions: dict,
) -> bool | None:
    """対象日のservice_idが有効か判定する。"""

    # calendar_datesの例外を最優先する
    exception = exceptions.get((service_id, service_date))
    if exception == "1":
        return True
    if exception == "2":
        return False

    row = calendars.get(service_id)
    if row is None:
        return None

    start_date = parse_date(row.get("start_date"))
    end_date = parse_date(row.get("end_date"))

    if start_date is None or end_date is None:
        return None

    if not start_date <= service_date <= end_date:
        return False

    weekday_column = WEEKDAYS[service_date.weekday()]
    return row.get(weekday_column) == "1"


def load_assignments() -> list[dict[str, str]]:
    with ASSIGNMENT_PATH.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def static_zip_by_date() -> dict[str, Path]:
    result = {}

    for path in STATIC_DIR.glob("*.zip"):
        match = re.search(r"(\d{8})", path.name)
        if not match:
            continue

        snapshot_date = date(
            int(match.group(1)[0:4]),
            int(match.group(1)[4:6]),
            int(match.group(1)[6:8]),
        ).isoformat()

        result[snapshot_date] = path

    return result


def load_rt_pairs(dataset: str, rt_date: str) -> set[tuple[str, str]]:
    """RTから一意なtrip_id/start_dateの組み合わせを取得する。"""
    parquet_path = (
        RT_DIR
        / dataset
        / f"date={rt_date}"
        / "data.parquet"
    )

    if not parquet_path.exists():
        raise FileNotFoundError(parquet_path)

    frame = (
        pl.scan_parquet(parquet_path)
        .select(
            pl.col("trip_id").cast(pl.String),
            pl.col("start_date").cast(pl.String),
        )
        .unique()
        .collect()
    )

    return {
        (trip_id.strip(), (start_date or "").strip())
        for trip_id, start_date in frame.iter_rows()
        if trip_id and trip_id.strip()
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    assignments = load_assignments()
    zip_files = static_zip_by_date()

    static_cache = {}
    summary_rows = []
    anomaly_rows = []

    for assignment in assignments:
        rt_date = assignment["rt_date"]
        static_date = assignment["static_date"]

        if static_date not in zip_files:
            raise FileNotFoundError(
                f"対応するStatic ZIPがありません: {static_date}"
            )

        if static_date not in static_cache:
            static_cache[static_date] = load_static(zip_files[static_date])

        trips, calendars, exceptions = static_cache[static_date]

        for dataset in ("trip_updates", "vehicle_positions"):
            pairs = load_rt_pairs(dataset, rt_date)

            counts = Counter()
            for trip_id, raw_start_date in sorted(pairs):
                service_date = parse_date(raw_start_date)
                inferred = service_date is None

                if inferred:
                    service_date = date.fromisoformat(rt_date)

                counts["total_pairs"] += 1
                if inferred:
                    counts["inferred_start_date_pairs"] += 1

                service_id = trips.get(trip_id)

                if service_id is None:
                    status = "trip_not_found"
                    counts[status] += 1

                else:
                    counts["trip_found"] += 1
                    active = is_service_active(
                        service_id,
                        service_date,
                        calendars,
                        exceptions,
                    )

                    if active is True:
                        status = "service_active"
                    elif active is False:
                        status = "service_inactive"
                    else:
                        status = "service_unknown"

                    counts[status] += 1

                if status != "service_active":
                    anomaly_rows.append(
                        {
                            "rt_date": rt_date,
                            "dataset": dataset,
                            "static_date": static_date,
                            "trip_id": trip_id,
                            "start_date": raw_start_date,
                            "effective_service_date": service_date.isoformat(),
                            "start_date_inferred": inferred,
                            "service_id": service_id or "",
                            "status": status,
                        }
                    )

            total = counts["total_pairs"]
            active = counts["service_active"]

            summary_rows.append(
                {
                    "rt_date": rt_date,
                    "dataset": dataset,
                    "static_date": static_date,
                    "unique_trip_date_pairs": total,
                    "trip_found": counts["trip_found"],
                    "trip_not_found": counts["trip_not_found"],
                    "service_active": active,
                    "service_inactive": counts["service_inactive"],
                    "service_unknown": counts["service_unknown"],
                    "inferred_start_date_pairs": counts[
                        "inferred_start_date_pairs"
                    ],
                    "active_rate_pct": (
                        round(active / total * 100, 4)
                        if total
                        else None
                    ),
                }
            )

            print(
                f"{rt_date} {dataset}: "
                f"pairs={total:,}, "
                f"active={active:,}, "
                f"not_found={counts['trip_not_found']:,}, "
                f"inactive={counts['service_inactive']:,}, "
                f"unknown={counts['service_unknown']:,}"
            )

    summary_path = REPORT_DIR / "gtfs_service_calendar_summary.csv"
    anomaly_path = REPORT_DIR / "gtfs_service_calendar_anomalies.csv"

    summary_fields = [
        "rt_date",
        "dataset",
        "static_date",
        "unique_trip_date_pairs",
        "trip_found",
        "trip_not_found",
        "service_active",
        "service_inactive",
        "service_unknown",
        "inferred_start_date_pairs",
        "active_rate_pct",
    ]

    anomaly_fields = [
        "rt_date",
        "dataset",
        "static_date",
        "trip_id",
        "start_date",
        "effective_service_date",
        "start_date_inferred",
        "service_id",
        "status",
    ]

    for path, rows, fields in (
        (summary_path, summary_rows, summary_fields),
        (anomaly_path, anomaly_rows, anomaly_fields),
    ):
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    print("\n=== 完了 ===")
    print(f"集計: {summary_path}")
    print(f"不一致明細: {anomaly_path}")
    print(f"集計行数: {len(summary_rows)}")
    print(f"不一致明細行数: {len(anomaly_rows)}")


if __name__ == "__main__":
    main()
