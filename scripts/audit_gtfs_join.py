from __future__ import annotations

import csv
import re
from datetime import date
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = ROOT / "data/raw/static_gtfs"
PROCESSED_DIR = ROOT / "data/processed"
REPORT_DIR = ROOT / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


def read_gtfs_table(zf: ZipFile, table: str) -> pl.DataFrame:
    """ZIP内のGTFS CSVを全カラム文字列として読み込む。"""
    name = next(
        (n for n in zf.namelist() if n.split("/")[-1] == f"{table}.txt"),
        None,
    )
    if name is None:
        raise FileNotFoundError(f"{table}.txt not found in {zf.filename}")

    return pl.read_csv(
        BytesIO(zf.read(name)),
        infer_schema=False,
        encoding="utf8",
    )


def snapshot_date(path: Path) -> date:
    match = re.search(r"(\d{8})_", path.name)
    if not match:
        raise ValueError(f"Cannot extract date from {path.name}")
    return date.fromisoformat(
        f"{match.group(1)[:4]}-{match.group(1)[4:6]}-{match.group(1)[6:]}"
    )


def count(df: pl.DataFrame) -> int:
    return df.height


def matched_count(
    source: pl.DataFrame,
    target: pl.DataFrame,
    keys: list[str],
    target_name: str,
) -> int:
    """sourceの行のうち、targetにキーが存在する行数。"""
    target_keys = target.select(keys).unique().with_columns(
        pl.lit(True).alias("_matched")
    )
    joined = source.join(target_keys, on=keys, how="left")
    return joined.filter(pl.col("_matched").fill_null(False)).height


def duplicate_count(df: pl.DataFrame, keys: list[str]) -> int:
    return (
        df.group_by(keys)
        .len()
        .filter(pl.col("len") > 1)
        .height
    )


def load_snapshot(path: Path) -> dict[str, pl.DataFrame]:
    with ZipFile(path) as zf:
        tables = {
            name: read_gtfs_table(zf, name)
            for name in (
                "routes",
                "trips",
                "stops",
                "stop_times",
                "calendar",
                "calendar_dates",
            )
        }

    # GTFSのIDは数値ではなく文字列として扱う。
    for table, columns in {
        "routes": ["route_id"],
        "trips": ["trip_id", "route_id", "service_id"],
        "stops": ["stop_id"],
        "stop_times": ["trip_id", "stop_id"],
    }.items():
        tables[table] = tables[table].with_columns(
            [pl.col(c).cast(pl.String) for c in columns]
        )

    tables["stop_times"] = tables["stop_times"].with_columns(
        pl.col("stop_sequence").cast(pl.Int64, strict=False)
    )

    return tables


def audit_static(
    snapshot_name: str,
    tables: dict[str, pl.DataFrame],
) -> list[dict]:
    routes = tables["routes"]
    trips = tables["trips"]
    stops = tables["stops"]
    stop_times = tables["stop_times"]

    checks = [
        ("routes.route_id duplicate groups",
         duplicate_count(routes, ["route_id"])),
        ("trips.trip_id duplicate groups",
         duplicate_count(trips, ["trip_id"])),
        ("stops.stop_id duplicate groups",
         duplicate_count(stops, ["stop_id"])),
        ("stop_times trip_id+stop_sequence duplicate groups",
         duplicate_count(stop_times, ["trip_id", "stop_sequence"])),
        ("trips.route_id missing in routes",
         trips.join(routes.select("route_id").unique(),
                    on="route_id", how="anti").height),
        ("stop_times.trip_id missing in trips",
         stop_times.join(trips.select("trip_id").unique(),
                         on="trip_id", how="anti").height),
        ("stop_times.stop_id missing in stops",
         stop_times.join(stops.select("stop_id").unique(),
                         on="stop_id", how="anti").height),
    ]

    return [
        {
            "snapshot": snapshot_name,
            "check": name,
            "value": value,
        }
        for name, value in checks
    ]


def main() -> None:
    static_paths = sorted(STATIC_DIR.glob("*.zip"))
    snapshots = [(snapshot_date(p), p) for p in static_paths]

    if not snapshots:
        raise FileNotFoundError(f"No GTFS Static ZIP files in {STATIC_DIR}")

    loaded = {
        day: (path, load_snapshot(path))
        for day, path in snapshots
    }

    static_results = []
    for day, (path, tables) in loaded.items():
        static_results.extend(audit_static(path.name, tables))

    rt_results = []

    for dataset in ("trip_updates", "vehicle_positions"):
        partition_dirs = sorted(
            (PROCESSED_DIR / dataset).glob("date=*")
        )

        for partition in partition_dirs:
            date_text = partition.name.removeprefix("date=")
            rt_date = date.fromisoformat(date_text)
            parquet_path = partition / "data.parquet"

            if not parquet_path.exists():
                continue

            eligible = [
                d for d in loaded if d <= rt_date
            ]
            if not eligible:
                print(f"SKIP: no Static snapshot for {rt_date}")
                continue

            selected_date = max(eligible)
            static_path, tables = loaded[selected_date]

            rt = pl.read_parquet(parquet_path)

            # IDの型を揃える。元Parquetは変更しない。
            id_columns = [
                c for c in ("trip_id", "route_id", "stop_id")
                if c in rt.columns
            ]
            rt = rt.with_columns(
                [pl.col(c).cast(pl.String) for c in id_columns]
            )

            total = count(rt)

            if dataset == "trip_updates":
                checks = [
                    ("trip_id", tables["trips"], ["trip_id"]),
                    ("route_id", tables["routes"], ["route_id"]),
                    ("stop_id", tables["stops"], ["stop_id"]),
                ]

                for label, target, keys in checks:
                    matched = matched_count(rt, target, keys, label)
                    rt_results.append({
                        "dataset": dataset,
                        "date": date_text,
                        "static_snapshot": selected_date.isoformat(),
                        "static_file": static_path.name,
                        "check": label,
                        "rows": total,
                        "matched_rows": matched,
                        "unmatched_rows": total - matched,
                        "match_rate_pct": round(
                            matched / total * 100, 4
                        ) if total else None,
                    })

                if "stop_sequence" in rt.columns:
                    rt_with_sequence = rt.with_columns(
                        pl.col("stop_sequence").cast(
                            pl.Int64, strict=False
                        )
                    )
                    matched = matched_count(
                        rt_with_sequence,
                        tables["stop_times"],
                        ["trip_id", "stop_sequence"],
                        "trip_id+stop_sequence",
                    )
                    rt_results.append({
                        "dataset": dataset,
                        "date": date_text,
                        "static_snapshot": selected_date.isoformat(),
                        "static_file": static_path.name,
                        "check": "trip_id+stop_sequence",
                        "rows": total,
                        "matched_rows": matched,
                        "unmatched_rows": total - matched,
                        "match_rate_pct": round(
                            matched / total * 100, 4
                        ) if total else None,
                    })

            else:
                checks = [
                    ("trip_id", tables["trips"], ["trip_id"]),
                    ("route_id", tables["routes"], ["route_id"]),
                ]

                for label, target, keys in checks:
                    matched = matched_count(rt, target, keys, label)
                    rt_results.append({
                        "dataset": dataset,
                        "date": date_text,
                        "static_snapshot": selected_date.isoformat(),
                        "static_file": static_path.name,
                        "check": label,
                        "rows": total,
                        "matched_rows": matched,
                        "unmatched_rows": total - matched,
                        "match_rate_pct": round(
                            matched / total * 100, 4
                        ) if total else None,
                    })

            print(
                f"Audited {dataset} {date_text} "
                f"using Static {selected_date}"
            )

    static_csv = REPORT_DIR / "gtfs_static_integrity.csv"
    rt_csv = REPORT_DIR / "gtfs_rt_join_audit.csv"

    with static_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["snapshot", "check", "value"]
        )
        writer.writeheader()
        writer.writerows(static_results)

    rt_fields = [
        "dataset", "date", "static_snapshot", "static_file",
        "check", "rows", "matched_rows", "unmatched_rows",
        "match_rate_pct",
    ]
    with rt_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rt_fields)
        writer.writeheader()
        writer.writerows(rt_results)

    print("\n===== Static integrity =====")
    for row in static_results:
        if row["value"] != 0:
            print(row)

    print("\n===== RT join audit =====")
    for row in rt_results:
        print(
            f'{row["dataset"]:18} {row["date"]} '
            f'{row["check"]:24} '
            f'{row["match_rate_pct"]}% '
            f'({row["matched_rows"]:,}/{row["rows"]:,})'
        )

    print(f"\nReports written:")
    print(f"  {static_csv}")
    print(f"  {rt_csv}")


if __name__ == "__main__":
    main()
