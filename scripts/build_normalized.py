from __future__ import annotations

import argparse
from pathlib import Path
import sys

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kyoto_bus.transformations.normalize import (  # noqa: E402
    RT_DATASETS,
    find_static_zip,
    load_assignment,
    load_static,
    normalize_frame,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize daily GTFS-RT Parquet files using assigned GTFS Static."
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--date", action="append", dest="dates",
                        help="RT date YYYY-MM-DD; repeatable. Default: all assigned dates.")
    parser.add_argument("--dataset", choices=RT_DATASETS, action="append",
                        help="Dataset to process; repeatable. Default: both.")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing normalized output partitions.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    assignment_path = root / "data/metadata/static_assignment.csv"
    static_dir = root / "data/raw/static_gtfs"
    raw_root = root / "data/processed"
    output_root = root / "data/analytics/normalized"
    report_root = root / "reports"

    if not assignment_path.exists():
        raise FileNotFoundError(assignment_path)
    assignment = load_assignment(assignment_path)
    dates = sorted(args.dates or assignment.keys())
    datasets = args.dataset or list(RT_DATASETS)
    quality_records = []

    for rt_date in dates:
        if rt_date not in assignment:
            raise ValueError(f"No Static assignment for RT date {rt_date}")
        static_date = assignment[rt_date]
        static_zip = find_static_zip(static_dir, static_date)
        static = load_static(static_zip)

        for dataset in datasets:
            source = raw_root / dataset / f"date={rt_date}" / "data.parquet"
            destination = output_root / dataset / f"date={rt_date}" / "data.parquet"
            if not source.exists():
                print(f"SKIP missing input: {source}")
                continue
            if destination.exists() and not args.force:
                print(f"SKIP existing output (use --force): {destination}")
                continue

            frame = pl.read_parquet(source)
            normalized, quality = normalize_frame(
                frame, dataset, static, rt_date, static_date
            )
            destination.parent.mkdir(parents=True, exist_ok=True)
            normalized.write_parquet(
                destination,
                compression="zstd",
                statistics=True,
            )
            quality["static_zip"] = static_zip.name
            quality["output_path"] = str(destination.relative_to(root))
            quality_records.append(quality)
            print(
                f"OK {dataset} {rt_date}: {frame.height:,} -> "
                f"{normalized.height:,}; trip match "
                f"{quality['static_trip_match_rate']:.2%}"
            )

    if quality_records:
        report_root.mkdir(parents=True, exist_ok=True)
        report_path = report_root / "normalized_quality_summary.csv"
        new_report = pl.DataFrame(quality_records)
        if report_path.exists() and not args.force:
            old = pl.read_csv(report_path, infer_schema_length=0)
            key_cols = ["rt_date", "dataset"]
            old = old.join(
                new_report.select(key_cols),
                on=key_cols,
                how="anti",
            )
            new_report = pl.concat([old, new_report], how="diagonal_relaxed")
        new_report.sort(["rt_date", "dataset"]).write_csv(report_path)
        print(f"Quality report: {report_path}")
    else:
        print("No partitions were written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
