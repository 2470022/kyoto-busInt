from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


NORMALIZED_DIR = Path("data/analytics/normalized")
OUTPUT_DIR = Path("data/analytics/deduplicated")
REPORT_PATH = Path("reports/deduplicated_quality_summary.csv")

DATASETS = ["trip_updates", "vehicle_positions"]


def build_partition(
    dataset: str,
    input_path: Path,
    output_path: Path,
    force: bool = False,
) -> dict:
    if output_path.exists() and not force:
        print(f"SKIP (already exists): {output_path}")
        return {
            "dataset": dataset,
            "date": input_path.parent.name.removeprefix("date="),
            "status": "skipped",
        }

    print(f"Processing: {dataset} / {input_path.parent.name}")

    df = pl.read_parquet(input_path)
    input_rows = df.height

    if "file_name" not in df.columns:
        raise ValueError(f"file_name column not found: {input_path}")

    compare_cols = [col for col in df.columns if col != "file_name"]

    # file_name以外の全列が一致する行を1グループにまとめる。
    result = df.group_by(compare_cols).agg(
        pl.col("file_name")
        .unique()
        .sort()
        .alias("source_file_names"),
        pl.col("file_name")
        .n_unique()
        .alias("source_file_count"),
        pl.len().alias("source_record_count"),
    )

    output_rows = result.height
    removed_rows = input_rows - output_rows

    # 元レコード数が保存されていることを検証する。
    represented_rows = result["source_record_count"].sum()

    if represented_rows != input_rows:
        raise RuntimeError(
            f"Record count mismatch: input={input_rows}, "
            f"represented={represented_rows}"
        )

    if output_rows > input_rows:
        raise RuntimeError(
            f"Output has more rows than input: {output_path}"
        )

    # 出力先に一時ファイルを書いてから置き換える。
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name("data.tmp.parquet")

    try:
        result.write_parquet(temp_path, compression="zstd")
        temp_path.replace(output_path)
    finally:
        if temp_path.exists():
            temp_path.unlink()

    multi_file_groups = result.filter(
        pl.col("source_file_count") > 1
    )

    summary = {
        "dataset": dataset,
        "date": input_path.parent.name.removeprefix("date="),
        "status": "created",
        "input_rows": input_rows,
        "output_rows": output_rows,
        "removed_rows": removed_rows,
        "removed_rate": (
            removed_rows / input_rows if input_rows else 0.0
        ),
        "multi_file_groups": multi_file_groups.height,
        "max_source_file_count": (
            result["source_file_count"].max() or 0
        ),
        "output_path": str(output_path),
    }

    print(
        f"  input={input_rows:,}, output={output_rows:,}, "
        f"removed={removed_rows:,}"
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build deduplicated GTFS-RT Parquet partitions."
    )
    parser.add_argument(
        "--date",
        help="Process only this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--dataset",
        choices=DATASETS,
        help="Process only this dataset.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing output partitions.",
    )
    args = parser.parse_args()

    selected_datasets = (
        [args.dataset] if args.dataset else DATASETS
    )

    summaries = []

    for dataset in selected_datasets:
        input_root = NORMALIZED_DIR / dataset

        paths = sorted(input_root.glob("date=*/data.parquet"))

        if args.date:
            paths = [
                path for path in paths
                if path.parent.name == f"date={args.date}"
            ]

        if not paths:
            print(f"No input partitions found: {dataset}")
            continue

        for input_path in paths:
            date_partition = input_path.parent.name
            output_path = (
                OUTPUT_DIR
                / dataset
                / date_partition
                / "data.parquet"
            )

            summary = build_partition(
                dataset=dataset,
                input_path=input_path,
                output_path=output_path,
                force=args.force,
            )
            summaries.append(summary)

    if summaries:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(summaries).write_csv(REPORT_PATH)

        print("\n===== BUILD SUMMARY =====")
        print(pl.DataFrame(summaries))
        print(f"\nSaved report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
