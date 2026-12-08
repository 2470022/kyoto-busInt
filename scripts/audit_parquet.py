from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "processed"
REPORT_DIR = PROJECT_ROOT / "reports"

FILE_COLUMNS = [
    "dataset",
    "date",
    "file",
    "rows",
    "columns",
    "size_bytes",
    "status",
    "error",
]

COLUMN_COLUMNS = [
    "dataset",
    "date",
    "column",
    "data_type",
    "rows",
    "null_count",
    "null_rate",
]


def extract_partition_date(path: Path) -> str:
    match = re.search(r"date=(\d{4}-\d{2}-\d{2})", str(path))
    return match.group(1) if match else ""


def audit_file(path: Path) -> tuple[dict, list[dict]]:
    dataset = path.parent.parent.name
    date = extract_partition_date(path)
    size_bytes = path.stat().st_size

    try:
        parquet_file = pq.ParquetFile(path)
        schema = parquet_file.schema_arrow
        row_count = parquet_file.metadata.num_rows

        null_counts = defaultdict(int)

        # 全レコードをバッチ単位で読み、カラムごとの欠損数を集計
        for batch in parquet_file.iter_batches(batch_size=50_000):
            for index, field in enumerate(schema):
                null_counts[field.name] += batch.column(index).null_count

        column_rows = []

        for field in schema:
            null_count = null_counts[field.name]
            null_rate = null_count / row_count if row_count else 0.0

            column_rows.append(
                {
                    "dataset": dataset,
                    "date": date,
                    "column": field.name,
                    "data_type": str(field.type),
                    "rows": row_count,
                    "null_count": null_count,
                    "null_rate": round(null_rate, 6),
                }
            )

        file_row = {
            "dataset": dataset,
            "date": date,
            "file": str(path.relative_to(PROJECT_ROOT)),
            "rows": row_count,
            "columns": len(schema),
            "size_bytes": size_bytes,
            "status": "ok",
            "error": "",
        }

        return file_row, column_rows

    except Exception as exc:
        file_row = {
            "dataset": dataset,
            "date": date,
            "file": str(path.relative_to(PROJECT_ROOT)),
            "rows": 0,
            "columns": 0,
            "size_bytes": size_bytes,
            "status": "error",
            "error": repr(exc),
        }

        return file_row, []


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(DATA_ROOT.rglob("*.parquet"))

    file_results = []
    column_results = []

    print(f"Found {len(parquet_files)} Parquet files.")

    for index, path in enumerate(parquet_files, start=1):
        file_row, column_rows = audit_file(path)

        file_results.append(file_row)
        column_results.extend(column_rows)

        print(
            f"[{index}/{len(parquet_files)}] "
            f"{file_row['dataset']} {file_row['date']} "
            f"rows={file_row['rows']} status={file_row['status']}"
        )

    write_csv(
        REPORT_DIR / "parquet_file_summary.csv",
        FILE_COLUMNS,
        file_results,
    )
    write_csv(
        REPORT_DIR / "parquet_column_summary.csv",
        COLUMN_COLUMNS,
        column_results,
    )

    successful = [row for row in file_results if row["status"] == "ok"]
    failed = [row for row in file_results if row["status"] == "error"]

    totals = defaultdict(int)
    for row in successful:
        totals[row["dataset"]] += row["rows"]

    report_lines = [
        "# Parquet Data Audit",
        "",
        f"- Files found: {len(parquet_files)}",
        f"- Successful: {len(successful)}",
        f"- Failed: {len(failed)}",
        "",
        "## Dataset row counts",
        "",
        "| Dataset | Files | Rows |",
        "|---|---:|---:|",
    ]

    for dataset in sorted({row["dataset"] for row in file_results}):
        dataset_files = [
            row for row in successful if row["dataset"] == dataset
        ]
        report_lines.append(
            f"| {dataset} | {len(dataset_files)} | {totals[dataset]:,} |"
        )

    if failed:
        report_lines.extend(["", "## Errors", ""])
        for row in failed:
            report_lines.append(f"- `{row['file']}`: {row['error']}")

    report_lines.extend(
        [
            "",
            "## Output files",
            "",
            "- `parquet_file_summary.csv`: file-level statistics",
            "- `parquet_column_summary.csv`: column-level null statistics",
        ]
    )

    (REPORT_DIR / "parquet_audit_report.md").write_text(
        "\n".join(report_lines) + "\n",
        encoding="utf-8",
    )

    print("\nAudit completed.")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print(f"Reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
