"""Quality report helpers for normalized daily GTFS-RT data."""

from __future__ import annotations

import polars as pl


def quality_frame(records: list[dict]) -> pl.DataFrame:
    if not records:
        return pl.DataFrame()
    return pl.DataFrame(records)


def null_summary(frame: pl.DataFrame, columns: list[str]) -> pl.DataFrame:
    available = [column for column in columns if column in frame.columns]
    if not available:
        return pl.DataFrame({"column": [], "null_count": [], "null_rate": []})
    return pl.DataFrame({
        "column": available,
        "null_count": [frame.get_column(c).null_count() for c in available],
        "null_rate": [
            frame.get_column(c).null_count() / frame.height if frame.height else 0.0
            for c in available
        ],
    })
