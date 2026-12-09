#!/usr/bin/env python3
"""Assign each GTFS stop to the nearest of the five configured weather regions.

This is a first-pass nearest-centroid mapping, not a geographic boundary model.
Review the resulting counts and map before using it for final model training.
"""
from __future__ import annotations
import argparse, csv, json, math
from pathlib import Path
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
REGIONS_FILE = ROOT / "config" / "weather_regions.json"
OUT_FILE = ROOT / "data" / "analytics" / "weather" / "stop_region_mapping.parquet"


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stops", required=True, help="Path to GTFS stops.txt")
    parser.add_argument("--output", default=str(OUT_FILE))
    args = parser.parse_args()

    regions = json.loads(REGIONS_FILE.read_text(encoding="utf-8"))
    rows = []
    with open(args.stops, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        required = {"stop_id", "stop_lat", "stop_lon"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"stops.txt must contain columns: {sorted(required)}")
        for stop in reader:
            try:
                lat, lon = float(stop["stop_lat"]), float(stop["stop_lon"])
            except (TypeError, ValueError):
                continue
            distances = {
                rid: haversine_km(lat, lon, float(reg["latitude"]), float(reg["longitude"]))
                for rid, reg in regions.items()
            }
            rid = min(distances, key=distances.get)
            rows.append({
                "stop_id": stop["stop_id"],
                "stop_name": stop.get("stop_name"),
                "stop_lat": lat,
                "stop_lon": lon,
                "region_id": rid,
                "region_name": regions[rid]["name_ja"],
                "distance_to_region_center_km": distances[rid],
            })

    df = pl.DataFrame(rows)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out, compression="zstd")
    print(f"Saved {df.height:,} stops -> {out}")
    print(df.group_by(["region_id", "region_name"]).len().sort("region_id"))


if __name__ == "__main__":
    main()
