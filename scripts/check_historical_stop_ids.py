from pathlib import Path
import zipfile
import polars as pl

targets = {"113_3", "128_3", "425_9"}
static_dir = Path("data/raw/static_gtfs")

for zip_path in sorted(static_dir.glob("*.zip")):
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
            stop_files = [
                n for n in names
                if n.endswith("stops.txt")
            ]
            if not stop_files:
                continue

            with zf.open(stop_files[0]) as f:
                stops = pl.read_csv(
                    f,
                    infer_schema_length=10000,
                    encoding="utf8-lossy",
                )

            matched = stops.filter(
                pl.col("stop_id").is_in(sorted(targets))
            )

            if matched.height:
                print(f"\n=== {zip_path.name} ===")
                print(
                    matched.select([
                        "stop_id",
                        "stop_name",
                        "stop_lat",
                        "stop_lon",
                    ])
                )
    except Exception as e:
        print(f"ERROR {zip_path.name}: {e}")
