from pathlib import Path
import polars as pl

ROOTS = [
    Path("data/raw"),
    Path("data/processed"),
    Path("data/analytics"),
    Path("data/exports"),
]

KEYWORDS = [
    "weather", "rain", "precip", "temperature",
    "temp", "humidity", "wind", "気温", "降水",
    "天気", "湿度", "風速",
]

print("===== WEATHER-RELATED FILES =====")

files = []
for root in ROOTS:
    if root.exists():
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in [
                ".csv", ".parquet", ".json", ".jsonl"
            ]:
                if any(k in str(path).lower() for k in KEYWORDS):
                    files.append(path)

if files:
    for path in sorted(set(files)):
        print(path)
else:
    print("No filenames containing weather-related keywords.")

print("\n===== WEATHER-RELATED COLUMNS =====")

checked = 0
for root in ROOTS:
    if not root.exists():
        continue

    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in [".csv", ".parquet"]:
            continue

        try:
            if path.suffix.lower() == ".parquet":
                schema = pl.scan_parquet(path).collect_schema()
            else:
                schema = pl.scan_csv(
                    path,
                    infer_schema_length=100,
                    ignore_errors=True,
                ).collect_schema()

            columns = schema.names()
            matches = [
                c for c in columns
                if any(k in c.lower() for k in KEYWORDS)
            ]

            if matches:
                print(f"\nFile: {path}")
                print("Matching columns:", matches)
                print("All columns:", columns)

            checked += 1

        except Exception as e:
            print(f"Could not inspect {path}: {e}")

print("\nFiles inspected:", checked)
