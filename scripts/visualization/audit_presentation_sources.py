from pathlib import Path
import json
import polars as pl
import joblib
import traceback

ROOT = Path(".")
DATA = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
MODEL = ROOT / "data/analytics/ml/future_delay_model_lightgbm/future_delay_model.joblib"
OUT = ROOT / "outputs/presentation_charts"

print("=" * 80)
print("KYOTOBUSINT PRESENTATION SOURCE AUDIT")
print("=" * 80)

def inspect_parquet(path):
    print("\n" + "=" * 80)
    print("PARQUET:", path)
    print("=" * 80)

    if not path.exists():
        print("NOT FOUND")
        return None

    df = pl.read_parquet(path)
    print("Rows:", df.height)
    print("Columns:", df.width)
    print("Schema:", df.schema)
    print("Null counts:")
    print(df.null_count())

    date_cols = [
        c for c in df.columns
        if any(x in c.lower() for x in ["date", "datetime", "timestamp"])
    ]
    for col in date_cols:
        print(f"\nDate-like column: {col}")
        print("Min:", df[col].min())
        print("Max:", df[col].max())

    print("\nFirst 5 rows:")
    print(df.head(5))
    return df

# 1. 全体データ
df = inspect_parquet(DATA)

# 2. 成果物ファイルを検索
print("\n" + "=" * 80)
print("ARTIFACT SEARCH")
print("=" * 80)

wanted = {
    "test_predictions.parquet",
    "evaluation_metrics.json",
    "model_metadata.json",
    "onnx_export_report.json",
    "route_mapping.json",
}

found = {}
for base in [ROOT / "data", ROOT / "outputs", ROOT / "reports"]:
    if not base.exists():
        continue
    for p in base.rglob("*"):
        if p.is_file() and p.name in wanted:
            found.setdefault(p.name, []).append(p)

for name in sorted(wanted):
    print(f"\n{name}:")
    for p in found.get(name, []):
        print(" ", p)

# 3. JSONの中身を表示
for name in [
    "evaluation_metrics.json",
    "model_metadata.json",
    "onnx_export_report.json",
    "route_mapping.json",
]:
    for path in found.get(name, []):
        print("\n" + "=" * 80)
        print("JSON CONTENT:", path)
        print("=" * 80)
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            print(json.dumps(obj, ensure_ascii=False, indent=2))
        except Exception:
            traceback.print_exc()

# 4. test_predictions
pred_dfs = []
for path in found.get("test_predictions.parquet", []):
    pred_dfs.append((path, inspect_parquet(path)))

# 5. 全体データとテストデータの期間・分布
if df is not None:
    print("\n" + "=" * 80)
    print("FULL DATA DISTRIBUTION")
    print("=" * 80)

    for col in ["delay_seconds", "hour", "weekday", "is_weekend"]:
        if col in df.columns:
            print(f"\n{col}")
            print(df.select(col).describe())

    date_col = next(
        (c for c in ["file_date", "start_date"] if c in df.columns),
        None,
    )
    if date_col:
        print("\nDate counts:")
        print(
            df.group_by(date_col)
            .agg(pl.len().alias("rows"))
            .sort(date_col)
        )

# 6. モデル構造・特徴量重要度
print("\n" + "=" * 80)
print("JOBLIB MODEL INSPECTION")
print("=" * 80)

if MODEL.exists():
    try:
        model = joblib.load(MODEL)
        print("Object type:", type(model))
        print("Object repr:")
        print(repr(model)[:12000])

        if hasattr(model, "named_steps"):
            print("\nPipeline steps:", list(model.named_steps.keys()))
            for name, step in model.named_steps.items():
                print("\nSTEP:", name, type(step))
                if hasattr(step, "get_feature_names_out"):
                    try:
                        names = step.get_feature_names_out()
                        print("Feature names:", list(names)[:300])
                        print("Feature count:", len(names))
                    except Exception as e:
                        print("Feature name extraction failed:", e)

                if hasattr(step, "feature_importances_"):
                    print("Feature importances:")
                    print(step.feature_importances_)

                if hasattr(step, "booster_"):
                    booster = step.booster_
                    print("Booster feature names:", booster.feature_name())
                    print("Gain:", booster.feature_importance(importance_type="gain"))
                    print("Split:", booster.feature_importance(importance_type="split"))

        elif hasattr(model, "feature_importances_"):
            print("Feature importances:", model.feature_importances_)

    except Exception:
        traceback.print_exc()
else:
    print("MODEL NOT FOUND")

# 7. test_predictionsの列名から誤差列候補を確認
for path, pred in pred_dfs:
    if pred is None:
        continue

    print("\n" + "=" * 80)
    print("PREDICTION COLUMN AUDIT:", path)
    print("=" * 80)

    for c in pred.columns:
        if any(k in c.lower() for k in [
            "actual", "true", "target", "pred", "error",
            "delay", "hour", "weekday", "weekend",
        ]):
            print(c, "dtype=", pred.schema[c])

    print("\nPotential prediction columns:")
    print([
        c for c in pred.columns
        if any(k in c.lower() for k in ["pred", "actual", "true", "error"])
    ])

print("\n" + "=" * 80)
print("AUDIT COMPLETE")
print("No existing files were modified.")
print("=" * 80)
