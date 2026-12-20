from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

ROOT = Path(".")
DATA_PATH = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset/stop_delay_dataset.parquet"
MODEL_DIR = ROOT / "data/analytics/ml/future_delay_model_lightgbm"
MODEL_PATH = MODEL_DIR / "future_delay_model.joblib"
TEST_PRED_PATH = MODEL_DIR / "test_predictions.parquet"
METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
ONNX_REPORT_PATH = MODEL_DIR / "onnx_export_report.json"
ROUTE_MAPPING_PATH = ROOT / "data/exports/future_delay_model_v1/route_mapping.json"
ROUTES_TXT_PATH = ROOT / "data/processed/static_gtfs/current/routes.txt"
AGENCY_TXT_PATH = ROOT / "data/processed/static_gtfs/current/agency.txt"
TRAIN_SCRIPT_PATH = ROOT / "scripts/train_future_delay_model_lightgbm.py"

OUT_DIR = ROOT / "outputs/presentation_charts"

CATEGORICAL_FEATURES = ["route_id", "static_route_id", "stop_id", "event_type"]
NUMERIC_FEATURES = ["stop_sequence_int", "weekday", "hour", "minute", "month", "is_weekend"]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

FEATURE_JP_LABELS = {
    "route_id": "路線ID（RT側）",
    "static_route_id": "路線ID（Static側）",
    "stop_id": "停留所ID",
    "event_type": "発着区分（到着/出発）",
    "stop_sequence_int": "停留所順序",
    "weekday": "曜日",
    "hour": "予定時刻（時）",
    "minute": "予定時刻（分）",
    "month": "月",
    "is_weekend": "土日フラグ",
}

WEEKDAY_LABELS = ["月", "火", "水", "木", "金", "土", "日"]

C_BLUE = "#1d4ed8"
C_TEAL = "#0f766e"
C_SLATE = "#64748b"
C_DARK = "#1e293b"
C_ORANGE = "#d97706"
C_RED = "#dc2626"
C_LIGHT_GRID = "#e2e8f0"


def read_parquet_safe(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except Exception:
        import polars as pl
        pl_df = pl.read_parquet(path)
        try:
            return pl_df.to_pandas()
        except Exception:
            return pd.DataFrame(pl_df.to_dict(as_series=False))


def setup_japanese_font() -> str:
    import matplotlib_fontja

    if hasattr(matplotlib_fontja, "japanize"):
        matplotlib_fontja.japanize()
    cur = plt.rcParams.get("font.family", [])
    chosen = f"matplotlib_fontja ({cur})"
    print(f"[Font] Loaded {chosen}")

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#94a3b8"
    plt.rcParams["axes.linewidth"] = 0.8
    plt.rcParams["xtick.color"] = "#334155"
    plt.rcParams["ytick.color"] = "#334155"
    plt.rcParams["text.color"] = C_DARK
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    return chosen

def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=C_LIGHT_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig: plt.Figure, filename: str) -> Path:
    out_path = OUT_DIR / filename
    fig.savefig(out_path, dpi=220, bbox_inches="tight", pad_inches=0.25, facecolor="white")
    plt.close(fig)
    print(f"[Saved] {out_path}")
    return out_path


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    dt = pd.to_datetime(df["scheduled_event_datetime"])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("Asia/Tokyo")
    else:
        dt = dt.dt.tz_convert("Asia/Tokyo")
    df["scheduled_jst"] = dt
    df["weekday"] = dt.dt.day_of_week.astype(int)
    df["hour"] = dt.dt.hour.astype(int)
    df["minute"] = dt.dt.minute.astype(int)
    df["month"] = dt.dt.month.astype(int)
    df["is_weekend"] = (df["weekday"] >= 5).astype(int)
    df["file_date_str"] = pd.to_datetime(df["file_date"]).dt.strftime("%Y-%m-%d")
    return df


def calc_dist_stats(s: pd.Series) -> dict[str, float]:
    arr = s.to_numpy(dtype=float)
    q25, med, q75, p90, p95 = np.quantile(arr, [0.25, 0.50, 0.75, 0.90, 0.95])
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "p90": float(p90),
        "p95": float(p95),
        "max": float(np.max(arr)),
    }


def clean_gtfs_text(val: object) -> str:
    if pd.isna(val):
        return ""
    return str(val).replace("\u3000", " ").strip()


def load_routes_lookup(path: Path) -> tuple[dict[str, dict[str, str]], bool]:
    if not path.exists():
        return {}, False
    rdf = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    lookup: dict[str, dict[str, str]] = {}
    for _, row in rdf.iterrows():
        rid = clean_gtfs_text(row.get("route_id", ""))
        if not rid:
            continue
        short_name = clean_gtfs_text(row.get("route_short_name", ""))
        long_name = clean_gtfs_text(row.get("route_long_name", ""))
        desc = clean_gtfs_text(row.get("route_desc", ""))
        if short_name and long_name:
            display = f"[{short_name}] {long_name}"
        elif long_name:
            display = long_name
        elif short_name:
            display = short_name
        else:
            display = ""
        lookup[rid] = {
            "short_name": short_name,
            "long_name": long_name,
            "desc": desc,
            "display": display,
            "agency_id": clean_gtfs_text(row.get("agency_id", "")),
        }
    return lookup, True


def load_agency_info(path: Path) -> list[str]:
    if not path.exists():
        return []
    adf = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    lines = []
    for _, row in adf.iterrows():
        aid = clean_gtfs_text(row.get("agency_id", ""))
        aname = clean_gtfs_text(row.get("agency_name", ""))
        lines.append(f"{aid}: {aname}")
    return lines


def extract_baseline_groups(script_path: Path) -> str:
    if not script_path.exists():
        return "（学習スクリプト未検出）"
    src = script_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "BASELINE_GROUPS":
                    seg = ast.get_source_segment(src, node)
                    return seg if seg else "（抽出失敗）"
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "BASELINE_GROUPS"
        ):
            seg = ast.get_source_segment(src, node)
            return seg if seg else "（抽出失敗）"
    return "（スクリプト内に BASELINE_GROUPS 定義が見つかりませんでした）"


def map_ohe_feature_to_original(name: str) -> str:
    raw = name.split("__", 1)[1] if "__" in name else name
    if raw in NUMERIC_FEATURES:
        return raw
    for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if raw.startswith(col + "_"):
            return col
    raise ValueError(f"Cannot map transformed feature name to original 10 features: {name}")


def truncate_text(text: str, max_len: int = 34) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_font = setup_japanese_font()

    df = add_time_features(read_parquet_safe(DATA_PATH))
    test_pred = add_time_features(read_parquet_safe(TEST_PRED_PATH))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    onnx_report = json.loads(ONNX_REPORT_PATH.read_text(encoding="utf-8"))
    route_mapping = (
        json.loads(ROUTE_MAPPING_PATH.read_text(encoding="utf-8"))
        if ROUTE_MAPPING_PATH.exists()
        else {}
    )
    routes_lookup, has_routes_txt = load_routes_lookup(ROUTES_TXT_PATH)
    agency_lines = load_agency_info(AGENCY_TXT_PATH)
    baseline_groups_src = extract_baseline_groups(TRAIN_SCRIPT_PATH)

    full_nulls = int(df.isna().sum().sum())
    pred_nulls = int(test_pred.isna().sum().sum())

    start_date_norm = pd.to_datetime(
        df["start_date"].astype(str), format="%Y%m%d", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    date_mismatch_count = int((df["file_date_str"] != start_date_norm).sum())

    train_start = metadata["train_start_date"]
    train_end = metadata["train_end_date"]
    test_start = metadata["test_start_date"]
    test_end = metadata["test_end_date"]

    train_df = df[(df["file_date_str"] >= train_start) & (df["file_date_str"] <= train_end)].copy()
    test_df = df[(df["file_date_str"] >= test_start) & (df["file_date_str"] <= test_end)].copy()

    train_rows_match = len(train_df) == metadata["train_rows"]
    test_rows_match = len(test_df) == metadata["test_rows"]
    test_pred_rows_match = len(test_pred) == metadata["test_rows"]
    train_days = int(train_df["file_date_str"].nunique())
    test_days = int(test_df["file_date_str"].nunique())
    total_days = int(df["file_date_str"].nunique())

    print(
        f"[Split] train={len(train_df):,} ({train_days}d, match={train_rows_match}), "
        f"test={len(test_df):,} ({test_days}d, match={test_rows_match}), "
        f"test_pred={len(test_pred):,} (match={test_pred_rows_match})"
    )
    print(f"[DateCheck] file_date != start_date: {date_mismatch_count:,} rows")

    model_diff = np.abs(
        test_pred["model_error_seconds"].to_numpy(dtype=float)
        - (test_pred["model_prediction_seconds"] - test_pred["delay_seconds"]).to_numpy(dtype=float)
    )
    base_diff = np.abs(
        test_pred["baseline_error_seconds"].to_numpy(dtype=float)
        - (test_pred["baseline_prediction_seconds"] - test_pred["delay_seconds"]).to_numpy(dtype=float)
    )
    assert float(model_diff.max()) < 1e-6, f"Model error sign mismatch! max diff={model_diff.max()}"
    assert float(base_diff.max()) < 1e-6, f"Baseline error sign mismatch! max diff={base_diff.max()}"
    print(
        f"[SignCheck] PASS across {len(test_pred):,} rows: error = prediction - delay_seconds "
        f"(max diff model={model_diff.max():.2e}, baseline={base_diff.max():.2e})"
    )

    recalc_mae = float(np.mean(np.abs(test_pred["model_error_seconds"].to_numpy(dtype=float))))
    recalc_rmse = float(np.sqrt(np.mean(test_pred["model_error_seconds"].to_numpy(dtype=float) ** 2)))
    recalc_w5 = float(np.mean(np.abs(test_pred["model_error_seconds"].to_numpy(dtype=float)) <= 300))
    recalc_w10 = float(np.mean(np.abs(test_pred["model_error_seconds"].to_numpy(dtype=float)) <= 600))
    recalc_me = float(np.mean(test_pred["model_error_seconds"].to_numpy(dtype=float)))

    static_rids_unique = df["static_route_id"].astype(str).unique()
    rt_rids_unique = df["route_id"].astype(str).unique()
    static_join_hits = sum(1 for r in static_rids_unique if r in routes_lookup)
    rt_join_hits = sum(1 for r in rt_rids_unique if r in routes_lookup)

    full_stats = calc_dist_stats(df["delay_seconds"])
    train_stats = calc_dist_stats(train_df["delay_seconds"])
    test_stats = calc_dist_stats(test_df["delay_seconds"])

    ds = df["delay_seconds"].to_numpy(dtype=float)
    q_lt_m3600 = int((ds < -3600).sum())
    q_lt_m1800 = int((ds < -1800).sum())
    q_lt_m600 = int((ds < -600).sum())
    q_le_0 = int((ds <= 0).sum())
    q_le_300 = int((ds <= 300).sum())
    q_le_600 = int((ds <= 600).sum())
    q_gt_900 = int((ds > 900).sum())
    q_gt_1800 = int((ds > 1800).sum())
    q_gt_3600 = int((ds > 3600).sum())
    total_n = len(df)

    unseen_rows = []
    for col in ALL_FEATURES:
        tr_vals = (
            set(train_df[col].dropna().astype(str).unique())
            if col in CATEGORICAL_FEATURES
            else set(train_df[col].dropna().unique())
        )
        te_series = test_df[col].dropna().astype(str) if col in CATEGORICAL_FEATURES else test_df[col].dropna()
        unseen_mask = ~te_series.isin(tr_vals)
        unseen_n = int(unseen_mask.sum())
        unseen_uniq = sorted(te_series[unseen_mask].unique().tolist(), key=lambda x: str(x))
        unseen_rows.append({
            "feature": col,
            "train_unique": len(tr_vals),
            "test_unique": int(te_series.nunique()),
            "unseen_unique_count": len(unseen_uniq),
            "unseen_test_rows": unseen_n,
            "unseen_test_pct": 100.0 * unseen_n / len(test_df),
            "examples": ", ".join(str(x) for x in unseen_uniq[:5]) if unseen_uniq else "—",
        })

    # 01: Delay Distribution
    delay_min = ds / 60.0
    x_min_01, x_max_01 = -10.0, 25.0
    bins_01 = np.arange(x_min_01, x_max_01 + 1.0, 1.0)
    in_range_01 = delay_min[(delay_min >= x_min_01) & (delay_min <= x_max_01)]
    below_01 = int((delay_min < x_min_01).sum())
    above_01 = int((delay_min > x_max_01).sum())

    mean_m = full_stats["mean"] / 60.0
    med_m = full_stats["median"] / 60.0
    p90_m = full_stats["p90"] / 60.0
    p95_m = full_stats["p95"] / 60.0

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.hist(in_range_01, bins=bins_01, color="#60a5fa", edgecolor="white", linewidth=0.6, alpha=0.92, zorder=2)
    ax.axvline(0, color="#94a3b8", linestyle=":", linewidth=1.2, zorder=3)
    vlines_01 = [
        (med_m, f"中央値 {med_m:.1f}分\n({full_stats['median']:.0f}秒)", C_TEAL, "--", 0.94),
        (mean_m, f"平均 {mean_m:.1f}分\n({full_stats['mean']:.0f}秒)", C_BLUE, "-", 0.76),
        (p90_m, f"90%点 {p90_m:.1f}分\n({full_stats['p90']:.0f}秒)", C_ORANGE, "--", 0.94),
        (p95_m, f"95%点 {p95_m:.1f}分\n({full_stats['p95']:.0f}秒)", C_RED, "-.", 0.76),
    ]
    for xv, label, color, ls, yf in vlines_01:
        ax.axvline(xv, color=color, linestyle=ls, linewidth=2.0, zorder=4)
        ax.text(
            xv + 0.25,
            yf,
            label,
            transform=ax.get_xaxis_transform(),
            color=color,
            fontsize=9.2,
            fontweight="bold",
            va="top",
            ha="left",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=color, alpha=0.92, lw=0.8),
        )

    note_01 = (
        f"全データ {total_n:,}件（表示範囲: -10〜+25分）\n"
        f"・0分以下（早着・定刻）: {100*q_le_0/total_n:.1f}% ({q_le_0:,}件)\n"
        f"・+5分以下（早着含む）: {100*q_le_300/total_n:.1f}% ({q_le_300:,}件)\n"
        f"・+10分以下（早着含む）: {100*q_le_600/total_n:.1f}% ({q_le_600:,}件)\n"
        f"・+15分超: {100*q_gt_900/total_n:.1f}% ({q_gt_900:,}件)\n"
        f"範囲外: <-10分 {below_01:,}件 / >+25分 {above_01:,}件\n"
        f"極端早着: <-600秒 {q_lt_m600:,} / <-1800秒 {q_lt_m1800:,} / <-3600秒 {q_lt_m3600:,}"
    )
    ax.text(
        0.985,
        0.54,
        note_01,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9),
    )

    ax.set_xlim(x_min_01, x_max_01)
    ax.set_xlabel("遅延時間（分）  ［＋：遅延 ／ −：早着］", fontsize=11, labelpad=8)
    ax.set_ylabel("観測イベント数（件）", fontsize=11, labelpad=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_title(
        f"平均は {mean_m:.1f}分 だが、90%収束には {p90_m:.1f}分 の余裕が必要（右裾が長い分布）",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "y")
    save_fig(fig, "01_delay_distribution.png")

    # 02: Delay by Hour Trend
    min_hour_n = 30
    hr_stats = (
        df.groupby(["is_weekend", "hour"])["delay_seconds"]
        .agg(
            count="count",
            q25=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.25)) / 60.0,
            median=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.50)) / 60.0,
            q75=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.75)) / 60.0,
            p90=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.90)) / 60.0,
        )
        .reset_index()
    )
    excluded_hr_02 = hr_stats[hr_stats["count"] < min_hour_n]
    hr_plot = hr_stats[hr_stats["count"] >= min_hour_n].sort_values("hour")

    fig, ax = plt.subplots(figsize=(10, 5.8))
    for is_wk, lbl, color in [(0, "平日", C_BLUE), (1, "土日", C_RED)]:
        sub = hr_plot[hr_plot["is_weekend"] == is_wk]
        if sub.empty:
            continue
        x = sub["hour"].to_numpy()
        ax.fill_between(x, sub["q25"], sub["q75"], color=color, alpha=0.14, label=f"{lbl} 25〜75%帯（IQR）")
        ax.plot(x, sub["median"], color=color, linewidth=2.4, marker="o", markersize=5, label=f"{lbl} 中央値")
        ax.plot(x, sub["p90"], color=color, linewidth=1.8, linestyle="--", marker="^", markersize=4.5, label=f"{lbl} 90%点")

    ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=1.1, zorder=1)
    ax.set_xticks(sorted(hr_plot["hour"].unique()))
    ax.set_xlabel("予定時刻の時間帯（時）", fontsize=11, labelpad=8)
    ax.set_ylabel("遅延時間（分）", fontsize=11, labelpad=8)
    ax.set_title(
        "時間帯・平日/土日で中央値と90%点（必要バッファ）が大きく変動する",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    ax.text(
        0.01,
        0.98,
        f"※ 件数 {min_hour_n}件以上の時間帯を表示（除外 {len(excluded_hr_02)}区分）",
        transform=ax.transAxes,
        fontsize=8.5,
        color="#475569",
        va="top",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)
    style_axes(ax, "y")
    save_fig(fig, "02_delay_by_hour_trend.png")

    # 03 & 04: Heatmaps (P90 & IQR)
    min_cell_n = 10
    all_hours_hm = list(range(int(df["hour"].min()), int(df["hour"].max()) + 1))
    wk_hr = (
        df.groupby(["weekday", "hour"])["delay_seconds"]
        .agg(
            count="count",
            p90=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.90)) / 60.0,
            iqr=lambda s: float(
                np.quantile(s.to_numpy(dtype=float), 0.75) - np.quantile(s.to_numpy(dtype=float), 0.25)
            ) / 60.0,
        )
        .reset_index()
    )
    excluded_cells = int((wk_hr["count"] < min_cell_n).sum())
    wk_hr_valid = wk_hr[wk_hr["count"] >= min_cell_n]

    def build_grid(col: str) -> np.ndarray:
        grid = np.full((7, len(all_hours_hm)), np.nan, dtype=float)
        h_idx = {h: i for i, h in enumerate(all_hours_hm)}
        for _, r in wk_hr_valid.iterrows():
            grid[int(r["weekday"]), h_idx[int(r["hour"])]] = float(r[col])
        return grid

    def plot_heatmap(grid: np.ndarray, cmap_name: str, cbar_label: str, title: str, fname: str) -> None:
        fig, ax = plt.subplots(figsize=(12, 5.8))
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(color="#e5e7eb")
        vmin = float(np.nanmin(grid))
        vmax = float(np.nanmax(grid))
        im = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                val = grid[i, j]
                if np.isnan(val):
                    continue
                norm_v = (val - vmin) / (vmax - vmin) if vmax > vmin else 0.0
                txt_color = "white" if norm_v > 0.58 else "#0f172a"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", color=txt_color, fontsize=7.8, fontweight="bold")

        ax.set_yticks(range(7))
        ax.set_yticklabels(WEEKDAY_LABELS, fontsize=10.5)
        ax.set_xticks(range(len(all_hours_hm)))
        ax.set_xticklabels([f"{h}時" for h in all_hours_hm], fontsize=9.2)
        ax.set_xlabel("予定時刻の時間帯", fontsize=11, labelpad=8)
        ax.set_ylabel("曜日", fontsize=11, labelpad=8)
        ax.set_title(title, fontsize=12.8, fontweight="bold", pad=18, loc="left")
        ax.text(
            0.0,
            1.015,
            f"単位: 分 ／ 灰セル: 観測なしまたは{min_cell_n}件未満（除外セル数: {excluded_cells}）",
            transform=ax.transAxes,
            fontsize=8.6,
            color="#475569",
        )
        cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.032)
        cbar.set_label(cbar_label, fontsize=10)
        for sp in ax.spines.values():
            sp.set_visible(False)
        save_fig(fig, fname)

    p90_grid = build_grid("p90")
    iqr_grid = build_grid("iqr")
    plot_heatmap(
        p90_grid,
        "YlOrRd",
        "90パーセンタイル遅延（分）",
        "曜日 × 時間帯別：10回に9回は間に合わせるのに必要な遅延バッファ（90%点）",
        "03_heatmap_weekday_hour_p90.png",
    )
    plot_heatmap(
        iqr_grid,
        "YlGnBu",
        "四分位範囲 IQR = 75%点−25%点（分）",
        "曜日 × 時間帯別：遅延のばらつき（IQR）が大きい＝予測の振れ幅が大きい時間帯",
        "04_heatmap_weekday_hour_iqr.png",
    )

    # 05: Daily Trend & Split
    daily = (
        df.groupby("file_date_str")["delay_seconds"]
        .agg(
            count="count",
            mean=lambda s: float(np.mean(s.to_numpy(dtype=float))) / 60.0,
            median=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.50)) / 60.0,
            p90=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.90)) / 60.0,
        )
        .reset_index()
    )
    daily["dt"] = pd.to_datetime(daily["file_date_str"])
    daily = daily.sort_values("dt").reset_index(drop=True)
    daily["is_weekend"] = daily["dt"].dt.day_of_week >= 5

    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    for _, r in daily[daily["is_weekend"]].iterrows():
        ax.axvspan(
            r["dt"] - pd.Timedelta(hours=12),
            r["dt"] + pd.Timedelta(hours=12),
            color="#cbd5e1",
            alpha=0.32,
            linewidth=0,
            zorder=0,
        )

    ax.plot(daily["dt"], daily["p90"], color=C_ORANGE, linewidth=1.9, marker="^", markersize=3.8, label="日別 90%点")
    ax.plot(daily["dt"], daily["mean"], color=C_BLUE, linewidth=2.1, marker="o", markersize=3.8, label="日別 平均")
    ax.plot(daily["dt"], daily["median"], color=C_TEAL, linewidth=2.0, marker="s", markersize=3.5, label="日別 中央値")

    split_line_dt = pd.Timestamp(train_end) + pd.Timedelta(hours=12)
    ax.axvline(split_line_dt, color=C_RED, linestyle="--", linewidth=2.0, zorder=4)

    train_mid = pd.Timestamp(train_start) + (pd.Timestamp(train_end) - pd.Timestamp(train_start)) / 2
    test_mid = pd.Timestamp(test_start) + (pd.Timestamp(test_end) - pd.Timestamp(test_start)) / 2
    ax.text(
        train_mid,
        0.96,
        f"学習期間（{train_start[5:].replace('-', '/')}〜{train_end[5:].replace('-', '/')}）\n{len(train_df):,}件 / {train_days}日（{100*len(train_df)/total_n:.1f}%）",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=8.8,
        fontweight="bold",
        color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#94a3b8", alpha=0.9),
    )
    ax.text(
        test_mid,
        0.96,
        f"テスト期間\n（{test_start[5:].replace('-', '/')}〜{test_end[5:].replace('-', '/')}）\n{len(test_df):,}件 / {test_days}日\n（{100*len(test_df)/total_n:.1f}%）",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff1f2", edgecolor=C_RED, alpha=0.92),
    )

    weekend_patch = mpatches.Patch(color="#cbd5e1", alpha=0.5, label="土日（背景帯）")
    handles, labels = ax.get_legend_handles_labels()
    handles.append(weekend_patch)
    labels.append("土日（背景帯）")
    ax.legend(handles=handles, labels=labels, loc="upper left", bbox_to_anchor=(0.0, 0.80), ncol=2, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    ax.set_ylim(bottom=0, top=float(daily["p90"].max()) * 1.24)
    ax.set_xlabel("観測日（file_date、2026年）", fontsize=11, labelpad=8)
    ax.set_ylabel("遅延時間（分）", fontsize=11, labelpad=8)
    ax.set_title(
        f"日別遅延の推移と学習／テストの時系列分割（{train_start[5:].replace('-', '/')}〜{test_end[5:].replace('-', '/')}・計{total_days}日間）",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "y")
    save_fig(fig, "05_daily_trend_and_split.png")

    # 06 & 07: Stop Sequence Fan Charts (Top 2 Routes, event_type=arrival)
    arr_df = df[df["event_type"] == "arrival"].copy()
    top2_route_ids = arr_df["route_id"].astype(str).value_counts().index[:2].tolist()
    min_seq_n = 30

    route_fan_info = []
    for rid in top2_route_ids:
        sub = arr_df[arr_df["route_id"].astype(str) == rid].copy()
        seq_agg = (
            sub.groupby("stop_sequence_int")["delay_seconds"]
            .agg(
                count="count",
                q25=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.25)) / 60.0,
                median=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.50)) / 60.0,
                q75=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.75)) / 60.0,
                p90=lambda s: float(np.quantile(s.to_numpy(dtype=float), 0.90)) / 60.0,
            )
            .reset_index()
            .sort_values("stop_sequence_int")
        )
        used_thresh = min_seq_n
        valid_seq = seq_agg[seq_agg["count"] >= used_thresh]
        if len(valid_seq) < 5:
            used_thresh = 5
            valid_seq = seq_agg[seq_agg["count"] >= used_thresh]

        static_counts = sub["static_route_id"].astype(str).value_counts()
        dominant_static = str(static_counts.index[0])
        observed_statics = static_counts.index.astype(str).tolist()
        mapped_statics = route_mapping.get(rid, [])

        gtfs_entry = routes_lookup.get(dominant_static) or routes_lookup.get(rid)
        gtfs_name = gtfs_entry["display"] if (gtfs_entry and gtfs_entry["display"]) else ""
        route_fan_info.append({
            "route_id": rid,
            "arrival_rows": int(len(sub)),
            "dominant_static_route_id": dominant_static,
            "observed_static_route_ids": observed_statics,
            "route_mapping_entry": mapped_statics,
            "gtfs_name": gtfs_name,
            "min_seq_n_used": used_thresh,
            "excluded_sequences": int((seq_agg["count"] < used_thresh).sum()),
            "plotted_sequences": int(len(valid_seq)),
            "seq_df": valid_seq,
        })

    global_ymin = min(0.0, *(float(info["seq_df"]["q25"].min()) for info in route_fan_info))
    global_ymax = max(*(float(info["seq_df"]["p90"].max()) for info in route_fan_info))
    shared_ylim = (math.floor(global_ymin - 0.5), math.ceil(global_ymax + 1.2))

    for rank, (info, fname) in enumerate(
        zip(route_fan_info, ["06_stop_sequence_fan_route1.png", "07_stop_sequence_fan_route2.png"]),
        start=1,
    ):
        sdf = info["seq_df"]
        fig, ax = plt.subplots(figsize=(10, 5.8))
        x = sdf["stop_sequence_int"].to_numpy()
        ax.fill_between(x, sdf["q25"], sdf["q75"], color=C_BLUE, alpha=0.16, label="25〜75%帯（IQR）")
        ax.plot(x, sdf["median"], color=C_BLUE, linewidth=2.4, marker="o", markersize=4.5, label="中央値")
        ax.plot(x, sdf["p90"], color=C_ORANGE, linewidth=2.0, linestyle="--", marker="^", markersize=4.5, label="90%点")
        ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=1.1)

        label_name = truncate_text(info["gtfs_name"], 32) if info["gtfs_name"] else f"路線名未取得（static_route_id={info['dominant_static_route_id']}）"
        ax.set_ylim(*shared_ylim)
        ax.set_xlabel("始発からの停留所順序（stop_sequence_int）", fontsize=11, labelpad=8)
        ax.set_ylabel("遅延時間（分）", fontsize=11, labelpad=8)
        ax.set_title(
            f"停留所順の遅延拡大（arrival件数{rank}位）：route_id={info['route_id']}  {label_name}",
            fontsize=12.0,
            fontweight="bold",
            pad=20,
            loc="left",
        )
        ax.text(
            0.0,
            1.02,
            f"event_type=arrival ／ 対象 {info['arrival_rows']:,}件 ／ 最多static_route_id={info['dominant_static_route_id']} ／ {info['min_seq_n_used']}件以上の{info['plotted_sequences']}地点を表示（縦軸は06・07で統一）",
            transform=ax.transAxes,
            fontsize=8.2,
            color="#475569",
        )
        ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2)
        style_axes(ax, "y")
        save_fig(fig, fname)

    # 08: Baseline vs LightGBM Error
    m_lgb = metrics["lightgbm"]
    m_base = metrics["historical_median_baseline"]

    err_labels = ["MAE（平均絶対誤差）", "RMSE（二乗平均平方根誤差）"]
    base_err_vals = [float(m_base["mae_seconds"]), float(m_base["rmse_seconds"])]
    lgb_err_vals = [float(m_lgb["mae_seconds"]), float(m_lgb["rmse_seconds"])]
    mae_diff = base_err_vals[0] - lgb_err_vals[0]
    mae_pct = 100.0 * mae_diff / base_err_vals[0]
    rmse_diff = base_err_vals[1] - lgb_err_vals[1]
    rmse_pct = 100.0 * rmse_diff / base_err_vals[1]

    x_pos = np.arange(len(err_labels))
    bar_w = 0.34
    fig, ax = plt.subplots(figsize=(10, 5.8))
    b1 = ax.bar(x_pos - bar_w / 2, base_err_vals, width=bar_w, color=C_SLATE, label="Baseline（履歴中央値・階層）", zorder=3)
    b2 = ax.bar(x_pos + bar_w / 2, lgb_err_vals, width=bar_w, color=C_BLUE, label="LightGBM 回帰モデル", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 4.5, f"{h:.2f}秒\n({h/60:.2f}分)", ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    for i, (bv, lv) in enumerate(zip(base_err_vals, lgb_err_vals)):
        diff_s = bv - lv
        pct = 100.0 * diff_s / bv if bv else 0.0
        ax.text(
            x_pos[i],
            max(bv, lv) + 34,
            f"−{diff_s:.2f}秒（−{pct:.1f}% 改善）",
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#f0fdfa", edgecolor=C_TEAL, lw=0.9),
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(err_labels, fontsize=11)
    ax.set_ylabel("予測誤差（秒） ［低いほど良い］", fontsize=11, labelpad=8)
    ax.set_ylim(0, max(base_err_vals) * 1.28)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.8)
    ax.set_title(
        f"LightGBMは履歴中央値ベースラインより誤差を大幅削減（RMSEは{rmse_pct:.1f}%低減）",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "y")
    save_fig(fig, "08_model_comparison_error.png")

    # 09: Baseline vs LightGBM Accuracy
    acc_labels = ["誤差 5分以内（300秒以下）", "誤差 10分以内（600秒以下）"]
    base_acc_vals = [float(m_base["within_5_minutes"]) * 100.0, float(m_base["within_10_minutes"]) * 100.0]
    lgb_acc_vals = [float(m_lgb["within_5_minutes"]) * 100.0, float(m_lgb["within_10_minutes"]) * 100.0]
    w5_pt = lgb_acc_vals[0] - base_acc_vals[0]
    w10_pt = lgb_acc_vals[1] - base_acc_vals[1]

    fig, ax = plt.subplots(figsize=(10, 5.8))
    b1 = ax.bar(x_pos - bar_w / 2, base_acc_vals, width=bar_w, color=C_SLATE, label="Baseline（履歴中央値・階層）", zorder=3)
    b2 = ax.bar(x_pos + bar_w / 2, lgb_acc_vals, width=bar_w, color=C_TEAL, label="LightGBM 回帰モデル", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.2f}%", ha="center", va="bottom", fontsize=10.2, fontweight="bold")

    for i, (bv, lv) in enumerate(zip(base_acc_vals, lgb_acc_vals)):
        diff_pt = lv - bv
        ax.text(
            x_pos[i],
            max(bv, lv) + 9.0,
            f"+{diff_pt:.2f} pt 向上",
            ha="center",
            va="bottom",
            fontsize=10.0,
            fontweight="bold",
            color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#eff6ff", edgecolor=C_BLUE, lw=0.9),
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(acc_labels, fontsize=11)
    ax.set_ylabel("的中率（%） ［高いほど良い］", fontsize=11, labelpad=8)
    ax.set_ylim(0, 118)
    ax.axhline(100, color="#94a3b8", linestyle=":", linewidth=1.0, zorder=1)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.8)
    ax.set_title(
        f"LightGBMの予測は5分以内 {lgb_acc_vals[0]:.1f}%・10分以内 {lgb_acc_vals[1]:.1f}% に収束",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "y")
    save_fig(fig, "09_model_comparison_accuracy.png")

    # 10: Feature Importance (Gain, Grouped)
    pipeline = joblib.load(MODEL_PATH)
    pre = pipeline.named_steps["preprocessing"]
    reg = pipeline.named_steps["regressor"]
    ohe_names = list(pre.get_feature_names_out())
    gain_vals = reg.booster_.feature_importance(importance_type="gain")
    split_vals = reg.booster_.feature_importance(importance_type="split")
    assert len(ohe_names) == len(gain_vals) == len(split_vals), "Feature count mismatch!"
    fi_matches_gain = bool(np.allclose(reg.feature_importances_, gain_vals))

    fi_raw = pd.DataFrame({
        "transformed_feature": ohe_names,
        "original_feature": [map_ohe_feature_to_original(n) for n in ohe_names],
        "gain": gain_vals.astype(float),
        "split": split_vals.astype(float),
    })
    fi_grouped = (
        fi_raw.groupby("original_feature", as_index=False)[["gain", "split"]]
        .sum()
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    assert set(fi_grouped["original_feature"]) == set(ALL_FEATURES), "Missing original features!"
    total_gain = float(fi_grouped["gain"].sum())
    total_split = float(fi_grouped["split"].sum())
    assert np.isclose(total_gain, float(np.sum(gain_vals))), "Gain sum mismatch!"
    assert np.isclose(total_split, float(np.sum(split_vals))), "Split sum mismatch!"

    fi_grouped["gain_pct"] = 100.0 * fi_grouped["gain"] / total_gain
    fi_grouped["split_pct"] = 100.0 * fi_grouped["split"] / total_split
    fi_grouped["label_jp"] = fi_grouped["original_feature"].map(FEATURE_JP_LABELS)
    fi_grouped.to_csv(OUT_DIR / "feature_importance_grouped.csv", index=False, encoding="utf-8-sig")
    print(f"[Saved] {OUT_DIR / 'feature_importance_grouped.csv'} (fi_matches_gain={fi_matches_gain})")

    top3_fi = fi_grouped.head(3)
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    y_labels_10 = [f"{r['label_jp']}（{r['original_feature']}）" for _, r in fi_grouped.iterrows()]
    vals_10 = fi_grouped["gain_pct"].to_numpy()
    colors_10 = [C_BLUE if r["original_feature"] in NUMERIC_FEATURES else C_TEAL for _, r in fi_grouped.iterrows()]
    bars_10 = ax.barh(y_labels_10, vals_10, color=colors_10, height=0.68, zorder=3)
    ax.invert_yaxis()
    for bar, pct in zip(bars_10, vals_10):
        ax.text(pct + 0.5, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%", va="center", ha="left", fontsize=9.5, fontweight="bold")

    ax.set_xlim(0, max(vals_10) * 1.18)
    ax.set_xlabel("Gain重要度の構成比（%）  ［OneHot展開718列を元10特徴量に合算］", fontsize=10.5, labelpad=8)
    ax.set_title(
        f"寄与上位は「{top3_fi.iloc[0]['label_jp']}」「{top3_fi.iloc[1]['label_jp']}」「{top3_fi.iloc[2]['label_jp']}」",
        fontsize=12.4,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    leg_num = mpatches.Patch(color=C_BLUE, label="数値特徴量（6個）")
    leg_cat = mpatches.Patch(color=C_TEAL, label="カテゴリ特徴量（4個・OneHot合算）")
    ax.legend(handles=[leg_num, leg_cat], loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.0)
    style_axes(ax, "x")
    save_fig(fig, "10_feature_importance_gain.png")

    # 11: Actual vs Predicted (Hexbin)
    act_m = test_pred["delay_seconds"].to_numpy(dtype=float) / 60.0
    prd_m = test_pred["model_prediction_seconds"].to_numpy(dtype=float) / 60.0
    lim_lo, lim_hi = -10.0, 25.0
    in_box_11 = (act_m >= lim_lo) & (act_m <= lim_hi) & (prd_m >= lim_lo) & (prd_m <= lim_hi)
    out_11 = int((~in_box_11).sum())

    fig, ax = plt.subplots(figsize=(10, 5.8))
    hb = ax.hexbin(
        act_m[in_box_11],
        prd_m[in_box_11],
        gridsize=55,
        extent=(lim_lo, lim_hi, lim_lo, lim_hi),
        mincnt=1,
        cmap="Blues",
        norm=LogNorm(),
        linewidths=0.1,
    )
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=C_RED, linestyle="--", linewidth=2.0, label="理想線（予測 = 実測）")
    cbar = fig.colorbar(hb, ax=ax, pad=0.02)
    cbar.set_label("データ件数（対数スケール）", fontsize=10)

    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.text(
        0.02,
        0.96,
        f"テストデータ {len(test_pred):,}件\n表示範囲: -10〜+25分（範囲外 {out_11:,}件）",
        transform=ax.transAxes,
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.9),
    )
    ax.set_xlabel("実測遅延（分）", fontsize=11, labelpad=8)
    ax.set_ylabel("予測遅延（分）", fontsize=11, labelpad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
    ax.set_title(
        "実測遅延 vs 予測遅延：通常域は理想線付近に集中、大遅延域は控えめな予測",
        fontsize=12.4,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "both")
    save_fig(fig, "11_error_actual_vs_pred.png")

    # 12: Error Histogram
    err_arr_s = test_pred["model_error_seconds"].to_numpy(dtype=float)
    err_m = err_arr_s / 60.0
    ex_lo, ex_hi = -15.0, 15.0
    bins_12 = np.arange(ex_lo, ex_hi + 0.5, 0.5)
    in_12 = err_m[(err_m >= ex_lo) & (err_m <= ex_hi)]
    below_12 = int((err_m < ex_lo).sum())
    above_12 = int((err_m > ex_hi).sum())
    mean_err_s = float(np.mean(err_arr_s))
    med_err_s = float(np.median(err_arr_s))

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.hist(in_12, bins=bins_12, color="#34d399", edgecolor="white", linewidth=0.5, alpha=0.9, zorder=2)
    ax.axvline(0, color="#64748b", linestyle=":", linewidth=1.4, zorder=3)
    ax.axvline(med_err_s / 60.0, color=C_TEAL, linestyle="--", linewidth=2.0, zorder=4)
    ax.axvline(mean_err_s / 60.0, color=C_RED, linestyle="-", linewidth=2.0, zorder=4)

    ax.text(
        med_err_s / 60.0 - 0.35,
        0.92,
        f"中央値誤差\n{med_err_s:+.1f}秒",
        transform=ax.get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_TEAL, lw=0.8),
    )
    ax.text(
        mean_err_s / 60.0 + 0.35,
        0.76,
        f"平均誤差\n{mean_err_s:+.2f}秒",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=C_RED, lw=0.8),
    )
    ax.text(
        0.985,
        0.95,
        f"誤差定義：予測遅延 − 実測遅延\n・＋値＝遅め（過大）に予測\n・−値＝早め（過小）に予測\n範囲外: <-15分 {below_12:,}件 / >+15分 {above_12:,}件",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8fafc", edgecolor="#cbd5e1", lw=0.9),
    )

    ax.set_xlim(ex_lo, ex_hi)
    ax.set_xlabel("予測誤差（分）  ［予測遅延 − 実測遅延］", fontsize=11, labelpad=8)
    ax.set_ylabel("テストイベント数（件）", fontsize=11, labelpad=8)
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_title(
        f"予測誤差の分布：平均 {mean_err_s:+.2f}秒 とやや遅め予測（過大側）に偏る",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "y")
    save_fig(fig, "12_error_histogram.png")

    # 13: MAE by Hour
    test_pred["abs_err"] = np.abs(err_arr_s)
    hr_mae = (
        test_pred.groupby(["is_weekend", "hour"])["abs_err"]
        .agg(count="count", mae="mean")
        .reset_index()
    )
    excluded_hr_13 = hr_mae[hr_mae["count"] < min_hour_n]
    hr_mae_plot = hr_mae[hr_mae["count"] >= min_hour_n].sort_values("hour")

    fig, ax = plt.subplots(figsize=(10, 5.8))
    for is_wk, lbl, color in [(0, "平日", C_BLUE), (1, "土日", C_RED)]:
        sub = hr_mae_plot[hr_mae_plot["is_weekend"] == is_wk]
        if sub.empty:
            continue
        ax.plot(sub["hour"], sub["mae"], color=color, linewidth=2.3, marker="o", markersize=5.2, label=f"{lbl} MAE")

    ax.axhline(recalc_mae, color=C_SLATE, linestyle="--", linewidth=1.6, label=f"全体平均MAE（{recalc_mae:.1f}秒）")
    ax.set_xticks(sorted(hr_mae_plot["hour"].unique()))
    ax.set_xlabel("予定時刻の時間帯（時）", fontsize=11, labelpad=8)
    ax.set_ylabel("MAE：平均絶対誤差（秒）", fontsize=11, labelpad=8)
    ax.set_ylim(bottom=0)
    ax.text(
        0.01,
        0.97,
        f"※ テストデータ（{len(test_pred):,}件）のうち {min_hour_n}件以上の時間帯を表示（除外 {len(excluded_hr_13)}区分）",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        color="#475569",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.90), frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.2)
    ax.set_title(
        "時間帯別の予測誤差（MAE）：どの時間帯で予測が難しくなるか",
        fontsize=12.8,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "y")
    save_fig(fig, "13_error_mae_by_hour.png")

    # 14: MAE by Actual Delay Band
    band_defs = [
        ("早着\n(<0分)", -np.inf, 0.0),
        ("0〜2分\n(0〜119秒)", 0.0, 120.0),
        ("2〜5分\n(120〜299秒)", 120.0, 300.0),
        ("5〜10分\n(300〜599秒)", 300.0, 600.0),
        ("10分超\n(600秒〜)", 600.0, np.inf),
    ]
    tp_delay = test_pred["delay_seconds"].to_numpy(dtype=float)
    band_rows = []
    for lbl, lo, hi in band_defs:
        if np.isinf(lo):
            mask = tp_delay < hi
        elif np.isinf(hi):
            mask = tp_delay >= lo
        else:
            mask = (tp_delay >= lo) & (tp_delay < hi)
        sub_abs = test_pred["abs_err"].to_numpy(dtype=float)[mask]
        sub_err = err_arr_s[mask]
        band_rows.append({
            "label": lbl,
            "n": int(mask.sum()),
            "mae": float(np.mean(sub_abs)) if mask.any() else 0.0,
            "mean_error": float(np.mean(sub_err)) if mask.any() else 0.0,
        })
    band_df = pd.DataFrame(band_rows)

    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    bar_colors_14 = [C_SLATE, C_TEAL, C_BLUE, C_ORANGE, C_RED]
    xb = np.arange(len(band_df))
    bars_14 = ax.bar(xb, band_df["mae"], color=bar_colors_14, width=0.58, zorder=3)
    for bar, (_, r) in zip(bars_14, band_df.iterrows()):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(band_df["mae"]) * 0.025,
            f"MAE {h:.0f}秒\n(平均 {r['mean_error']:+.0f}秒)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    ax.set_xticks(xb)
    ax.set_xticklabels([f"{r['label']}\n(n={r['n']:,})" for _, r in band_df.iterrows()], fontsize=9.3)
    ax.set_ylim(0, max(band_df["mae"]) * 1.28)
    ax.set_ylabel("MAE：平均絶対誤差（秒）", fontsize=11, labelpad=8)
    ax.text(
        0.015,
        0.96,
        "※ 括弧内の「平均」は（予測 − 実測）：負値は実測より早め（過小）に予測していることを示す",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        color="#475569",
    )
    ax.set_title(
        "実測遅延帯別の誤差：通常帯は高精度だが、早着・10分超の大遅延ほど外しやすい",
        fontsize=12.4,
        fontweight="bold",
        pad=14,
        loc="left",
    )
    style_axes(ax, "y")
    save_fig(fig, "14_error_mae_by_delay_band.png")

    # Summary Markdown
    r1, r2 = route_fan_info[0], route_fan_info[1]
    peak_p90_idx = np.unravel_index(np.nanargmax(p90_grid), p90_grid.shape)
    peak_p90_val = float(p90_grid[peak_p90_idx])
    peak_p90_lbl = f"{WEEKDAY_LABELS[peak_p90_idx[0]]}曜 {all_hours_hm[peak_p90_idx[1]]}時"
    peak_iqr_idx = np.unravel_index(np.nanargmax(iqr_grid), iqr_grid.shape)
    peak_iqr_val = float(iqr_grid[peak_iqr_idx])
    peak_iqr_lbl = f"{WEEKDAY_LABELS[peak_iqr_idx[0]]}曜 {all_hours_hm[peak_iqr_idx[1]]}時"

    top3_fi_str = " / ".join(
        f"{r['original_feature']} ({r['gain_pct']:.1f}%)" for _, r in top3_fi.iterrows()
    )
    fi_table = "\n".join(
        f"| {r['original_feature']} | {r['label_jp']} | {r['gain']:,.0f} | {r['gain_pct']:.2f}% | {int(r['split']):,} | {r['split_pct']:.2f}% |"
        for _, r in fi_grouped.iterrows()
    )
    unseen_table = "\n".join(
        f"| `{r['feature']}` | {r['train_unique']} | {r['test_unique']} | {r['unseen_unique_count']} | {r['unseen_test_rows']:,} | {r['unseen_test_pct']:.3f}% | {r['examples']} |"
        for r in unseen_rows
    )
    band_table = "\n".join(
        f"| {r['label'].replace(chr(10), ' ')} | {r['n']:,} | {r['mae']:.2f} | {r['mean_error']:+.2f} |"
        for _, r in band_df.iterrows()
    )

    worst_hr_wk = hr_mae_plot[hr_mae_plot["is_weekend"] == 0].sort_values("mae", ascending=False).iloc[0]
    worst_hr_we = hr_mae_plot[hr_mae_plot["is_weekend"] == 1].sort_values("mae", ascending=False).iloc[0]
    agency_md = "\n".join(f"- `{line}`" for line in agency_lines) if agency_lines else "- （`agency.txt` 未検出）"
    routes_status = "あり" if has_routes_txt else "なし"
    fence = chr(96) * 3

    summary_md = f"""# 発表スライド用グラフ 集計サマリー（自動生成）

- 出力先: `outputs/presentation_charts/`
- 使用フォント: `{selected_font}`
- 採用データ: `{DATA_PATH}`（{total_n:,}行 / 欠損 {full_nulls}件 / {total_days}日間）
- 採用テスト予測: `{TEST_PRED_PATH}`（{len(test_pred):,}行 / 欠損 {pred_nulls}件）
- Static GTFS `routes.txt`: {routes_status}（結合一致: `static_route_id` {static_join_hits}/{len(static_rids_unique)}、`route_id` {rt_join_hits}/{len(rt_rids_unique)}）

## 0. 事業者名・データ定義の確認結果

### `agency.txt`
{agency_md}

### Baseline（`historical_median_baseline`）の定義
{fence}python
{baseline_groups_src}
{fence}

### 予測誤差の符号定義（全{len(test_pred):,}行検算済み）
- `model_error_seconds = model_prediction_seconds - delay_seconds`（最大差 `{model_diff.max():.2e}`）
- `baseline_error_seconds = baseline_prediction_seconds - delay_seconds`（最大差 `{base_diff.max():.2e}`）
- **正値（＋）＝ 実際より遅め（過大）に予測 ／ 負値（−）＝ 実際より早め（過小）に予測**
- JSONと再計算値の一致: MAE `{m_lgb['mae_seconds']}`/`{recalc_mae:.2f}`, RMSE `{m_lgb['rmse_seconds']}`/`{recalc_rmse:.2f}`, 5分以内 `{m_lgb['within_5_minutes']}`/`{recalc_w5:.4f}`, 10分以内 `{m_lgb['within_10_minutes']}`/`{recalc_w10:.4f}`, 平均誤差 `{m_lgb['mean_error_seconds']}`/`{recalc_me:.2f}`

### `onnx_export_report.json` の値
- `validation_rows`: `{onnx_report.get('validation_rows')}` / `max_abs_prediction_difference_seconds`: `{onnx_report.get('max_abs_prediction_difference_seconds')}` / `mean_abs_prediction_difference_seconds`: `{onnx_report.get('mean_abs_prediction_difference_seconds')}` / `onnx_size_bytes`: `{onnx_report.get('onnx_size_bytes')}`

## 1. 学習・テスト分割と分布差
- `file_date` 一致: train={len(train_df):,} (match={train_rows_match}), test={len(test_df):,} (match={test_rows_match}), test_pred={len(test_pred):,} (match={test_pred_rows_match})
- 件数比率: 学習 **{100*len(train_df)/total_n:.1f}%**（{train_days}日） / テスト **{100*len(test_df)/total_n:.1f}%**（{test_days}日）
- `file_date != start_date` のズレ行数: **{date_mismatch_count:,}件**（{100*date_mismatch_count/total_n:.2f}%）

| 区分 | 件数 | 平均(秒) | 標準偏差(秒) | 最小(秒) | 25%点 | 中央値(秒) | 75%点 | IQR(秒) | 90%点(秒) | 95%点(秒) | 最大(秒) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 全体 | {full_stats['n']:,} | {full_stats['mean']:.1f} | {full_stats['std']:.1f} | {full_stats['min']:.0f} | {full_stats['q25']:.0f} | {full_stats['median']:.0f} | {full_stats['q75']:.0f} | {full_stats['iqr']:.0f} | {full_stats['p90']:.0f} | {full_stats['p95']:.0f} | {full_stats['max']:.0f} |
| 学習 | {train_stats['n']:,} | {train_stats['mean']:.1f} | {train_stats['std']:.1f} | {train_stats['min']:.0f} | {train_stats['q25']:.0f} | {train_stats['median']:.0f} | {train_stats['q75']:.0f} | {train_stats['iqr']:.0f} | {train_stats['p90']:.0f} | {train_stats['p95']:.0f} | {train_stats['max']:.0f} |
| テスト | {test_stats['n']:,} | {test_stats['mean']:.1f} | {test_stats['std']:.1f} | {test_stats['min']:.0f} | {test_stats['q25']:.0f} | {test_stats['median']:.0f} | {test_stats['q75']:.0f} | {test_stats['iqr']:.0f} | {test_stats['p90']:.0f} | {test_stats['p95']:.0f} | {test_stats['max']:.0f} |

## 2. 14枚のグラフ：事実・集計条件・スライド用一言案
1. **`01_delay_distribution.png`**（全体 {total_n:,}件、表示 -10〜+25分、範囲外: <-10分 {below_01:,}件 / >+25分 {above_01:,}件）: 中央値 {med_m:.1f}分・平均 {mean_m:.1f}分に対し、90%点 {p90_m:.1f}分・95%点 {p95_m:.1f}分。0分以下 {100*q_le_0/total_n:.1f}%、+15分超 {100*q_gt_900/total_n:.1f}%。
2. **`02_delay_by_hour_trend.png`**（{min_hour_n}件以上、除外 {len(excluded_hr_02)}区分）: 時間帯・平日/土日で中央値と90%点が大きく変動。
3. **`03_heatmap_weekday_hour_p90.png`**（{min_cell_n}件以上、除外セル {excluded_cells}）: 90%点最大は **{peak_p90_lbl}** の **{peak_p90_val:.1f}分**。
4. **`04_heatmap_weekday_hour_iqr.png`**（{min_cell_n}件以上、除外セル {excluded_cells}）: IQR最大は **{peak_iqr_lbl}** の **{peak_iqr_val:.1f}分**。
5. **`05_daily_trend_and_split.png`**（52日間、12/07-08分割）: 学習平均 {train_stats['mean']/60:.2f}分・90%点 {train_stats['p90']/60:.2f}分 vs テスト平均 {test_stats['mean']/60:.2f}分・90%点 {test_stats['p90']/60:.2f}分。
6. **`06_stop_sequence_fan_route1.png`**（arrival 1位 `route_id={r1['route_id']}`、{r1['arrival_rows']:,}件、最多 `static_route_id={r1['dominant_static_route_id']}`、観測 `{r1['observed_static_route_ids']}`、`route_mapping.json`: `{r1['route_mapping_entry']}`、GTFS名: `{r1['gtfs_name'] or '未取得'}`、{r1['min_seq_n_used']}件以上 {r1['plotted_sequences']}地点、除外 {r1['excluded_sequences']}）。
7. **`07_stop_sequence_fan_route2.png`**（arrival 2位 `route_id={r2['route_id']}`、{r2['arrival_rows']:,}件、最多 `static_route_id={r2['dominant_static_route_id']}`、観測 `{r2['observed_static_route_ids']}`、`route_mapping.json`: `{r2['route_mapping_entry']}`、GTFS名: `{r2['gtfs_name'] or '未取得'}`、{r2['min_seq_n_used']}件以上 {r2['plotted_sequences']}地点、除外 {r2['excluded_sequences']}、縦軸は06と統一）。
8. **`08_model_comparison_error.png`**: MAE {m_base['mae_seconds']}→{m_lgb['mae_seconds']}秒（−{mae_diff:.2f}秒 / −{mae_pct:.1f}%）、RMSE {m_base['rmse_seconds']}→{m_lgb['rmse_seconds']}秒（−{rmse_diff:.2f}秒 / −{rmse_pct:.1f}%）。
9. **`09_model_comparison_accuracy.png`**: 5分以内 {base_acc_vals[0]:.2f}%→{lgb_acc_vals[0]:.2f}%（+{w5_pt:.2f}pt）、10分以内 {base_acc_vals[1]:.2f}%→{lgb_acc_vals[1]:.2f}%（+{w10_pt:.2f}pt）。
10. **`10_feature_importance_gain.png`**（718列→10特徴量集約、`fi_matches_gain={fi_matches_gain}`）: 上位3位は {top3_fi_str}。
11. **`11_error_actual_vs_pred.png`**（テスト {len(test_pred):,}件、表示 -10〜+25分、範囲外 {out_11:,}件）。
12. **`12_error_histogram.png`**（誤差=予測−実測、表示 -15〜+15分、範囲外: <-15分 {below_12:,}件 / >+15分 {above_12:,}件）: 平均 {mean_err_s:+.2f}秒、中央値 {med_err_s:+.1f}秒。
13. **`13_error_mae_by_hour.png`**（{min_hour_n}件以上、除外 {len(excluded_hr_13)}区分）: MAE最大は平日 **{int(worst_hr_wk['hour'])}時（{worst_hr_wk['mae']:.1f}秒）**、土日 **{int(worst_hr_we['hour'])}時（{worst_hr_we['mae']:.1f}秒）**。
14. **`14_error_mae_by_delay_band.png`**: 下表参照。

### 実測遅延帯別の誤差内訳
| 実測遅延帯 | 件数 | MAE(秒) | 平均誤差(予測−実測, 秒) |
|---|---:|---:|---:|
{band_table}

## 3. 特徴量重要度（元10特徴量に集約）
| 特徴量 | 日本語ラベル | Gain合計 | Gain構成比 | Split合計 | Split構成比 |
|---|---|---:|---:|---:|---:|
{fi_table}

## 4. テスト期間の未知カテゴリ／値（全10特徴量）
| 特徴量 | 学習ユニーク数 | テストユニーク数 | 未知ユニーク数 | 未知テスト行数 | 未知割合 | 例（最大5件） |
|---|---:|---:|---:|---:|---:|---|
{unseen_table}

## 5. データ品質・極端値
- 極端早着: `< -600秒` {q_lt_m600:,}件 ({100*q_lt_m600/total_n:.3f}%) / `< -1,800秒` {q_lt_m1800:,}件 ({100*q_lt_m1800/total_n:.3f}%) / `< -3,600秒` {q_lt_m3600:,}件 ({100*q_lt_m3600/total_n:.3f}%)
- 大遅延: `> 1,800秒` {q_gt_1800:,}件 ({100*q_gt_1800/total_n:.3f}%) / `> 3,600秒` {q_gt_3600:,}件 ({100*q_gt_3600/total_n:.3f}%)
- 全体割合: `<= 0秒` {100*q_le_0/total_n:.2f}% / `<= 300秒` {100*q_le_300/total_n:.2f}% / `<= 600秒` {100*q_le_600/total_n:.2f}% / `> 900秒` {100*q_gt_900/total_n:.2f}%
"""
    summary_path = OUT_DIR / "slide_summary.md"
    summary_path.write_text(summary_md, encoding="utf-8")
    print(f"[Saved] {summary_path}")
    print("\nALL DONE!")


if __name__ == "__main__":
    main()
