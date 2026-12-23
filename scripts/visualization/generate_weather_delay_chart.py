from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(".")
WEATHER_DATA_PATH = ROOT / "data/analytics/ml/vehicle_stop_delay_dataset_weather/stop_delay_dataset_weather.parquet"
OUT_DIR = ROOT / "outputs/presentation_charts"
OUT_FILENAME = "15_weather_delay_check.png"

MIN_BAND_N = 30
BAND_LABELS = ["朝(〜9時)", "昼(10-15時)", "夕(16-19時)", "夜(20時〜)"]
RAIN_LABELS = ["降水なし(0mm)", "弱雨(0-1mm)", "雨(1mm超)"]
RAIN_COLORS = ["#64748b", "#38bdf8", "#1d4ed8"]
WEEKDAY_LABELS = ["月", "火", "水", "木", "金", "土", "日"]

C_DARK = "#1e293b"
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


def main() -> None:
    if not WEATHER_DATA_PATH.exists():
        raise FileNotFoundError(f"Weather dataset not found: {WEATHER_DATA_PATH}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_japanese_font()

    wdf = read_parquet_safe(WEATHER_DATA_PATH)
    wdf = wdf.dropna(subset=["delay_seconds", "precipitation", "scheduled_event_datetime"]).copy()

    dt = pd.to_datetime(wdf["scheduled_event_datetime"])
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("Asia/Tokyo")
    else:
        dt = dt.dt.tz_convert("Asia/Tokyo")

    wdf["hour"] = dt.dt.hour.astype(int)
    wdf["dow"] = dt.dt.day_of_week.astype(int)
    wdf["is_weekend"] = (wdf["dow"] >= 5).astype(int)
    wdf["file_date_str"] = pd.to_datetime(wdf["file_date"]).dt.strftime("%Y-%m-%d")
    wdf["band"] = pd.cut(wdf["hour"], bins=[-1, 9, 15, 19, 24], labels=BAND_LABELS).astype(str)
    wdf["rain_bin"] = np.where(
        wdf["precipitation"] > 1.0,
        RAIN_LABELS[2],
        np.where(wdf["precipitation"] > 0.0, RAIN_LABELS[1], RAIN_LABELS[0]),
    )

    d_min = wdf["file_date_str"].min()
    d_max = wdf["file_date_str"].max()
    n_days = int(wdf["file_date_str"].nunique())
    n_rows = int(len(wdf))
    r_p = float(wdf["precipitation"].corr(wdf["delay_seconds"], method="pearson"))
    r_s = float(wdf["precipitation"].corr(wdf["delay_seconds"], method="spearman"))

    we_rain = wdf[(wdf["is_weekend"] == 1) & (wdf["precipitation"] > 1.0)]
    we_rain_n = int(len(we_rain))
    sat_rain_n = int((we_rain["dow"] == 5).sum())
    if we_rain_n > 0:
        vc = we_rain["file_date_str"].value_counts()
        top_date = str(vc.index[0])
        top_share = 100.0 * int(vc.iloc[0]) / we_rain_n
        top_dow = WEEKDAY_LABELS[pd.Timestamp(top_date).day_of_week]
        bias_note = (
            f"土日「雨(1mm超)」{we_rain_n:,}件のうち {top_share:.1f}% が "
            f"{top_date[5:]}({top_dow}) 1日分（土曜は {sat_rain_n:,}件）。"
        )
    else:
        bias_note = "土日「雨(1mm超)」の該当レコードなし。"

    rows = []
    for (wk, band, rf), g in wdf.groupby(["is_weekend", "band", "rain_bin"]):
        arr = g["delay_seconds"].to_numpy(dtype=float) / 60.0
        rows.append({
            "is_weekend": int(wk),
            "band": band,
            "rain_bin": rf,
            "n": int(len(arr)),
            "days": int(g["file_date_str"].nunique()),
            "med_m": float(np.median(arr)),
            "p90_m": float(np.quantile(arr, 0.90)),
        })
    agg = pd.DataFrame(rows)
    valid_agg = agg[agg["n"] >= MIN_BAND_N]
    if valid_agg.empty:
        raise ValueError(f"No group has at least {MIN_BAND_N} rows.")
    ymax = float(valid_agg["p90_m"].max())

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 6.2), sharey=True)
    x = np.arange(len(BAND_LABELS))
    width = 0.255

    for ax, wk, panel_title in zip(axes, [0, 1], ["平日（is_weekend=0）", "土日（is_weekend=1）"]):
        sub = agg[agg["is_weekend"] == wk]
        for i, (rf, col) in enumerate(zip(RAIN_LABELS, RAIN_COLORS)):
            offs = x + (i - 1) * width
            vals, days_list, valid = [], [], []
            for b in BAND_LABELS:
                hit = sub[(sub["band"] == b) & (sub["rain_bin"] == rf)]
                if len(hit) == 1 and int(hit.iloc[0]["n"]) >= MIN_BAND_N:
                    vals.append(float(hit.iloc[0]["p90_m"]))
                    days_list.append(int(hit.iloc[0]["days"]))
                    valid.append(True)
                else:
                    vals.append(0.0)
                    days_list.append(0)
                    valid.append(False)

            ax.bar(offs, vals, width=width * 0.92, color=col, label=rf, zorder=3)
            for ox, v, d, ok in zip(offs, vals, days_list, valid):
                if ok:
                    ax.text(
                        ox,
                        v + ymax * 0.018,
                        f"{v:.1f}\n({d}日)",
                        ha="center",
                        va="bottom",
                        fontsize=7.6,
                        color=C_DARK,
                        linespacing=1.15,
                    )
                else:
                    ax.text(
                        ox,
                        ymax * 0.02,
                        f"n<{MIN_BAND_N}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        color="#64748b",
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(BAND_LABELS, fontsize=10)
        ax.set_title(panel_title, fontsize=12, pad=10, color=C_DARK)
        style_axes(ax, "y")

    axes[0].set_ylabel("遅延時間の90%点（分）", fontsize=11)
    axes[0].set_ylim(0, ymax * 1.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.855),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.065,
        0.945,
        "天候（降水量）別の遅延90%点：一律な悪化はなく、土日の強雨は標本偏りあり",
        fontsize=13.5,
        ha="left",
        va="top",
        color=C_DARK,
    )
    fig.text(
        0.065,
        0.893,
        f"Open-Meteo結合データ {n_days}日間（{d_min}〜{d_max} / {n_rows:,}件） ※12/03以降（テスト期間含む）は未結合 ／ 縦軸は左右統一",
        fontsize=9.2,
        ha="left",
        va="top",
        color="#475569",
    )
    fig.text(
        0.065,
        0.04,
        f"※ 全体相関（precipitation vs delay_seconds）: Pearson {r_p:+.3f} / Spearman {r_s:+.3f}　｜　{bias_note}",
        fontsize=8.6,
        ha="left",
        va="bottom",
        color="#475569",
    )
    fig.text(
        0.065,
        0.012,
        f"※ 棒の上は「90%点（分）」と「該当ユニーク日数」。{MIN_BAND_N}件未満の区分は「n<{MIN_BAND_N}」として非表示。",
        fontsize=8.2,
        ha="left",
        va="bottom",
        color="#64748b",
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.76, bottom=0.17, wspace=0.07)
    save_fig(fig, OUT_FILENAME)

    print(f"[Stats] rows={n_rows:,}, days={n_days} ({d_min}..{d_max}), pearson={r_p:+.4f}, spearman={r_s:+.4f}")
    print(f"[Bias]  {bias_note}")


if __name__ == "__main__":
    main()
