# 停留所単位の運行観測テーブル

## 目的

GTFS-RT Trip UpdatesとGTFS Staticの対応結果を使い、停留所ごとの予定時刻・RTイベント時刻・遅延情報を同じ観測レコード上で比較できる分析データ層を作る。

## 入出力

- 入力：`data/analytics/calendar_enriched/trip_updates/date=YYYY-MM-DD/data.parquet`
- 出力：`data/analytics/stop_observations/trip_updates/date=YYYY-MM-DD/data.parquet`
- 品質レポート：`reports/stop_observations_quality_summary.csv`

## 粒度と履歴

1行は重複排除後のTrip Updates stop_time_update観測1件。`feed_timestamp` ごとの履歴を保持し、異なる配信時点の観測を集約しない。入力の全カラムを保持するため、RT・Static照合・カレンダー・ファイル出所を追跡できる。

## 追加カラム

- `stop_sequence_int`：数値型の停留所順序
- `scheduled_arrival_seconds` / `scheduled_departure_seconds`：GTFS時刻を午前0時からの秒数に変換した値
- `scheduled_arrival_datetime` / `scheduled_departure_datetime`：`service_date` を基準にAsia/Tokyoで展開した予定日時
- `rt_arrival_datetime` / `rt_departure_datetime`：GTFS-RTイベント日時
- `rt_arrival_minus_schedule_seconds` / `rt_departure_minus_schedule_seconds`：RTイベント日時と予定日時の差分（秒）
- `static_stop_time_matched`：Static stop_times由来の `static_stop_id` が存在するか
- `has_rt_arrival_event` / `has_rt_departure_event`：RTイベント日時の有無

## 時刻の扱い

GTFS時刻の時は24以上になる場合があるため、通常の時刻型への変換ではなく、時・分・秒を分解してサービス日からの秒数として扱う。これにより `25:10:00` のような翌日扱いの時刻を保持する。

`arrival_delay` / `departure_delay` はGTFS-RTが提供した値をそのまま保持する。RTイベント日時と予定日時の差分は別カラムで計算し、両者を同じ値と仮定しない。RTイベント時刻は予測値の場合があるため「実績」と呼ばない。

## 保持するデータ品質上の注意

- Static未照合行を削除しない。
- `service_calendar_active` がnullの行を削除・inactiveに変換しない。
- `feed_timestamp` をまたぐ観測をまとめない。
- 元の全カラムと `source_file_names` / `source_record_count` を保持する。
- 既存のnormalized / deduplicated / calendar_enrichedを変更しない。

## 実行

```bash
uv run python scripts/build_stop_observations.py
uv run python scripts/build_stop_observations.py --date 2026-11-21
uv run python scripts/build_stop_observations.py --force
```

全36日を処理する。品質レポートではパーティションごとの行数、Static stop_times照合数、予定時刻・RTイベント・delayの有効件数、カレンダー状態を記録する。
