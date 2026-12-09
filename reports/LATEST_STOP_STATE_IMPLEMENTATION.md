# 最新停留所状態テーブル実装メモ

## 目的

GTFS-RT Trip Updatesの観測履歴から、便インスタンス・停留所ごとに最新の観測レコードを1行にまとめる。既存の `stop_observations` は時系列分析用の履歴として保持し、この処理では変更しない。

## 粒度とキー

1行の粒度は「運行日 × trip instance × stop_sequence」。

キー：
- `service_date`
- `trip_id`
- `start_date`
- `start_time`
- `stop_sequence`

`trip_id` 単独ではなく運行日とRT trip descriptorを含める。停留所IDではなく `stop_sequence` をキーに含め、同じ便内の停留所訪問を区別する。

## 最新行の選択

- `feed_timestamp` の最大値を最新スナップショットとする。
- 同じfeed timestamp内では `timestamp` を副次ソートキーとする。
- 最新行の全カラムを採用する。
- 古い観測からのforward-fillはしない。最新行のNULLはNULLのまま残す。
- `first_seen_feed_timestamp`、`last_seen_feed_timestamp`、`observation_count`、`distinct_feed_timestamp_count` を追加し、観測履歴の要約を保持する。
- `feed_timestamp` は選択された最新時刻に設定する。

## 注意事項

これは「最新RT観測状態」であり、最終的な実到着・実出発を保証するテーブルではない。RTの `departure_time` / `departure_delay` は提供された最新レコードの値として扱う。最新行に値がなければ、過去値で補完しない。

10月30日のStatic未照合データも入力に含まれる。Static照合状態やカレンダーunknownを変更・除外しない。

## 出力

- `data/analytics/latest_stop_state/trip_updates/date=YYYY-MM-DD/data.parquet`
- `reports/latest_stop_state_quality_summary.csv`

入力は `data/analytics/stop_observations/trip_updates`。既存のraw、normalized、deduplicated、calendar_enriched、stop_observationsは変更しない。
