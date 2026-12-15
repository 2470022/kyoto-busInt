# 京都市バス遅延分析・予測プロジェクト 実装概要

最終更新: 2026-12-16

## 1. プロジェクトの目的

京都市バスのGTFS / GTFS-RTデータを蓄積・整備し、停留所単位の遅延状況を分析するとともに、将来的な移動計画や当日の運行判断に利用できる遅延予測APIを構築する。

現在は、過去の運行実績から指定した未来日時の停留所イベント（到着・出発）の遅延秒数を推定する「未来予定用遅延予測API v1」が実装され、`POST /predict/future` がHTTP 200で応答することを確認済み。

## 2. データ処理基盤

### 2.1 データの基本構成

主なデータはParquetで保存し、日付パーティションを利用している。

- 正規化済みGTFS-RT:
  - `data/analytics/normalized/trip_updates/date=YYYY-MM-DD/`
  - `data/analytics/normalized/vehicle_positions/date=YYYY-MM-DD/`
- 停留所単位のTrip Updates観測:
  - `data/analytics/stop_observations/trip_updates/date=YYYY-MM-DD/data.parquet`
- 気象情報付与済み観測:
  - `data/analytics/weather_enriched_observations/trip_updates/date=YYYY-MM-DD/data.parquet`
- 最新停留所状態:
  - `data/analytics/latest_stop_state/` 以下
- 集計指標:
  - `data/analytics/metrics/` 以下
- SQLiteエクスポート:
  - `data/exports/kyoto_bus_metrics.sqlite3`

SQLiteはアプリケーションでの履歴集計表示等を想定したエクスポートであり、機械学習の主たる学習元は詳細なParquetデータセットである。

### 2.2 重複排除・正規化

` scripts/build_deduplicated.py`（実際のファイル名は `scripts/build_deduplicated.py`）で重複排除を行い、元レコードの由来を追跡できるように以下の情報を保持している。

- `source_file_names`
- `source_file_count`
- `source_record_count`

監査では、Trip UpdatesとVehicle Positionsの重複レコードを整理し、由来情報の整合性も確認している。

### 2.3 Static GTFSとの結合

Static GTFSは以下に配置されている。

`data/processed/static_gtfs/current/`

主なファイル:

- `routes.txt`
- `trips.txt`
- `stop_times.txt`
- `stops.txt`
- `calendar.txt`
- `calendar_dates.txt`

RTの`route_id`とStatic GTFSの`route_id`は必ずしも同じではない。`trip_id`を介してStatic GTFSのtripに結び付ける方針であり、`route_id - 1`のような一律変換は行わない。

統合データには、Static側の路線・便・停留所・時刻表情報や、予定時刻との差分などを付与している。

## 3. 遅延ラベルの構築

### 3.1 Vehicle Positionsからのイベント推定

Vehicle Positionsの`current_status`は次の意味を持つ。

- `0`: INCOMING_AT
- `1`: STOPPED_AT
- `2`: IN_TRANSIT_TO

`STOPPED_AT`は停留所近傍に位置する傾向が強いことを確認している。ただし、GTFS-RTのfeed timestampと車両位置のtimestampは異なるため、両方を区別して扱う。

主な遷移候補:

- `0 -> 1`: 到着候補
- `1 -> 0`: 出発境界候補
- `1 -> 2`: 補助的な出発候補

イベント時刻は連続するスナップショット間の区間であり、厳密な実イベント時刻ではない。したがって、イベント時刻の不確実性を表す下限・上限や観測間隔を保持する。

### 3.2 イベントラベル監査結果

` scripts/build_vehicle_stop_event_labels.py` でイベントラベルを作成している。

監査結果の概要:

- 到着の高品質ラベル: 80,083件
- 出発の高品質ラベル: 118,175件
- 合計: 198,258件
- 到着イベントの観測区間中央値: 約70秒
- 出発イベントの観測区間中央値: 約43秒

長すぎる観測間隔、重複境界、次停留所が曖昧な候補などは監査・除外対象としている。

出力:

`data/analytics/ml/vehicle_stop_event_labels/`

- `event_labels.parquet`
- `event_label_audit.parquet`
- `rejected_event_labels.parquet`
- `auxiliary_departure_labels.parquet`

### 3.3 停留所遅延データセット

` scripts/build_vehicle_stop_delay_dataset.py` でイベントラベルをStatic GTFSの時刻表と結合し、遅延データセットを作成している。

出力:

`data/analytics/ml/vehicle_stop_delay_dataset/`

- `stop_delay_dataset.parquet`
- `stop_delay_join_audit.parquet`
- `stop_delay_dataset_summary.parquet`
- `stop_delay_schedule_conflicts.parquet`

結果:

- 高品質イベントラベル: 198,258件
- 時刻表との結合成功: 197,860件
- 未結合: 398件
- 結合成功率: 約99.7993%
- 時刻表競合キー: 0件

未結合398件の追加監査では、380件が対応する停留所観測なし、18件がStatic stop-time未一致に分類された。これらは学習データから除外されている。

データセットの主な列:

- 識別: `file_date`, `trip_id`, `vehicle_id`, `route_id`, `static_route_id`, `stop_id`
- 停留所順序: `stop_sequence_int`
- イベント: `event_type`, `boundary_type`
- イベント推定時刻: `event_lower_bound`, `event_upper_bound`, `event_estimated_at`
- 予定時刻: `scheduled_event_datetime`
- 目的変数: `delay_seconds`
- 品質情報: `event_interval_seconds`, `snapshot_interval_seconds`, `label_source`

`delay_seconds`は予定イベント時刻と推定イベント時刻の差であり、負値（予定より早い）も取り得る。

## 4. 未来予定用遅延予測モデル

### 4.1 現行RandomForestモデル

学習スクリプト:

`scripts/train_future_delay_model.py`

モデル成果物:

`data/analytics/ml/future_delay_model/`

- `future_delay_model.joblib`
- `model_metadata.json`
- `evaluation_metrics.json`
- `test_predictions.parquet`

学習データ:

- 197,860行
- 2026-10-28〜2026-12-02
- 36日分

時系列分割:

- 学習: 2026-10-28〜2026-11-24、149,117行
- テスト: 2026-11-25〜2026-12-02、48,743行

特徴量:

- カテゴリ: `route_id`, `static_route_id`, `stop_id`, `event_type`
- 数値: `stop_sequence_int`, `weekday`, `hour`, `minute`, `month`, `is_weekend`

目的変数:

- `delay_seconds`

評価結果:

| 指標 | RandomForest | 階層的中央値ベースライン |
|---|---:|---:|
| MAE | 160.66秒 | 185.01秒 |
| RMSE | 273.30秒 | 319.36秒 |
| 誤差5分以内 | 84.40% | 80.97% |
| 誤差10分以内 | 95.13% | 93.31% |
| 平均誤差 | +12.15秒 | -10.71秒 |

この評価は過去36日分のデータに対する時系列ホールドアウト評価であり、長期的な季節変動や未観測の運行条件に対する精度を保証するものではない。

### 4.2 LightGBM軽量化モデル（新規追加）

新しい学習スクリプト:

`scripts/train_future_delay_model_lightgbm.py`

出力先:

`data/analytics/ml/future_delay_model_lightgbm/`

既存RandomForestを残したまま、同じデータ、同じ時系列分割、同じ特徴量、同じ階層的中央値ベースラインで比較する。

現時点ではスクリプトを追加した段階であり、LightGBMの実測精度・モデルサイズは未確定。学習後に成果物の`model_metadata.json`と`evaluation_metrics.json`を確認する。

LightGBM初期設定:

- `n_estimators=800`
- `learning_rate=0.03`
- `num_leaves=31`
- `max_depth=-1`
- `min_child_samples=30`
- `subsample=0.8`
- `colsample_bytree=0.8`
- `reg_lambda=1.0`

カテゴリ特徴量はOneHotEncoderで変換し、未知カテゴリは無視する。これは現在のFastAPIがDataFrame形式の文字列カテゴリを渡す構造と互換性を維持するためである。LightGBMのネイティブカテゴリ処理ではないが、疎行列を利用しモデルサイズを抑えることを狙う。

保存時はjoblib圧縮を使用する。圧縮率は学習スクリプトの`--compression`で指定可能。

## 5. FastAPI 未来予定用API v1

エントリーポイント:

`main.py`

起動:

```bash
uv sync
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

実装済みエンドポイント:

| Method | Path | 用途 |
|---|---|---|
| GET | `/` | API概要 |
| GET | `/health` | API・モデル・GTFS読込状態 |
| GET | `/metadata` | モデル学習期間・評価指標・制約 |
| GET | `/routes` | Static GTFS路線と学習データ上のroute ID対応 |
| GET | `/stops?static_route_id=...` | 路線に属する停留所・停留所順序 |
| POST | `/predict/future` | 指定日時・停留所イベントの遅延予測 |

### 5.1 予測入力

例:

```json
{
  "route_id": "10007",
  "static_route_id": "10008",
  "stop_id": "446_1",
  "scheduled_datetime": "2026-12-20T10:30:00+09:00",
  "event_type": "arrival"
}
```

`route_id`は学習データ側のRT路線ID、`static_route_id`はStatic GTFSの路線IDとして別々に指定する。両者を同一と仮定しない。

`stop_sequence_int`は省略可能だが、同一路線内で同じ停留所が複数の順序で出現する場合は明示指定を推奨する。省略時はGTFS上で最も出現頻度の高い順序を採用する。

日時はタイムゾーン必須であり、京都の日時は`+09:00`を付ける。

### 5.2 予測出力

主な項目:

- `predicted_delay_seconds`: 予測遅延秒数
- `predicted_delay_minutes`: 予測遅延分数
- `predicted_event_datetime`: 予定時刻に予測遅延を加えた日時
- `route_pair_seen_in_training`: route_idとstatic_route_idの組み合わせが学習データに存在したか
- `evaluation`: テストデータ全体の評価指標

MAEなどの評価値は個々の予測に対する信頼区間や確率ではない。

### 5.3 現行APIの制約

- 起動時にモデルをメモリへ読み込む。
- 現行RandomForestモデルは約857MBである。
- 予測時に未来の天気やリアルタイム車両位置を使用しない。
- 未来日付の祝日・特別ダイヤを独立特徴量としては扱っていない。
- 未知のroute_id / stop_idはOneHotEncoderの未知カテゴリ処理により学習済みカテゴリ特徴量がすべて0になる可能性がある。未知カテゴリへの予測性能は別途評価が必要。
- GTFSは`data/processed/static_gtfs/current/`を起動時に読み込む。GTFS更新時はAPI再起動が必要。

## 6. 気象データの扱いと今後の注意点

気象観測値を過去のイベントに付与したデータは作成済みだが、未来予測モデルへそのまま投入することは避ける。

予測時点で利用できた情報だけを特徴量にする必要がある。過去の実測降水量を学習に使い、未来の予報降水量を推論に使うだけでは、学習・推論間で情報条件が異なる。

望ましい学習データは、各予測対象について以下を保持する。

- 予測対象日時
- 予測を実行した日時（forecast issue time）
- その実行時点で取得できたOpen-Meteo予報の降水量
- 予測対象イベントの実績遅延

過去時点の予報データを再現できない場合、気象特徴量の効果を厳密に評価できない点に注意する。

## 7. 次の開発優先順位

1. LightGBMモデルを学習し、RandomForestと精度・サイズ・学習時間・推論時間を比較する。
2. LightGBMが採用基準を満たす場合、FastAPIのモデルロード部分を差し替える。APIの入出力仕様は維持する。
3. 過去の予報発表時点を再現できる気象データセットを整備し、降水量特徴量を追加する。
4. GTFS-RTをオンデマンド取得し、当日・直前の予測を補正する仕組みを追加する。
5. 未来予定用モデルと当日リアルタイム用モデルを分け、用途ごとに評価する。

## 8. 再現・確認コマンド

LightGBM依存関係を追加して同期:

```bash
uv add "lightgbm>=4.6.0"
```

LightGBMモデル学習:

```bash
uv run python scripts/train_future_delay_model_lightgbm.py
```

パラメータを変更して学習:

```bash
uv run python scripts/train_future_delay_model_lightgbm.py \
  --n-estimators 800 \
  --learning-rate 0.03 \
  --num-leaves 31 \
  --min-child-samples 30 \
  --compression 3
```

成果物確認:

```bash
ls -lh data/analytics/ml/future_delay_model_lightgbm/
cat data/analytics/ml/future_delay_model_lightgbm/evaluation_metrics.json
cat data/analytics/ml/future_delay_model_lightgbm/model_metadata.json
```

API確認:

```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```

ブラウザで`http://localhost:8000/docs`を開く。

## 9. 用語・設計上の重要事項

- `route_id`: RT側で観測された路線ID。Static GTFSの路線IDと一致するとは限らない。
- `static_route_id`: Static GTFSの`routes.txt`に対応する路線ID。
- `stop_sequence_int`: 便内での停留所順序。
- `event_type`: `arrival`または`departure`。
- `delay_seconds`: 推定イベント時刻と予定イベント時刻との差。負値も許容する。
- `feed_timestamp`: GTFS-RTフィードの取得・生成時刻。
- `timestamp`: 車両位置等の観測時刻。feed timestampと同じ意味ではない。
- イベントラベルはスナップショット間の区間から推定したもので、厳密なイベント時刻ではない。

