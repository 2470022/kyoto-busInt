# 京都バス運行分析プロジェクト：作業記録と実装計画

更新日: 2026-12-08

## 1. 目的

京都バスのGTFS-RT（Trip Updates / Vehicle Positions）を日別Parquetで蓄積し、GTFS Staticと結合して運行分析に使えるデータセットを構築する。将来的にはFlutterアプリから分析結果を参照する。

## 2. 開発環境

- OS: WSL2 Linux
- エディタ: VS Code
- Python管理: uv
- Python: 3.14.4
- uv: 0.11.18
- 主なライブラリ: Polars 2.2.0、PyArrow 26.0.1、DuckDB 2.0.1、pytest 9.2.0、Ruff 0.17.6
- リポジトリ: `~/univ/kyoto-busInt`

`pyproject.toml` は Python `>=3.14`、Polars / PyArrow / DuckDBを実行時依存、pytest / Ruffを開発依存としている。

## 3. 現在のディレクトリ構成

```text
kyoto-busInt/
├── README.md
├── pyproject.toml
├── uv.lock
├── .python-version
├── .gitignore
├── main.py
├── data/
│   ├── raw/
│   │   └── static_gtfs/*.zip
│   ├── metadata/
│   │   └── static_assignment.csv
│   └── processed/
│       ├── trip_updates/date=YYYY-MM-DD/data.parquet
│       └── vehicle_positions/date=YYYY-MM-DD/data.parquet
├── reports/
├── scripts/
├── src/kyoto_bus/
│   ├── gtfs/
│   ├── ingestion/
│   ├── validation/
│   ├── transformations/
│   └── analytics/
└── tests/
    ├── unit/
    └── integration/
```

`.gitignore`では仮想環境、Pythonキャッシュ、raw / processedデータ等をGit管理対象外としている。`data/metadata/static_assignment.csv`は管理対象候補。実データはGitへコミットしない。

## 4. データ収集状況

Google DriveにGTFS-RTのraw `.pb` をGASで蓄積し、Colabで日別Parquetに変換している。Driveから後日追加された日付をローカルへ取り込む運用を想定。

確認済みの期間は2026-10-28〜2026-12-02の36日分、合計72ファイル。

| データセット | 総行数 | 日別のおおよその行数 |
|---|---:|---:|
| Trip Updates | 16,767,365 | 約40万〜51.7万（12/2は92,968） |
| Vehicle Positions | 1,022,272 | 約2.4万〜3.2万（12/2は5,417） |

72/72ファイルの読み込みに成功。12/2は他の日より行数が少なく、収集途中の可能性がある。Trip Updates側には11/18〜12/2のDONEファイルがあるが、Vehicle Positions側の完了状態は別途明示的に管理する必要がある。

## 5. GTFS-RTスキーマと品質監査

### Trip Updates

主な列:

`file_date`, `feed_timestamp`, `file_name`, `trip_id`, `route_id`, `direction_id`, `start_time`, `start_date`, `schedule_relationship`, `vehicle_id`, `vehicle_label`, `license_plate`, `timestamp`, `stop_sequence`, `stop_id`, `arrival_delay`, `arrival_time`, `arrival_uncertainty`, `departure_delay`, `departure_time`, `departure_uncertainty`, `schedule_relationship_stop`

### Vehicle Positions

主な列:

`file_date`, `feed_timestamp`, `file_name`, `trip_id`, `route_id`, `direction_id`, `start_time`, `start_date`, `vehicle_id`, `vehicle_label`, `license_plate`, `latitude`, `longitude`, `bearing`, `odometer`, `speed`, `current_stop_sequence`, `current_status`, `timestamp`, `congestion_level`, `stop_id`, `occupancy_status`

### 欠損・品質所見

- Trip Updatesの`arrival_delay`, `arrival_uncertainty`, `vehicle_label`, `license_plate`, `arrival_time`は全件NULL。
- Vehicle Positionsの`vehicle_label`, `license_plate`, `odometer`は全件NULL。
- Trip Updatesの`departure_delay`は全体で約4.10% NULL。日別最大は約21.36%。
- Vehicle Positionsの緯度・経度・速度の欠損は全体で約0.42%。日別最大は約2.85%。
- 主要キー（timestamp / feed_timestamp / vehicle_id / trip_id等）は監査範囲でNULLなし。
- Arrow timezone表現は期間途中で`+09:00`から`Asia/Tokyo`に変化。正規化時は`Asia/Tokyo`へ統一する。raw Parquetは変更しない。

監査成果物:
- `reports/parquet_audit_report.md`
- `reports/parquet_file_summary.csv`
- `reports/parquet_column_summary.csv`

## 6. GTFS Staticスナップショット

2026-10-22〜2026-12-01のStatic ZIPが11個存在する。主なテーブルは`agency`, `calendar`, `calendar_dates`, `routes`, `stop_times`, `stops`, `trips`等。全スナップショットで基本的な参照整合性を監査済み。

- `route_id`, `trip_id`, `stop_id`に重複なし。
- `stop_times`の`trip_id + stop_sequence`に重複なし。
- `trips`から`routes`、`stops`への参照切れなし。
- `shapes.txt`は0行。ヘッダーに`shape_dist_traveleded`という誤記がある。GTFS Static単体から路線形状を取得できないため、地図表示には別途軌跡の再構成等が必要。

主な件数はスナップショットごとに変化する。例として2026-12-01版はroutes 50、stops 627、trips 4,605、stop_times 90,586。

## 7. RTとStaticの結合監査

### 通常期間

多くの日付では最新の適切なStaticスナップショットでtrip_id / route_id / stop_idが整合し、サービスカレンダー上も有効だった。

### 例外A：2026-10-28〜10-30

10/22版と10/28版Staticは、初期3日間のRT trip_idおよびサービスカレンダーを同じようにカバーする。10/31版Staticはカレンダーの開始日が遅く、この期間には不適切。

10/28版Staticとの比較結果:
- 10/28: TU / VPともtrip_id 895件すべて一致。route_idは877件不一致。
- 10/29: TU 844件、VP 845件すべて一致。route_idはそれぞれ823 / 824件不一致。
- 10/30: 954件中951件一致。未対応3件。対応した951件のうち931件でroute_id不一致。
- 不一致したペアでは、観測されたRT route_idとStatic trips.route_idの差はすべて-1だった。ただし、この規則を全IDに一般化しない。

全期間の対応一覧監査では、初期3日間の2,693ユニークなRT trip-route-dateのうち2,690件がStatic trip_idに対応。RT route_idからStatic trips.route_idへの対応は一対一で、逆方向も一対一（衝突なし）。しかしRT route_idをStatic routes.txtに直接結合すると44種類中8種類が未対応。route_idの一律補正や直接結合を無条件に採用しない。

採用するデータ設計:
- RT `route_id`は`rt_route_id`として原値を保持。
- Static `trips.txt`の`route_id`は`static_route_id`として別カラムに保持。
- `trip_id`で便情報を結合する。
- 路線名などはStatic tripから得た`static_route_id`で参照する。ただし、この期間はID間の不一致が大きいため、暫定データであることを品質フラグに残す。
- RT route_idを直接Static routesへ結合した結果は診断用にのみ保持し、正しい路線名とみなさない。
- Static trip未対応3件は削除せず、Static由来列をNULLにする。

### 例外B：2026-11-30

11/30のRTは11/30版Staticより12/1版Staticとのtrip_id整合率が高く、12/1版では100%一致しroute_id不一致もない。よって11/30 RTには12/1版Staticを割り当てる暫定方針。

## 8. Static割当表

`data/metadata/static_assignment.csv`はRT日付とStaticスナップショットの対応を管理する。過去の監査で作成された割当は暫定状態。特に初期3日間は10/31版ではなく10/22または10/28版を使う。両版は初期3日間のtrip/calendar照合結果が同じであり、最新の過去スナップショットである10/28版を採用候補とする。

割当を変更するときは、Static ZIPのファイル名に含まれる日付とCSVの`static_date`を照合する。日付だけでZIPを曖昧に選ばない。

## 9. これからのETL設計

- raw GTFS-RT Parquetは読み取り専用。
- 正規化済みデータは`data/analytics/normalized/`以下に出力する。
- 日付パーティション単位で追加する。
- 既存出力はデフォルトでスキップし、`--force`を明示した場合だけ再生成する。
- Static割当は`static_assignment.csv`を唯一の参照元とする。
- `trip_id`を主な結合キーとする。
- RT route_idとStatic route_idは別列に保持する。
- Trip Updatesは`trip_id + stop_sequence`でstop_timesを結合し、stop_idの一致も確認できるようにする。
- Vehicle Positionsはtrip_idでtripsを結合し、stop_idでstopsを参照する。
- Staticに結合できないレコードは捨てず、NULLと品質レポートで可視化する。
- 日付ごと・データセットごとに入力行数、Static trip結合率、stop_times結合率、route_id一致率、NULL率を記録する。
- 収集完了判定は行数だけに依存せず、上流のDONE情報を別管理する。

## 10. 実装パッチの内容

同梱パッチでは、以下を追加する。

- `scripts/build_normalized.py`: 日別ETLのCLI
- `src/kyoto_bus/transformations/normalize.py`: Staticロード、結合、正規化処理
- `src/kyoto_bus/validation/quality.py`: 日別品質集計

このパッチは既存のローカルリポジトリを直接変更するものではない。ZIPを展開し、同名ファイルをプロジェクトにコピーして適用する。既存のrawデータや割当CSVは上書きしない。
