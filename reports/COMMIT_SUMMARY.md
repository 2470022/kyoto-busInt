# Kyoto BusInt — 実装・検証サマリー

## 1. このコミットの目的

京都バスGTFS-RT（Trip Updates / Vehicle Positions）とGTFS Staticを用いた運行分析基盤の初期整備を行った。rawデータを保持したまま、正規化・重複排除・運行カレンダー適用を独立した分析データ層として管理する。

## 2. 開発環境

- WSL2 Linux / VSCode
- Python 3.14.4（uv管理）
- uv 0.11.18
- Polars 2.2.0
- PyArrow 26.0.1
- DuckDB 2.0.1
- pytest 9.2.0 / Ruff 0.17.6

## 3. データ構成

```text
data/
├── raw/
│   ├── static_gtfs/             # GTFS Static ZIP（原本）
│   └── ...                      # GTFS-RT由来のraw Parquet
├── metadata/
│   └── static_assignment.csv   # RT日付と採用Static版の対応
└── analytics/
    ├── normalized/             # Staticとの対応付け・型/時刻の正規化
    ├── deduplicated/            # 完全一致レコードの集約
    └── calendar_enriched/       # GTFS運行カレンダー適用後（今回追加）
```

raw、normalized、deduplicatedは上書きしない。新しい処理結果は別ディレクトリへ出力する。

## 4. これまでの調査・実装

### 4.1 GTFS-RTデータ

対象期間：2026-10-28〜2026-12-02、36日分。

- Trip Updates：36パーティション、16,767,365行
- Vehicle Positions：36パーティション、1,022,272行
- 合計：72パーティション、17,789,637行
- 全72ファイルを読み込み確認
- 2026-12-02は他の日より行数が少なく、収集途中の可能性があるため、完全な1日分とは断定しない

### 4.2 GTFS Static

複数時点のStatic ZIPを調査し、routes / trips / stop_times / stops / calendar / calendar_dates等を確認した。

- 各スナップショットで主要IDの重複と参照切れを検査
- Staticのshapes.txtは0行であり、路線形状データとして利用できない
- RTとStaticの対応関係は日付によって異なるため、RT日付ごとのStatic採用表を作成

### 4.3 RTとStaticの対応上の注意

- 多くの日付では採用Staticとのtrip_id / stop_id対応が良好
- 2026-11-30は同日Staticより2026-12-01 Staticのtrip_id対応が良好だったため、11/30の割当を12/1 Staticとした
- 2026-10-28〜10-30はtrip_idで便を対応付けられる一方、RT route_idとStatic trips.route_idの不一致が多い。route_idを一律補正せず、RT側とStatic側を別カラムとして保持する
- 2026-10-30にはStaticに存在しないtrip_idが3件あり、欠損として保持する
- `data/metadata/static_assignment.csv` の割当は現時点ではprovisional

### 4.4 正規化

`scripts/build_normalized.py` により、全72パーティションを `data/analytics/normalized/` に生成した。

- Trip Updates：入力16,767,365行、出力16,767,365行
- Vehicle Positions：入力1,022,272行、出力1,022,272行
- 全72パーティションを確認
- RT timestamp系の日時をAsia/Tokyoへ正規化
- Trip Updatesはtrip_id + stop_sequenceでstop_timesと対応付け
- Vehicle Positionsはstop_idでstopsと対応付け
- 元のRT route_idとStatic route_idは区別して保持

### 4.5 重複監査・重複排除

重複判定は `file_name` を除く全カラムが一致するレコードとした。重複レコードの元ファイル情報は `source_file_names` として保持し、`source_file_count` / `source_record_count` も記録する。

事前監査では全72パーティションについて、同一ファイル内の重複は0件で、重複はファイル間に存在することを確認した。

| データセット | 入力行数 | 重複排除後 | 集約された余剰行 |
|---|---:|---:|---:|
| Trip Updates | 16,767,365 | 15,238,212 | 1,529,153 |
| Vehicle Positions | 1,022,272 | 927,514 | 94,758 |
| **合計** | **17,789,637** | **16,165,726** | **1,623,911** |

全36日×2データセットの72パーティションを生成済み。出力Parquetを直接検査し、以下を確認した。

- 出力行数：Trip Updates 15,238,212 / Vehicle Positions 927,514
- `source_record_count` 合計が各データセットの元行数と一致
- `source_file_count` と `source_file_names` の要素数不一致：0件

## 5. 今回追加する運行カレンダー適用

`scripts/build_calendar_enriched.py` はdeduplicatedデータを入力に、`static_assignment.csv` で指定されたStatic ZIPの `trips.txt` / `calendar.txt` / `calendar_dates.txt` を用いて運行日判定を付与する。

出力先：

```text
data/analytics/calendar_enriched/{dataset}/date=YYYY-MM-DD/data.parquet
reports/calendar_enriched_quality_summary.csv
```

追加カラム：

- `service_date`：GTFS-RT `start_date` を優先し、欠損/不正時はRTパーティション日付を使用
- `service_calendar_active`：運行対象ならtrue、運行対象外ならfalse、判定不能ならnull
- `service_calendar_source`：判定根拠（例外追加、例外削除、曜日カレンダー、判定不能理由）

判定順序：

1. `calendar_dates.txt` のexception_type=1を運行日にする
2. exception_type=2を運休にする
3. 例外がなければcalendar.txtの有効期間と曜日設定を使う
4. service_id / 日付 / カレンダー定義が不足する場合はunknown（null）とする

この判定は「GTFS Static上で運行予定だったか」を表すものであり、実際に車両が運行したことを意味しない。

## 6. 実行手順

```bash
# カレンダー適用（全36日・2データセット）
uv run python scripts/build_calendar_enriched.py

# 出力パーティション数（期待値72）
find data/analytics/calendar_enriched -name data.parquet | wc -l

# 既存出力を作り直す場合
uv run python scripts/build_calendar_enriched.py --force
```

個別実行例：

```bash
uv run python scripts/build_calendar_enriched.py --date 2026-11-21
uv run python scripts/build_calendar_enriched.py --dataset trip_updates
```

## 7. 実行後に確認すること

- 72パーティションが存在する
- 各パーティションで `input_rows == output_rows`
- active + inactive + unknown が出力行数と一致する
- 11/30は12/1 Static、10/28〜10/30は10/28 Staticが使用されている
- unknownが発生した場合は、service_id / service_date / Static calendarの範囲を調査する。unknownをinactiveに置き換えない

## 8. 既知の制約・次の課題

- Staticのshapes.txtが空のため、路線形状は別途対応が必要
- 10/28〜10/30のRT route_idとStatic route_idの不一致は未補正
- `has_trip_id` は元RT trip_idの非NULLを示す列であり、Staticへの結合成功を意味しない。結合成否は `static_trip_matched` を参照する
- `static_trip_matched` の定義（static_service_id由来）は今後、明示的なStatic trip key存在判定に統一する余地がある
- 12/2のデータは収集途中の可能性がある
- 今回のカレンダー判定はStaticの運行予定を表し、遅延・運休・実運行の判定ではない

次の実装候補：

1. カレンダー適用結果の品質確認と未知service_idの原因分析
2. `static_trip_matched` 等の品質フラグの意味を明確化
3. stop_timesとTrip Updatesから予定時刻・実績時刻の分析テーブルを作成
4. Vehicle Positionsから車両位置・速度の時系列テーブルを作成
5. Flutter向けにDuckDBまたはParquetベースの集計API/エクスポート仕様を設計

## 9. Git commit案

カレンダー適用を実行・検証した後、次のようにコミットする。

```bash
git status --short
git add scripts/ reports/ data/metadata/static_assignment.csv README.md pyproject.toml uv.lock
git commit -m "建立 GTFS-RT analytics data pipeline"
```

`data/raw/` や生成済みParquetをGit管理するかどうかは、`.gitignore` とリポジトリ容量方針を確認して決める。通常、巨大なraw/processed ParquetはGitに含めず、スクリプト・設定・レポート・ドキュメントをコミットする。
