# 実装パッチ：日別GTFS-RT正規化ETL

## 収録ファイル

- `reports/PROJECT_PROGRESS.md` — これまでの作業・データ監査・設計判断の記録
- `scripts/build_normalized.py` — ETL実行CLI
- `src/kyoto_bus/transformations/normalize.py` — StaticロードとRT結合処理
- `src/kyoto_bus/validation/quality.py` — 品質集計ヘルパー

## 適用方法

プロジェクトルート `~/univ/kyoto-busInt` でZIPを展開し、同名のファイルを配置してください。既存のrawデータ、Static ZIP、`static_assignment.csv`は変更しません。

## 実行前の注意

`data/metadata/static_assignment.csv`の10/28〜10/30の`static_date`が、10/22または10/28になっていることを確認してください。10/31では当該期間のサービスカレンダーをカバーしません。11/30は12/1 Staticを割り当てる暫定方針です。

## 実行

まず1日・1データセットだけ試します。

```bash
uv run python scripts/build_normalized.py --date 2026-10-28 --dataset trip_updates
```

問題なければ全期間を処理します。

```bash
uv run python scripts/build_normalized.py
```

既存出力を再生成する場合のみ`--force`を付けます。

```bash
uv run python scripts/build_normalized.py --date 2026-10-28 --force
```

## 出力先

```text
data/analytics/normalized/
  trip_updates/date=YYYY-MM-DD/data.parquet
  vehicle_positions/date=YYYY-MM-DD/data.parquet
reports/normalized_quality_summary.csv
```

## 初期3日間のroute_idの扱い

RTの`route_id`は原値のまま保持し、Static `trips.txt`由来の値は`static_route_id`として別列に保持します。`trip_id`で便情報を結合します。RT route_idを一律に+1する処理は実装していません。Static trip未対応レコードは削除せず、Static由来列をNULLで残します。

## 実装上の制約・次の改善点

- この初版はStatic `calendar` / `calendar_dates`を読み込んでサービス有効性を付与する処理をまだ含みません。監査済みのカレンダー検証結果は別レポートとして保持します。
- 既存出力がある日付はデフォルトでスキップします。品質レポートも今回処理したパーティションを追加・更新します。
- 初回は少量の日付で実行し、Polarsの型・join動作・行数を確認してから全期間に展開してください。
