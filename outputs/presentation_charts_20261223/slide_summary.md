# KyotoBusInt 最終発表グラフ集計サマリー

## データ・分割の確認

- 全体データ: 304,407件
- 全体期間: 2026-10-28 〜 2026-12-18
- 学習期間: 2026-10-28 〜 2026-12-07
- 学習件数: 236,115件（77.6%）
- テスト期間: 2026-12-08 〜 2026-12-18
- テスト件数: 68,292件（22.4%）
- 学習日数: 41日
- テスト日数: 11日
- 全期間の暦日数: 52日（平日38日・土日14日）
- file_date と start_date が異なる行: 6,982件

## 学習・テスト期間の遅延分布

| 指標 | 学習 | テスト |
|---|---:|---:|
| 平均 | 3.95分 | 2.88分 |
| 中央値 | 1.98分 | 1.68分 |
| 90%点 | 11.80分 | 8.18分 |
| IQR | 5.50分 | 4.05分 |

## Baselineの定義と誤差の符号

- Baseline: historical_median_baseline。学習データ内で BASELINE_GROUPS の順に中央値を計算する階層的中央値Baseline。グループキー: [['route_id', 'stop_id', 'event_type', 'weekday', 'hour'], ['route_id', 'event_type', 'weekday', 'hour'], ['event_type', 'weekday', 'hour'], ['event_type']]
- `mean_error_seconds` の符号定義: 予測値 − 実測値。
- 正の誤差は実際より遅延を大きく予測（過大評価）。
- 負の誤差は実際より遅延を小さく予測（過小評価）。
- LightGBM平均誤差: +22.54秒。
- Baseline平均誤差: +26.44秒。

## モデル評価

| 指標 | Baseline | LightGBM |
|---|---:|---:|
| MAE | 147.70秒 | 127.32秒 |
| RMSE | 255.79秒 | 199.81秒 |
| 5分以内 | 85.8% | 89.3% |
| 10分以内 | 96.0% | 98.4% |

## 路線別の停留所順序グラフ

選定条件: `event_type == 'arrival'`。route_id の到着レコード件数上位2路線。

- Route1: route_id=10067, arrival件数=18,700, static_route_id=['10068', '10067'], 路線名=６３（四条河原町～苔寺・すず虫寺） / ６５（四条河原町～有栖川）
- Route2: route_id=10059, arrival件数=13,748, static_route_id=['10060', '10059'], 路線名=４１（四条河原町～岩倉村松） / ４３（四条河原町→岩倉村松）

## 未知カテゴリ・未知値

学習期間に存在せず、テスト期間にのみ出現した値を特徴量ごとに集計。

| 特徴量 | 未知値のテスト件数 | テスト全体に占める割合 | 未知値種類数 |
|---|---:|---:|---:|
| route_id | 0 | 0.0% | 0 |
| static_route_id | 0 | 0.0% | 0 |
| stop_id | 12 | 0.0% | 4 |
| event_type | 0 | 0.0% | 0 |
| stop_sequence_int | 0 | 0.0% | 0 |
| weekday | 0 | 0.0% | 0 |
| hour | 0 | 0.0% | 0 |
| minute | 0 | 0.0% | 0 |
| month | 0 | 0.0% | 0 |
| is_weekend | 0 | 0.0% | 0 |

## 14枚のグラフ：事実と発表メッセージ案

| ファイル名 | 読み取れる事実・発表メッセージ案 |
|---|---|
| 01_delay_distribution.png | 平均 3.7分に対して中央値は 1.9分。遅延の分布には裾があり、平均だけでは余裕時間を決めにくい。 |
| 02_delay_by_hour_trend.png | 平日・土日で時間帯別の中央値とIQRが異なる。時間帯に応じたバッファ設定が必要。 |
| 03_heatmap_weekday_hour_p90.png | 曜日・時間帯によって90%点が異なる。遅延の大きい時間帯を把握できる。 |
| 04_heatmap_weekday_hour_iqr.png | IQRの大きい時間帯は遅延のばらつきが大きい。平均値だけではリスクを捉えきれない。 |
| 05_daily_trend_and_split.png | 日別の平均・中央値・90%点は変化する。学習期間とテスト期間を時系列で分離して評価した。 |
| 06_stop_sequence_fan_route1.png | route_id=10067 の到着遅延を停留所順序別に比較できる。 |
| 07_stop_sequence_fan_route2.png | route_id=10059 の到着遅延を同じ縦軸で比較できる。 |
| 08_model_comparison_error.png | MAE・RMSEをBaselineと比較し、LightGBMの誤差低減を確認できる。 |
| 09_model_comparison_accuracy.png | 5分以内・10分以内の割合をBaselineと比較できる。 |
| 10_feature_importance_gain.png | モデルがどの特徴量を予測に利用したか、Gain重要度で比較できる。重要度は因果関係を意味しない。 |
| 11_error_actual_vs_pred.png | 実測値と予測値の一致度・偏りを確認できる。 |
| 12_error_histogram.png | 予測−実測の平均誤差は +0.38分、中央値は +0.39分。 |
| 13_error_mae_by_hour.png | 時間帯別のMAEを平日・土日で比較し、予測が難しい時間帯を確認できる。 |
| 14_error_mae_by_delay_band.png | 実測遅延帯別にMAEと平均誤差を比較し、大幅遅延時の弱点を確認できる。 |

## 重要な解釈上の注意

- `is_weekend` は土日判定であり、祝日判定ではない。
- このデータには天候特徴量が確認されていないため、天候別の分析は行っていない。
- 路線06・07は arrival レコードの route_id で選定し、路線名は static_route_id を介してGTFS routes.txtと照合した。
- `route_id` と `static_route_id` は別のIDであり、同一視していない。
- 特徴量重要度はモデル内部の寄与指標であり、遅延の原因を示すものではない。
- GPS位置や道路形状を使った地図分析は今回の14枚には含めていない。

## ONNX検証

- 検証成功: True
- 検証行数: 2000
- 最大予測差: 0.00010375337319601385秒

## 追加出力

- `feature_importance_gain_split.csv`: 10特徴量単位のGain / Split重要度
- `unknown_test_categories.csv`: 未知カテゴリ・未知値の詳細