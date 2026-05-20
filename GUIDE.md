# Guide

本文件只保留目前 V5 可執行流程。平台內部網址與帳密請放在本機 `.env`，不要提交 Git。

## Environment

```powershell
conda activate stock
pip install -r requirements.txt
copy .env.example .env
```

`.env` 需要：

```env
STOCK_TRADING_API_BASE_URL=
STOCK_PLATFORM_LOGIN_URL=
STOCK_PLATFORM_ORIGIN=
STOCK_API_ACCOUNT=
STOCK_API_PASSWORD=
```

## Stock Pool

目前主股票池：

```text
Taiwan_Stock_Universe_1000.md
```

平台對齊來源：

```text
stock_api/stock_symbol_map.json
```

外部行情資料可以來自 Yahoo Finance，但是否能下單以平台 symbol map 為準。

## Rebuild Dataset

```powershell
python src/yahoo_history_collector.py ^
  --stock-file Taiwan_Stock_Universe_1000.md ^
  --start-date 2024-11-01 ^
  --end-date 2026-05-13 ^
  --output-dir data/raw_yahoo_1000
```

```powershell
python src/feature_engineer_v4.py ^
  --raw-dir data/raw_yahoo_1000 ^
  --processed-dir data/processed_yahoo_v4_1000
```

`feature_engineer_v4.py` 是目前 19-feature schema 的相容檔名，V5 仍使用這個 feature schema。

V5.4 market-regime feature dataset:

```powershell
python src/feature_engineer_v4.py ^
  --raw-dir data/raw_yahoo_1000 ^
  --processed-dir data/processed_yahoo_v54_1000 ^
  --feature-version v54
```

## Train

Stage 1 ranker:

```powershell
python src/train_ranker.py ^
  --processed-dir data/processed_yahoo_v4_1000 ^
  --feature-version v4 ^
  --target-mode future_return ^
  --window-mode current_day ^
  --model-path models/v5_stage1_ranker_1000_current.pt ^
  --history-path models/v5_stage1_ranker_1000_current_history.json ^
  --summary-output reports/v5_stage1_ranker_1000_current_summary.json ^
  --predictions-output reports/v5_stage1_ranker_1000_current_test_predictions.csv
```

V5.2 risk-adjusted Stage 1 experiment:

```powershell
python src/train_ranker.py ^
  --processed-dir data/processed_yahoo_v4_1000 ^
  --feature-version v4 ^
  --target-mode relative_risk_adjusted ^
  --target-cost-rate 0.00585 ^
  --downside-penalty 0.5 ^
  --window-mode current_day ^
  --model-path models/v5_stage1_ranker_1000_risk_current.pt ^
  --history-path models/v5_stage1_ranker_1000_risk_current_history.json ^
  --summary-output reports/v5_stage1_ranker_1000_risk_current_summary.json ^
  --predictions-output reports/v5_stage1_ranker_1000_risk_current_test_predictions.csv
```

V5.4 market-regime Stage 1 experiment:

```powershell
python src/train_ranker.py ^
  --processed-dir data/processed_yahoo_v54_1000 ^
  --feature-version v54 ^
  --target-mode relative_risk_adjusted ^
  --target-cost-rate 0.00585 ^
  --downside-penalty 0.5 ^
  --window-mode current_day ^
  --model-path models/v5_stage1_ranker_1000_v54_risk_current.pt ^
  --history-path models/v5_stage1_ranker_1000_v54_risk_current_history.json ^
  --summary-output reports/v5_stage1_ranker_1000_v54_risk_current_summary.json ^
  --predictions-output reports/v5_stage1_ranker_1000_v54_risk_current_test_predictions.csv
```

Stage 2 next-day high/low:

```powershell
python src/train_price_range.py ^
  --processed-dir data/processed_yahoo_v4_1000 ^
  --feature-version v4 ^
  --model-path models/v5_price_range.pt ^
  --history-path models/v5_price_range_history.json ^
  --summary-output reports/v5_price_range_summary.json ^
  --predictions-output reports/v5_price_range_test_predictions.csv
```

## Validate

```powershell
python src/backtest_v5_two_stage.py
```

Walk-forward window validation:

```powershell
python src/walk_forward_v5.py
```

V5 score threshold sweep:

```powershell
python src/sweep_v5_thresholds.py ^
  --signals-csv reports/backtest_v5_two_stage_test_v52_risk_nothreshold_signals.csv ^
  --thresholds=-999,1.2,1.4,1.6,1.8,2.0,2.2,2.4,2.6,2.8,3.0 ^
  --min-trades-for-best 10 ^
  --output-prefix v5_v52_risk_min_score_sweep_clean
```

V5.3 Stage 2 calibrated research candidate:

```powershell
python src/backtest_v5_two_stage.py ^
  --ranker-model-path models\v5_stage1_ranker_1000_risk_current.pt ^
  --price-model-path models\v5_price_range.pt ^
  --processed-dir data\processed_yahoo_v4_1000 ^
  --price-processed-dir data\processed_yahoo_v4_1000 ^
  --split test ^
  --top-k 5 ^
  --max-positions 5 ^
  --rebalance-every 5 ^
  --min-score 2.4 ^
  --stage2-calibration-split val ^
  --stage2-calibration-strength 1.5 ^
  --output-prefix backtest_v5_two_stage_test_v53_risk_min24_calibrated_s15
```

V5.5 gated research candidate:

```powershell
python src/backtest_v5_two_stage.py ^
  --ranker-model-path models\v5_stage1_ranker_1000_v54_risk_current.pt ^
  --price-model-path models\v5_price_range.pt ^
  --processed-dir data\processed_yahoo_v54_1000 ^
  --price-processed-dir data\processed_yahoo_v54_1000 ^
  --split test ^
  --top-k 5 ^
  --max-positions 5 ^
  --rebalance-every 5 ^
  --min-score 3.2 ^
  --stage2-calibration-split val ^
  --stage2-calibration-strength 1.5 ^
  --min-volume-percentile 0.3 ^
  --max-entry-vol20 0.04 ^
  --output-prefix backtest_v5_two_stage_test_v55_v54_min32_volpct03_maxvol004
```

Default validation settings:

- ranker：`models/v5_stage1_ranker_1000_current.pt`
- price model：`models/v5_price_range.pt`
- split：`test`
- `top_k=5`
- `min_score=1.8`

V5.3 目前較佳的 research candidate 是 `models/v5_stage1_ranker_1000_risk_current.pt`、`min_score=2.4`、`--stage2-calibration-split val`、`--stage2-calibration-strength 1.5`。它改善虧損與回撤，但 positive walk-forward windows 仍為 `1 / 3`，因此仍未達正式送單門檻。

V5.5 目前最佳 research candidate 是 `models/v5_stage1_ranker_1000_v54_risk_current.pt`、`min_score=3.2`、`--stage2-calibration-strength 1.5`、`--min-volume-percentile 0.3`、`--max-entry-vol20 0.04`。它讓 test / walk-forward PnL 轉正，但 Stage 1 Top-K excess 仍為負，因此仍未達正式送單門檻。

## Inference

```powershell
python src/v5_two_stage.py
```

Output:

- `reports/v5_two_stage_1000_latest.csv`
- `reports/v5_two_stage_1000_latest_summary.json`

## Trading

Dry-run only:

```powershell
python src/auto_trade.py
```

Real API orders:

```powershell
python src/auto_trade.py --execute
```

目前模型尚未通過正式送單門檻，建議只使用 dry-run。
