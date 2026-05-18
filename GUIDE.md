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

Default validation settings:

- ranker：`models/v5_stage1_ranker_1000_current.pt`
- price model：`models/v5_price_range.pt`
- split：`test`
- `top_k=5`
- `min_score=1.8`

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
