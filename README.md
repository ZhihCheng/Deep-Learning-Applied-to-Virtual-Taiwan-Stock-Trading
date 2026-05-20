# Deep Learning Applied to Virtual Taiwan Stock Trading

目前上傳版本整理為 **V5 two-stage 策略**：先用 1000 檔股票池 ranker 選股，再用 Stage 2 模型預測下一交易日 high/low，作為限價單參考。

狀態：可訓練、可推論、可回測、可 dry-run 自動交易；實際送單仍需人工確認後加上 `--execute`。

## Current Strategy

| Stage | Model | Purpose |
|---|---|---|
| Stage 1 | `models/v5_stage1_ranker_1000_current.pt` | 從 1000 檔股票池排序並挑選 Top-K |
| Stage 1 V5.2 | `models/v5_stage1_ranker_1000_risk_current.pt` | 實驗用 risk-adjusted label ranker |
| Stage 1 V5.4 | `models/v5_stage1_ranker_1000_v54_risk_current.pt` | 實驗用 market-regime ranker |
| Stage 2 | `models/v5_price_range.pt` | 預測候選股下一交易日 `low/high` |
| Stage 2 V5.3 | validation bias calibration | 實驗用 low/high 校正，可降低限價回測虧損與回撤 |
| V5.5 Gate | volume/volatility gate | 實驗用交易品質過濾 |
| Backtest | `src/backtest_v5_two_stage.py` | 模擬 Stage 2 限價單是否成交 |
| Threshold Sweep | `src/sweep_v5_thresholds.py` | 掃描 ranker score 門檻 |
| Trading | `src/auto_trade.py` | 預設 dry-run，只有 `--execute` 會送單 |

目前保守設定：

- `top_k=5`
- `min_score=1.8`
- Stage 1 current checkpoint：可執行預設，但最新 recheck 仍不建議送單
- V5.2 risk checkpoint：降低回撤但仍為負報酬，暫不替換預設
- V5.3 research candidate：risk ranker `min_score=2.4` + Stage 2 calibration `strength=1.5`，仍只建議回測 / dry-run
- V5.5 research candidate：v54 ranker `min_score=3.2` + Stage 2 calibration `strength=1.5` + `min_volume_percentile=0.3` + `max_entry_vol20=0.04`，仍只建議回測 / dry-run

## Upload Policy

會上傳：

- `src/`
- `stock_api/`
- `README.md`
- `PROGRESS.md`
- `MODEL_EXPERIMENTS.md`
- `V5_TWO_STAGE.md`
- `V5_IMPROVEMENT_PLAN.md`
- `DATASET_EXPANSION.md`
- `Taiwan_Stock_Universe_1000.md`
- `requirements.txt`

不會上傳：

- `.env`
- `data/`
- `models/`
- `reports/`
- `archive/`
- `.agents/`
- checkpoints、CSV、parquet、log、local config

虛擬交易平台網址與帳密只放在本機 `.env`，不寫入版本庫。

## Setup

```powershell
conda create -n stock python=3.11
conda activate stock
pip install -r requirements.txt
copy .env.example .env
```

在 `.env` 填入本機平台資訊：

```env
STOCK_TRADING_API_BASE_URL=
STOCK_PLATFORM_LOGIN_URL=
STOCK_PLATFORM_ORIGIN=
STOCK_API_ACCOUNT=
STOCK_API_PASSWORD=
```

## Data And Training

資料與模型不進 Git。若從乾淨環境重建，依序執行：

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

`feature_engineer_v4.py` 與 `processed_yahoo_v4_1000` 是目前 checkpoint 相容的 19-feature pipeline 名稱，不代表舊 V4 策略仍是主線。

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

```powershell
python src/train_price_range.py ^
  --processed-dir data/processed_yahoo_v4_1000 ^
  --feature-version v4 ^
  --model-path models/v5_price_range.pt ^
  --history-path models/v5_price_range_history.json ^
  --summary-output reports/v5_price_range_summary.json ^
  --predictions-output reports/v5_price_range_test_predictions.csv
```

## Improvement Plan

後續 V5 改良會依 [V5_IMPROVEMENT_PLAN.md](<Progress file organization/V5_IMPROVEMENT_PLAN.md>) 執行。V5.1 walk-forward、V5.2 risk-adjusted label、V5.3 Stage 2 calibration、V5.4 market-regime features、V5.5 trade gating 第一版已完成；下一步優先改善 Stage 1 Top-K excess 與 full walk-forward retraining。

## Run

V5 latest inference:

```powershell
python src/v5_two_stage.py
```

V5 limit-fill backtest:

```powershell
python src/backtest_v5_two_stage.py
```

V5 walk-forward window validation:

```powershell
python src/walk_forward_v5.py
```

V5 min-score threshold sweep:

```powershell
python src/sweep_v5_thresholds.py
```

V5.3 calibrated research candidate:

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

Auto-trade dry-run:

```powershell
python src/auto_trade.py
```

正式送單必須明確加上：

```powershell
python src/auto_trade.py --execute
```

目前建議只使用 dry-run 與回測結果做下一輪模型改善。
