# Project Progress

最後更新：2026-05-18

目前公開上傳內容已整理為 **V5 two-stage 可執行版本**。舊 V4 部署文件已移除；程式預設模型也改為 V5 current candidate。

## Current Executable State

| Area | Status | Notes |
|---|---|---|
| 股票池 | 完成 | 1000 檔，對齊虛擬台股平台 symbol map |
| 資料蒐集 | 完成 | `data/raw_yahoo_1000`，不進 Git |
| 特徵工程 | 完成 | 19-feature pipeline，輸出 `data/processed_yahoo_v4_1000`，不進 Git |
| Stage 1 | 可執行 | `models/v5_stage1_ranker_1000_current.pt` |
| Stage 2 | 可執行 | `models/v5_price_range.pt` |
| V5 回測 | 可執行 | `src/backtest_v5_two_stage.py` |
| 自動交易 | dry-run 可執行 | `src/auto_trade.py` 預設不送單 |
| 真實送單 | 暫不建議 | 必須人工加 `--execute` |

## Current Strategy

V5 分成兩階段：

1. Stage 1 ranker：根據近期技術特徵，對 1000 檔股票做未來報酬排序並選出 Top-K。
2. Stage 2 price-range model：對 Stage 1 選出的股票預測下一交易日 low/high。
3. Backtest：模擬預測限價是否成交，並以隔日收盤價 mark-to-market。
4. Auto-trade：預設 dry-run，只產生交易計畫與 JSON log。

目前預設保守參數：

- `top_k=5`
- `min_score=1.8`
- `max_stale_days=0`
- Stage 1 model：`models/v5_stage1_ranker_1000_current.pt`
- Stage 2 model：`models/v5_price_range.pt`

## Latest Results

| Experiment | Result | Decision |
|---|---:|---|
| Original 1000-stock Stage 1 | Test Top-5 excess `-1.05%` | 不採用 |
| Current-day Stage 1 | Test Top-5 excess `+0.18%` | 目前 candidate |
| Current-day + liquidity filters | Test Top-5 excess `-0.89%` | 不採用 |
| V5 limit-fill test, no threshold | Return `-2.99%` | 不送單 |
| V5 limit-fill test, `min_score=1.8` | Return `-2.00%` | dry-run only |

結論：V5 架構已完成且可衡量，但完整交易績效仍未達正式送單門檻。下一輪應集中改善 Stage 1 泛化能力與 Stage 2 high/low 校準。

## Upload Cleanup

已完成：

- `.gitignore` 已阻擋 `.env`、`data/`、`models/`、`reports/`、`archive/`、local agent metadata。
- 平台內部網址已移出程式與公開文件，改由 `.env` 設定。
- `main.py` 已改為安全狀態入口，不再直接呼叫 Buy/Sell API。
- `src/v5_two_stage.py`、`src/backtest_v5_two_stage.py`、`src/auto_trade.py` 預設改為 V5 current candidate。
- 舊版封版文件已刪除。
- README / experiment log 已整理為 V5 目前可執行流程。

保留相容名稱：

- `src/feature_engineer_v4.py`
- `data/processed_yahoo_v4_1000`
- `--feature-version v4`

上述名稱是目前 checkpoint 使用的 19-feature schema 相容介面，不代表舊 V4 策略仍是主線。若未來重訓並統一 checkpoint metadata，可再改名為 V5 feature schema。

## Commands

V5 latest inference:

```powershell
python src/v5_two_stage.py
```

V5 backtest:

```powershell
python src/backtest_v5_two_stage.py
```

Auto-trade dry-run:

```powershell
python src/auto_trade.py
```

正式送單：

```powershell
python src/auto_trade.py --execute
```

目前不建議正式送單；請先完成下一輪模型改善與 walk-forward validation。
