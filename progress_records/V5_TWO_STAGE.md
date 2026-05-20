# V5 Two-Stage Strategy

> Date: 2026-05-15  
> Goal: maintain the current executable workflow for stock selection and next-day price-range prediction.

## Design

V5 separates the strategy into two models:

| Stage | Role | Output |
|------|------|--------|
| Stage 1 | Select stocks from recent 20-day features | Top-K stock list and ranker score |
| Stage 2 | Predict next trading day's price range for selected stocks | `pred_next_low`, `pred_next_high` |

The Stage 2 target is relative to current close:

- `next_low_return = next_day_low / current_close - 1`
- `next_high_return = next_day_high / current_close - 1`

The auto-trading script then converts the predicted range into legal Taiwan tick prices:

- BUY limit uses predicted next-day low, rounded down.
- SELL limit uses predicted next-day high, rounded up.

## Added Files

| File | Purpose |
|------|---------|
| `src/train_price_range.py` | Train V5 Stage 2 next-day high/low regressor |
| `src/predict_price_range.py` | Predict latest next-day high/low for selected codes |
| `src/v5_two_stage.py` | Run Stage 1 ranking + Stage 2 price prediction together |
| `src/backtest_v5_two_stage.py` | Backtest Stage 1 Top-K plus Stage 2 predicted limit-order fills |

Updated files:

- `src/auto_trade.py`: added optional `--price-model-path` V5 Stage 2 pricing.
- `src/train_price_range.py`: historical Stage 2 metadata now includes `true_next_close` for equity marking.
- `src/train_ranker.py`: ranker data loader now skips stocks without scaler-fit split, supports `--window-mode current_day`, and supports liquidity filters via `--min-capacity` / `--min-vol-ma20`.
- `src/rank_latest.py`: latest inference honors ranker checkpoint sample filters.
- `src/backtest_ranker.py`: ranker backtest honors checkpoint `window_mode` and sample filters.

## Training Commands

Stage 1 ranker on the 1000-stock 19-feature set:

```powershell
python src\train_ranker.py ^
  --processed-dir data\processed_yahoo_v4_1000 ^
  --feature-version v4 ^
  --model-path models\v5_stage1_ranker_1000_current.pt ^
  --history-path models\v5_stage1_ranker_1000_current_history.json ^
  --summary-output reports\v5_stage1_ranker_1000_current_summary.json ^
  --predictions-output reports\v5_stage1_ranker_1000_current_test_predictions.csv ^
  --epochs 12 ^
  --patience 4 ^
  --top-k 5 ^
  --target-mode future_return ^
  --window-mode current_day
```

Stage 2 next-day high/low model:

```powershell
python src\train_price_range.py ^
  --processed-dir data\processed_yahoo_v4_1000 ^
  --feature-version v4 ^
  --epochs 8 ^
  --patience 3 ^
  --batch-size 2048 ^
  --model-path models\v5_price_range.pt ^
  --history-path models\v5_price_range_history.json ^
  --summary-output reports\v5_price_range_summary.json ^
  --predictions-output reports\v5_price_range_test_predictions.csv
```

## Initial Results

Stage 1 ranker:

| Split | Top-5 Return | Universe Return | Excess Return | Hit Rate |
|------|--------------|-----------------|---------------|----------|
| Val | 1.40% | 0.41% | +0.98% | 47.3% |
| Test | -0.22% | 0.82% | -1.05% | 47.7% |

Stage 1 note: the initial 1000-stock ranker is executable, but not yet tradable. Test excess return is negative, so V5 needs a stronger Stage 1 before live execution.

Stage 2 price-range model:

| Split | Low MAE | High MAE | Range MAE | Buy Fill Rate | Sell Fill Rate |
|------|---------|----------|-----------|---------------|----------------|
| Val | 1.47% | 1.59% | 1.53% | 81.0% | 74.4% |
| Test | 1.92% | 2.09% | 2.00% | 79.6% | 75.3% |

Stage 2 note: the model tends to predict low too high and high too low on test (`low_bias_pct` +1.43%, `high_bias_pct` -1.64%). That makes predicted limits fairly fillable, but the price-range model still needs calibration before using it as an aggressive order-price engine.

## V5 Backtest And Stage 1 Improvement

The V5-specific backtest simulates the actual two-stage order logic:

- Stage 1 ranks the universe each signal day.
- Stage 2 predicts next-day low/high for the ranked stocks.
- BUY limit fills when realized next-day low is below or equal to the predicted buy limit.
- SELL limit fills when realized next-day high is above or equal to the predicted sell limit.
- Portfolio is marked with realized next-day close.

Backtest command:

```powershell
python src\backtest_v5_two_stage.py ^
  --ranker-model-path models\v5_stage1_ranker_1000_current.pt ^
  --price-model-path models\v5_price_range.pt ^
  --processed-dir data\processed_yahoo_v4_1000 ^
  --price-processed-dir data\processed_yahoo_v4_1000 ^
  --split test ^
  --initial-cash 10000000 ^
  --top-k 5 ^
  --max-positions 5 ^
  --rebalance-every 5 ^
  --min-score 1.8 ^
  --output-prefix backtest_v5_two_stage_test_current_min18
```

Stage 1 improvement trials:

| Model | Change | Val Excess | Test Excess | V5 Test Return |
|------|--------|------------|-------------|----------------|
| `v5_stage1_ranker_1000.pt` | Original 1000-stock ranker | +0.98% | -1.05% | -3.00% |
| `v5_stage1_ranker_1000_rel_current.pt` | `relative_return` + `current_day` window | +1.54% | -1.80% | Not selected |
| `v5_stage1_ranker_1000_current.pt` | `future_return` + `current_day` window | +0.89% | +0.18% | -2.99% |
| `v5_stage1_ranker_1000_current_liquid.pt` | `current_day` + liquidity filters | +1.33% | -0.89% | Not selected |

The best Stage 1 generalization trial is `models/v5_stage1_ranker_1000_current.pt`: it turns test Top-5 excess from -1.05% to +0.18%. The V5 portfolio return is still negative because the edge is small after limit fills and costs.

Validation-based score filtering:

| Split | Min Score | Return | Max Drawdown | Buy Fill | Sell Fill |
|------|-----------|--------|--------------|----------|-----------|
| Val | None | +10.17% | -8.73% | 92.6% | 66.7% |
| Val | 1.8 | +13.37% | -8.53% | 92.9% | 72.4% |
| Test | None | -2.99% | -8.42% | 75.9% | 70.8% |
| Test | 1.8 | -2.00% | -7.49% | 75.0% | 72.7% |

Current V5 status: structurally complete and measurable, but still dry-run only. Stage 1 has improved from negative to slightly positive Top-5 excess on test, while full V5 limit-fill PnL remains negative.

## Latest V5 Inference

Command:

```powershell
python src\v5_two_stage.py ^
  --raw-dir data\raw_yahoo_1000 ^
  --processed-dir data\processed_yahoo_v4_1000 ^
  --price-processed-dir data\processed_yahoo_v4_1000 ^
  --ranker-model-path models\v5_stage1_ranker_1000_current.pt ^
  --price-model-path models\v5_price_range.pt ^
  --top-k 5 ^
  --min-score 1.8 ^
  --max-stale-days 0 ^
  --output reports\v5_two_stage_1000_latest.csv ^
  --summary-output reports\v5_two_stage_1000_latest_summary.json
```

Latest Top-5:

| Rank | Code | Close | Buy Limit | Sell Limit |
|------|------|-------|-----------|------------|
| 1 | 3379 | 34.95 | 35.05 | 35.15 |
| 2 | 2480 | 148.50 | 148.50 | 150.00 |
| 3 | 3219 | 86.80 | 86.70 | 87.40 |
| 4 | 3048 | 46.45 | 46.55 | 46.75 |
| 5 | 3059 | 38.90 | 38.95 | 39.20 |

## Auto-Trade Dry Run

Command:

```powershell
python src\auto_trade.py ^
  --model-path models\v5_stage1_ranker_1000_current.pt ^
  --raw-dir data\raw_yahoo_1000 ^
  --processed-dir data\processed_yahoo_v4_1000 ^
  --top-k 5 ^
  --min-score 1.8 ^
  --max-stale-days 0 ^
  --rebalance-budget 80000000 ^
  --price-model-path models\v5_price_range.pt ^
  --price-raw-dir data\raw_yahoo_1000 ^
  --price-processed-dir data\processed_yahoo_v4_1000 ^
  --log-output reports\auto_trade_v5_two_stage_dry_run.json
```

Dry-run result:

- Stage 1 ranking succeeded for 997 stocks; 3 stocks lacked scaler-fit split and were skipped.
- Stage 2 price prediction succeeded for all 10 required trade-plan stocks.
- Trade plan generated 5 SELL and 5 BUY orders.
- No real orders were sent.

## Current Auto-Trade Order Rules

As of 2026-05-18, `src/auto_trade.py` is aligned with the V5 two-stage order flow:

- `--auto-refresh` can update the 1000-stock Yahoo daily parquet set and recompute the 19-feature processed data before inference.
- Stage 1 selects the target Top-K universe from `models/v5_stage1_ranker_1000_current.pt`.
- Current holdings that are not in Top-K become SELL candidates; Top-K names not already held become BUY candidates.
- Stage 2 predicts `pred_next_low` / `pred_next_high` for all BUY/SELL candidates through `models/v5_price_range.pt`.
- BUY limit price uses `floor_price(pred_next_low)` first, then falls back to Yahoo latest low if Stage 2 is unavailable.
- SELL limit price uses `ceil_price(pred_next_high)` first, then falls back to Yahoo latest high if Stage 2 is unavailable.
- Buy sizing uses `min(rebalance_budget, available_balance + estimated_sell_proceeds)`, divided across new targets and capped by `max_position_value`.
- Default mode is dry-run. Real orders require `--execute`; execution sends all SELL orders before BUY orders.

Operational note: the CLI default for `--min-score` remains `1.25` for compatibility, but the current validation-selected command should explicitly pass `--min-score 1.8`.

## V5.2 Stage 1 Label Alignment

The first V5.2 improvement keeps the V5 structure unchanged but changes Stage 1's training label from raw future return to a risk-adjusted cross-sectional target.

Implementation:

- `src/train_ranker.py` now supports `after_cost`, `relative_after_cost`, `risk_adjusted_return`, and `relative_risk_adjusted`.
- `src/sweep_v5_thresholds.py` was added to select `min_score` for a specific ranker score scale.
- Backtest and walk-forward summaries now preserve ranker `target_config`.

First V5.2 candidate:

| Item | Value |
|---|---|
| Checkpoint | `models/v5_stage1_ranker_1000_risk_current.pt` |
| Target mode | `relative_risk_adjusted` |
| Target config | `target_cost_rate=0.00585`, `downside_penalty=0.5`, `volatility_penalty=0.0` |
| Selected tradeable threshold | `min_score=2.4` |

Latest comparison on the refreshed 1000-stock data:

| Setting | Test Return | Max Drawdown | WF Mean Return | WF Mean DD | Positive Windows |
|---|---:|---:|---:|---:|---:|
| Current ranker, `min_score=1.8` | -9.69% | -20.04% | -4.15% | -10.41% | 1 / 3 |
| V5.2 risk ranker, `min_score=2.4` | -5.16% | -7.23% | -1.29% | -2.25% | 1 / 3 |

Conclusion: V5.2 reduces drawdown and total loss, but it still does not produce positive walk-forward performance. It remains experimental and should not replace the auto-trade default yet.

## V5.3 Stage 2 Calibration

The first V5.3 improvement keeps the V5.2 risk ranker unchanged and calibrates Stage 2 predicted low/high returns before converting them to limit prices.

Implementation:

- `src/backtest_v5_two_stage.py` can estimate validation split Stage 2 bias and subtract it from predicted returns.
- `src/walk_forward_v5.py` and `src/sweep_v5_thresholds.py` now accept the same calibration arguments.
- Stage 2 prediction CSVs keep both raw and calibrated predictions.
- Summary JSON records `stage2_calibration` metadata and calibrated target-split metrics.

New CLI arguments:

- `--stage2-calibration-split train|val|test`
- `--stage2-low-bias-pct`
- `--stage2-high-bias-pct`
- `--stage2-calibration-strength`

First V5.3 candidate:

| Item | Value |
|---|---|
| Ranker | `models/v5_stage1_ranker_1000_risk_current.pt` |
| Price model | `models/v5_price_range.pt` |
| Min score | `2.4` |
| Calibration split | `val` |
| Validation low bias | `+0.3587%` |
| Validation high bias | `-0.7554%` |
| Selected strength | `1.5` |

Backtest comparison:

| Setting | Test Return | Max DD | Trades | Buy Fill | Sell Fill |
|---|---:|---:|---:|---:|---:|
| V5.2 risk, no Stage 2 calibration | -5.16% | -7.23% | 12 | 75.00% | 36.36% |
| V5.3 strength `1.0` | -2.99% | -5.54% | 10 | 62.50% | 30.00% |
| V5.3 strength `1.5` | -2.20% | -4.74% | 10 | 55.56% | 18.18% |
| V5.3 strength `2.0` | -1.84% | -4.52% | 8 | 36.36% | 25.00% |

Walk-forward comparison:

| Setting | WF Mean Return | WF Mean DD | Positive Windows |
|---|---:|---:|---:|
| V5.2 risk, `min_score=2.4` | -1.29% | -2.25% | 1 / 3 |
| V5.3 strength `1.0` | -0.43% | -1.75% | 1 / 3 |
| V5.3 strength `1.5` | -0.28% | -1.58% | 1 / 3 |

Conclusion: V5.3 Stage 2 calibration improves loss and drawdown, but it still does not increase positive walk-forward windows. `strength=1.5` is the current research candidate; `strength=2.0` is rejected for now because it only produced 8 trades.

## V5.4 Market Regime And V5.5 Gating

V5.4 adds market-regime inputs to the Stage 1 ranker while keeping the Stage 2 price model unchanged. Stage 2 can still load the same 19-feature checkpoint because it reads feature columns from the checkpoint metadata.

V5.4 feature columns added on top of V4:

- `market_ret5`, `market_ret20`, `market_vol20`
- `market_breadth5`, `market_breadth20`
- `rel_ret20`, `vol_ratio_pct`, `range_pct`
- `zero_volume_flag`, `stale_close_flag`

V5.4 candidate:

| Item | Value |
|---|---|
| Processed dir | `data/processed_yahoo_v54_1000` |
| Ranker | `models/v5_stage1_ranker_1000_v54_risk_current.pt` |
| Feature count | 29 |
| Target mode | `relative_risk_adjusted` |
| Selected min score | `3.2` |

V5.5 trade gates added to backtest / walk-forward / sweep:

- `--min-expected-edge-pct`
- `--min-predicted-range-pct`
- `--min-vol-ma20`
- `--min-volume-percentile`
- `--max-entry-vol20`
- `--min-market-breadth5`
- `--min-market-ret20`
- `--exclude-zero-volume`
- `--exclude-stale-close`

First V5.5 selected gate:

| Gate | Value |
|---|---:|
| `min_volume_percentile` | `0.3` |
| `max_entry_vol20` | `0.04` |

Comparison:

| Setting | Test Return | Test Max DD | Trades | WF Mean Return | WF Mean DD | Positive Windows |
|---|---:|---:|---:|---:|---:|---:|
| V5.3 risk + Stage 2 calibration | -2.20% | -4.74% | 10 | -0.28% | -1.58% | 1 / 3 |
| V5.4 no gate | +2.81% | -8.90% | 36 | +0.55% | -5.91% | 2 / 3 |
| V5.5 gated candidate | +6.72% | -4.30% | 30 | +1.25% | -2.58% | 2 / 3 |

Conclusion: V5.5 is the current best research candidate, but not a live-trading candidate yet. Stage 1 Top-K excess remains negative on test, so the apparent edge still depends heavily on limit-price execution and trade gating.

## Current Recommendation

V5 is now structurally implemented and executable, but should remain dry-run only.

Before enabling `--execute`, improve and validate Stage 1:

- keep `models/v5_stage1_ranker_1000_current.pt` as the executable Stage 1 default until a V5.2+ candidate turns walk-forward positive;
- use `models/v5_stage1_ranker_1000_v54_risk_current.pt` plus V5.5 gates only for research dry-runs;
- improve Stage 1 Top-K excess before changing the auto-trade default;
- keep using walk-forward validation before considering live `--execute`.

## 2026-05-18 Updates

### Auto-Refresh Data Pipeline

`auto_trade.py` now supports `--auto-refresh` to automatically update raw daily data and recompute features before inference. The cutoff date is determined by current Taipei time:

| Execution Time | Data Cutoff |
|---|---|
| Before 09:00 (pre-market) | Previous trading day |
| 09:00-15:59 (intraday) | Previous trading day |
| 16:00 or later (post-close) | Today |

Weekend dates are rolled back to the nearest Friday automatically.

Recommended daily command:

```powershell
python src\auto_trade.py ^
  --auto-refresh ^
  --model-path models\v5_stage1_ranker_1000_current.pt ^
  --price-model-path models\v5_price_range.pt ^
  --top-k 5 ^
  --min-score 1.8 ^
  --max-stale-days 0 ^
  --rebalance-budget 80000000
```

### tqdm Progress Bar for Data Download

`refresh_raw_data()` now displays a live progress bar when downloading 1000 stocks:

```
AutoRefresh 日線更新  42%|████▌  | 421/1000 [01:23<01:55, 5.01股/s] 代號=2330, 成功=418, 失敗=3
```

### New Documentation

Added `Progress file organization/AUTO_TRADE_GUIDE.md` with complete reference for all CLI parameters, order price rules, risk controls, tick size table, and daily operation commands.

## 2026-05-19 V5.6 Rank-Robust Stage 1

V5.6 focused on Stage 1 ranker generalization. The model target was changed from raw return regression to cross-sectional daily ranking:

- target mode: `rank_risk_adjusted`
- feature version: `v54`
- ranker: `models/v5_stage1_ranker_1000_v56_rankrisk_current.pt`
- Stage 2 model: `models/v5_price_range.pt`
- data: `data/processed_yahoo_v54_1000`

Stage 1 signal quality improved:

| Metric | Result |
|---|---:|
| Test Top-K return | `+2.05%` |
| Test universe return | `+0.77%` |
| Test Top-K excess | `+1.28%` |
| Test Top-K excess win rate | `61.02%` |
| Test long-short spread | `+2.72%` |

However, the full two-stage limit-fill strategy did not improve:

| Setting | Test Return | Max DD | Trades | WF Mean Return | WF Positive PnL Windows |
|---|---:|---:|---:|---:|---:|
| V5.6 no gate | `-15.32%` | `-23.65%` | 30 | `-5.03%` | `0 / 3` |
| V5.6 + V5.5 gate | `-5.18%` | `-6.06%` | 12 | `-1.21%` | `0 / 3` |

Conclusion: V5.6 proves that the ranker can produce positive cross-sectional alpha, but the current Stage 2 limit-price execution converts that alpha into poor realized trades. This version is not a trading candidate.

Next two-stage work should be execution-aware:

- compare filled vs unfilled candidates by predicted score, volatility, liquidity, next-day return, and predicted high/low error;
- add a Stage 2 confidence or expected-edge gate based on realized fill outcome;
- test labels that reward tradable next-day edge, not only future close-to-close return;
- keep V5.5 gated candidate as the current benchmark until V5.6.1 beats it in walk-forward PnL.

## 2026-05-19 V5.6.1 Execution Policy First Pass

V5.6.1 implemented the first execution-policy correction without changing the Stage 1 model:

- `entry_price_mode`: `predicted_low`, `close_limit`, `hybrid`
- `exit_price_mode`: `predicted_high`, `close_limit`, `market_on_exit`
- `exit_market_on_drop`: force positions that drop out of Top-K to exit at next close in backtest

Best initial policy:

| Setting | Value |
|---|---|
| Ranker | `models/v5_stage1_ranker_1000_v56_rankrisk_current.pt` |
| Stage 2 | `models/v5_price_range.pt` |
| Entry | `close_limit` |
| Buy offset | `+2%` |
| Exit | `exit_market_on_drop` |
| Gates | `min_volume_percentile=0.3`, `max_entry_vol20=0.04` |

Result:

| Candidate | Test Return | WF Mean Return | Positive WF Windows |
|---|---:|---:|---:|
| V5.6 + V5.5 gate | `-5.18%` | `-1.21%` | `0 / 3` |
| V5.6.1 initial | `+0.33%` | `+0.19%` | `2 / 3` |
| V5.5 benchmark | `+6.72%` | `+1.25%` | `2 / 3` |

Conclusion: execution correction works directionally, but V5.6.1 is not yet strong enough to replace V5.5. The next iteration should target the losing third walk-forward window and add execution-aware filters.
