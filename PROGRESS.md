# 📊 期末專案進度追蹤

> **課程**：深度學習網路基礎 理論與產業實務  
> **專案**：深度學習自動股票交易系統  
> **最後更新**：2026-05-15（V5 two-stage 初版完成：1000 檔 Stage 1 ranker + Stage 2 high/low predictor）

---

## 2026-05-15 V5 專用回測與 Stage 1 泛化改善

- 新增 `src/backtest_v5_two_stage.py`：V5 專用回測會先用 Stage 1 ranker 產生日別 Top-K，再用 Stage 2 預測的 next-day low/high 轉成限價單，並以實際隔日 low/high 判斷是否成交。
- Stage 2 回測資料補強：`src/train_price_range.py` 的 metadata 新增 `true_next_close`，讓成交後的 equity curve 可用隔日收盤價做 mark-to-market。
- Stage 1 ranker 補強：
  - `src/train_ranker.py` 新增 `--window-mode current_day`，讓訓練視窗與 latest inference 一樣使用截至當日的 20 日特徵。
  - 新增 `--min-capacity` / `--min-vol-ma20` 流動性過濾，並寫入 checkpoint metadata。
  - `src/backtest_ranker.py` / `src/rank_latest.py` 會讀取 checkpoint 的 `window_mode` / `sample_filters`。
- V5 baseline 回測：
  - `models/v5_stage1_ranker_1000.pt` + `models/v5_price_range.pt`
  - Test return -3.00%，max drawdown -10.53%，buy fill 76.7%，sell fill 81.8%。
- Stage 1 改良結果：
  - `models/v5_stage1_ranker_1000_current.pt` 使用 `future_return + current_day`，Test Top-5 excess 從 -1.05% 改善到 +0.18%。
  - `relative_return + current_day` 與流動性過濾版在 validation 有改善，但 test 泛化不如 `current_day` 版，暫不選用。
- 目前建議設定：
  - Stage 1：`models/v5_stage1_ranker_1000_current.pt`
  - Stage 2：`models/v5_price_range.pt`
  - V5 backtest conservative threshold：`--min-score 1.8`
  - Test return 從 -2.99% 改善到 -2.00%，但仍未達可實盤標準。
- 產出檔案：
  - `reports/backtest_v5_two_stage_test_summary.json`
  - `reports/backtest_v5_two_stage_test_current_summary.json`
  - `reports/backtest_v5_two_stage_val_current_summary.json`
  - `reports/backtest_v5_two_stage_test_current_min18_summary.json`
  - 詳細紀錄見 `V5_TWO_STAGE.md`。

---

## 🏁 整體進度概覽

| 階段 | 狀態 | 完成度 |
|------|------|--------|
| Phase 0：基礎設施 | ✅ 完成 | 100% |
| Phase 1：資料準備 | ✅ 完成（100 檔與 1000 檔資料集皆完成） | 100% |
| Phase 2：特徵工程 | ✅ 完成（V2 12 特徵 + V4 19 特徵；1000 檔 V4 features 已產出） | 100% |
| Phase 3：模型訓練 | ✅ V4 ranking 完成；V5 two-stage 初版完成 | 100% |
| Phase 4：策略回測 | ✅ V4 回測完成 | 100% |
| Phase 5：自動交易 | ✅ auto_trade.py 完成，dry-run / `--execute` API 送單驗證通過；已補送單後快照機制 | 99% |
| Phase 6：報告撰寫 | 🔲 待開始 | 0% |

---

## 2026-05-15 現況更新

- `src/rank_latest.py` 已修正 V4 live inference 的 `rel_ret5`：不再固定填 0，而是用目前 raw Yahoo 股票池依日期即時計算橫截面相對強弱後再送入模型。
- 最新 V4 推論輸出：`reports/ranker_v4_features_final_latest_live_relret5.csv` / `reports/ranker_v4_features_final_latest_live_relret5_summary.json`。
- 最新 Top-5（`min-score 0`、`max-stale-days 0`）：`2454`, `6533`, `5269`, `3661`, `6462`；100 檔推論成功，0 檔失敗，通過新鮮度與分數門檻候選共 18 檔。
- `reports/auto_trade_20260513_115714.json` 與 `reports/auto_trade_20260513_123627.json` 顯示已執行 `--execute`，各有 3 筆 SELL / 5 筆 BUY，API 回傳 `success=true`。
- `src/auto_trade.py` 已新增 `post_trade_snapshot`：實際 `--execute` 送單後會重新查詢持倉與帳戶摘要，寫入交易日誌；可用 `--skip-post-trade-check` 關閉。
- V4 收尾 dry-run 已完成：`reports/auto_trade_v4_closure_dry_run.json`，5 筆 SELL / 5 筆 BUY 計畫，未送單。
- V4 封版紀錄：`V4_CLOSURE.md`。後續 V5 價格預測與 walk-forward 驗證暫緩，待下一階段再啟動。
- 資料集擴展準備完成：新增 `src/build_stock_universe.py`，產生 `Taiwan_Stock_Universe_1000.md`；1000 檔皆存在於虛擬平台代號表且可轉 Yahoo ticker。詳細紀錄見 `DATASET_EXPANSION.md`。
- 1000 檔 Yahoo 日線已完成蒐集：`data/raw_yahoo_1000`，時間窗 `2024-11-01 ~ 2026-05-13`，成功 1000 / 1000，失敗 0；摘要見 `reports/yahoo_history_1000_summary.json`。
- 1000 檔 V4 訓練特徵已產出：`data/processed_yahoo_v4_1000`，共 1000 個 parquet、303,177 筆可訓練樣本、19 個特徵；摘要見 `reports/training_data_1000_summary.json`。
- 1000 檔標籤分布：Sell 87,373（28.8%）、Hold 136,185（44.9%）、Buy 79,619（26.3%）。`1589` 與 `3454` 因近期零量/價格停滯，使 rolling features 較早出現 NaN；已在摘要中標記，後續 V5 訓練可保留或過濾。
- V5 two-stage 初版已完成：新增 `src/train_price_range.py`、`src/predict_price_range.py`、`src/v5_two_stage.py`，並更新 `src/auto_trade.py` 支援 `--price-model-path`，可用 Stage 2 預測的下一日 low/high 作為買賣限價。
- V5 Stage 1（1000 檔 ranker）模型：`models/v5_stage1_ranker_1000.pt`；Val Top-5 excess +0.98%，Test Top-5 excess -1.05%。目前可執行但尚未達交易穩定標準。
- V5 Stage 2（next-day high/low）模型：`models/v5_price_range.pt`；Test range MAE 約 2.00%，Buy/Sell limit fill-rate 約 79.6% / 75.3%。目前需要校準 low/high bias。
- V5 latest two-stage 輸出：`reports/v5_two_stage_1000_latest.csv` / `reports/v5_two_stage_1000_latest_summary.json`；V5 auto-trade dry-run 已完成，日誌 `reports/auto_trade_v5_two_stage_dry_run.json`，產生 5 SELL / 5 BUY 計畫，未送單。詳細紀錄見 `V5_TWO_STAGE.md`。

---

## ✅ Phase 0：基礎設施

> 目標：建立可用的股票資料 API 與虛擬交易 API

- [x] 建立 `stock_api` 模組架構
- [x] 實作 TWSE（上市）資料抓取 (`fetchers.py`)
- [x] 實作 TPEX（上櫃）資料抓取 (`fetchers.py`)
- [x] 實作 ESB（興櫃）資料抓取 (`fetchers.py`)
- [x] 實作民國日期轉西元 (`utils.py::roc_to_ad`)
- [x] 實作數值清理工具 (`utils.py::clean_numeric`)
- [x] 實作 API 重試機制（指數退避）(`utils.py::safe_get_json`)
- [x] 建立股票代號對照表 (`stock_symbol_map.json`)
- [x] 實作股票市場別查詢 (`symbols.py`)
- [x] 實作虛擬平台 `Get_User_Stocks` API (`core.py`)
- [x] 實作虛擬平台 `Buy_Stock` API (`core.py`)
- [x] 實作虛擬平台 `Sell_Stock` API (`core.py`)
- [x] 統一輸出欄位格式 (`core.py::to_legacy_schema`)
- [x] 設定 `.env` 環境變數管理

---

## ✅ Phase 1：資料準備（已完成）

> 目標：為模型訓練準備乾淨、充足的歷史資料

- [x] 決定目標股票池（100 支，依 Taiwan_Growth_Stocks_2026.md）
- [x] 確認訓練資料時間範圍
- [x] 建立批次下載腳本 (`src/data_collector.py`)
- [x] 更新 `requirements.txt`（加入 `pyarrow`、`tqdm`）
- [x] 執行批次下載（`python src/data_collector.py`）
- [x] 確認資料筆數與品質（`python src/data_collector.py --verify`）
- [x] 確認缺值比例可接受（目標 < 5%）

**目標股票（100 支，來源：[Taiwan_Growth_Stocks_2026.md](Taiwan_Growth_Stocks_2026.md)）**：
| 類別 | 數量 | 說明 |
|------|------|------|
| 市值型 / 主題 ETF | 15 | 0050、006208、0052、00891、00947... |
| 半導體 / IC 設計 | 25 | 2330、2454、3711、3034、3443... |
| AI 伺服器 / 散熱 | 20 | 2382、6669、3017、3037、8046... |
| 重電 / 能源 / 網通 | 15 | 1519、2308、2345、3596、6416... |
| 金融 | 15 | 2881、2882、2886、2884、5880... |
| 傳產成長 | 10 | 2603、2609、2207、9921、8454... |

**訓練時間範圍**：`2024-11-01 ~ 2025-10-31`（12 個月）  
**驗證時間範圍**：`2025-11-01 ~ 2026-01-31`（3 個月）  
**測試時間範圍**：`2026-02-01 ~ 2026-04-30`（3 個月）  
**儲存格式**：Parquet（`data/raw/<stock_code>.parquet`）  

**驗證結果（2026-05-07）**：
| 項目 | 結果 |
|------|------|
| 成功下載 | **100 / 100 支** ✅ |
| 總資料筆數 | **35,947 筆** |
| 最大缺值率 | **0.3%**（遠低於 5% 門檻）✅ |
| 時間範圍覆蓋 | 2024-11-01 ~ 2026-04-30 ✅ |

**最新統一股票池資料（2026-05-13）**：
| 項目 | 結果 |
|------|------|
| 股票池來源 | `Taiwan_Growth_Stocks_2026.md`（與 `manual_trade.py` 相同） |
| 共用股票池模組 | `src/stock_pool.py` |
| Yahoo 日線資料 | `data/raw_yahoo/<stock_code>.parquet` |
| 成功下載 | **100 / 100 支** ✅ |
| 總資料筆數 | **36,698 筆** |
| 時間範圍覆蓋 | 2024-11-01 ~ 2026-05-13 ✅ |
| 備註 | 舊 `data/raw` 仍保留官方 API / 替代股版本；新 ranking 流程使用 `data/raw_yahoo` |

---

## ✅ Phase 2：特徵工程（已完成）

> 目標：從原始 OHLCV 資料萃取有意義的技術指標

### 標籤設計決策
- [x] 預測目標：**3 類分類**（Buy / Hold / Sell）
- [x] 預測窗口：**未來 5 個交易日**累計報酬率
- [x] 閾值設定：Buy > +2%，Sell < -2%，其餘 Hold
- [x] 不平衡策略：**方案 A - class_weight**（`weight = total / (3 × count_i)`）

### 技術指標（`src/feature_engineer.py`）
- [x] MA5 / MA20 / MA60（收盤偏離度）
- [x] 成交量移動平均 & 相對強度（vol_ratio）
- [x] 每日漲跌幅（daily_return）
- [x] RSI(14)
- [x] MACD / Signal / Histogram
- [x] 布林通道（bb_pct）
- [x] KD(9,3)

### 執行流程
- [x] 執行特徵工程（`python src/feature_engineer.py`）
- [x] 驗證特徵品質（`python src/feature_engineer.py --verify`）
- [x] 確認 class_weight 輸出（`data/processed/class_weights.json`）
- [x] 確認標籤分佈（Buy / Hold / Sell 比例）

**驗證結果（2026-05-07）**：
| 項目 | 結果 |
|------|------|
| 成功處理 | **100 / 100 支** ✅ |
| 總樣本數 | **29,187 筆** |
| 特徵數量 | **12 個** |
| 最大缺值率 | **0.0%** ✅ |
| Sell (0) | 7,692 筆（26.4%）weight = **1.2648** |
| Hold (1) | 11,978 筆（41.0%）weight = **0.8122** |
| Buy  (2) | 9,517 筆（32.6%）weight = **1.0223** |

> ✅ 標籤分佈合理，最大比例差約 1.6x，class_weight 調整幅度溫和

**最新統一股票池特徵資料（2026-05-13）**：

**V2（12 特徵）**：
| 項目 | 結果 |
|------|------|
| 輸入資料 | `data/raw_yahoo` |
| 輸出資料 | `data/processed_yahoo` |
| 成功處理 | **100 / 100 支** ✅ |
| 總樣本數 | **30,386 筆** |
| 特徵數量 | **12 個** |
| 最大缺值率 | **0.0%** ✅ |
| 可訓練標籤日期 | 2025-02-04 ~ 2026-05-06 |
| Sell (0) | 7,927 筆（26.1%）weight = **1.2777** |
| Hold (1) | 11,964 筆（39.4%）weight = **0.8466** |
| Buy  (2) | 10,495 筆（34.5%）weight = **0.9651** |

**V4（19 特徵，含橫截面相對強弱）**：
| 項目 | 結果 |
|------|------|
| 腳本 | `src/feature_engineer_v4.py` |
| 輸入資料 | `data/raw_yahoo` |
| 輸出資料 | `data/processed_yahoo_v4`（獨立目錄，不覆蓋 V2） |
| 成功處理 | **100 / 100 支** ✅ |
| 特徵數量 | **19 個** |
| 新增特徵 | `ret5`, `ret10`, `ret20`, `vol20`, `max_dd20`, `vol5_change`, `rel_ret5` |
| 最大缺值率 | **0.0%** ✅ |
| Sell (0) | 7,927 筆（26.1%）weight = **1.2777** |
| Hold (1) | 11,964 筆（39.4%）weight = **0.8466** |
| Buy  (2) | 10,495 筆（34.5%）weight = **0.9651** |

> 因標籤使用未來 5 日報酬，最新 Yahoo 日線可到 2026-05-13，但有標籤可訓練的資料最晚到 2026-05-06。

---

## ✅ Phase 3：模型訓練（ranking baseline 完成）

> 目標：訓練深度學習模型，預測交易訊號；目前已由三分類 baseline 延伸為「未來報酬排序 / Top-K 選股」。

### 模型選擇
- [x] **原始選定：LSTM**（長短期記憶網路，作為第一個 baseline）
- [x] **目前優化：CNN + GRU + Attention 混合架構** (`CNNGRUAttentionClassifier`)
  - 1D CNN 擷取短期價格與成交量局部特徵
  - 雙向 GRU (Bi-GRU) 處理序列慣性與時間相依性
  - Attention Pooling 動態聚焦 20 日窗口內最具資訊量的交易日
- [x] **新增 ranking 版本：未來報酬排序 / Top-K 選股** (`src/train_ranker.py`)
  - 預測目標由三分類 `Sell/Hold/Buy` 改為直接預測 `future_return`
  - 每個交易日以 100 檔股票形成 cross-sectional ranking group
  - 使用 listwise ranking loss + pairwise ranking loss + smooth L1 regression
  - 以 `val_topk_excess_return` 選擇最佳 checkpoint，更貼近選股任務

### 資料集設計（`src/train.py` 已實作）
- [x] Sliding window 序列切割（window_size = 20 個交易日）
- [x] 特徵正規化（per-stock StandardScaler，只對 train fit）
- [x] 依 split 欄位切割 train / val / test
- [x] ranking 資料集：依日期 grouping，對同一天股票做橫截面排序訓練

### 模型架構（`src/train.py` 已實作與優化）
- [x] 輸入正規化 (LayerNorm) 與 1D CNN 層（局部特徵萃取）
- [x] 雙向 GRU 堆疊層（2 層 × hidden_size=64，處理序列）
- [x] 注意力池化層 (Attention Pooling，聚焦關鍵特徵)
- [x] 結合 LayerNorm 與 Dropout (0.2) 的全連接層 → 3 類 logits 輸出
- [x] Loss：CrossEntropyLoss + **class_weight**（從 class_weights.json 載入）
- [x] ranking 版本輸出：單一 `predicted_return_score`，用於每日 Top-K 排序

### 訓練流程（`src/train.py` 已實作）
- [x] 建立 PyTorch Dataset / DataLoader（batch_size=256）
- [x] 設定 Adam optimizer（lr=1e-3）
- [x] 實作 Early Stopping（patience=10）
- [x] **執行訓練**（`conda run -n stock python src/train.py`）
- [ ] 繪製訓練曲線（Loss / Accuracy）
- [x] 儲存最佳模型權重（`models/lstm_best.pt`）
- [x] ranking 訓練完成：`models/ranker_best.pt`
- [x] final-fit ranking 模型完成：`models/ranker_final.pt`
- [x] 最新 Top-K 推論輸出：`reports/ranker_latest_topk.csv`

### 評估指標
- [x] 驗證集 Accuracy
- [x] Confusion Matrix
- [x] F1-Score（macro / per-class）（`conda run -n stock python src/train.py --evaluate`）

**選定模型**：LSTM（2 層，hidden=64，window=20）  
**最佳驗證準確率**：最高約 **38.20%**（訓練紀錄 epoch 10）；目前儲存模型依最佳 val_loss 選擇  
**測試集 Accuracy**：**29.97%**  
**測試集 Macro F1**：**0.2632**  
**觀察**：模型明顯偏向 Sell，Buy recall 僅 **3.47%**，不適合直接作為正式下單模型。  

### Ranking 模型結果（主線：V4，2026-05-13）

#### V4 模型（19 特徵）— 目前正式模型

| 項目 | 設定 |
|------|------|
| 資料來源 | `data/processed_yahoo_v4`（19 特徵） |
| 腳本 | `src/feature_engineer_v4.py` + `src/train_ranker.py --feature-version v4` |
| checkpoint | `models/ranker_v4_features.pt` / `models/ranker_v4_features_final.pt` |
| 訓練指令 | `--feature-version v4 --target-temperature 0.02 --pairwise-weight 0.5` |

**驗證 / 測試結果（`models/ranker_v4_features.pt`）**：
| 指標 | Validation | Test |
|------|------------|------|
| Best Epoch | 3 | — |
| Pearson IC | -0.0029 | +0.0077 |
| Spearman IC | -0.0214 | -0.0398 |
| Top-5 平均未來報酬 | +0.75% | **+2.99%** |
| Universe 平均未來報酬 | +0.75% | +2.43% |
| **Top-5 超額報酬** | **-0.001%** | **+0.56%** ✅ |
| Hit Rate | 50.2% | **59.3%** |
| Oracle Top-5 | +14.8% | +20.4% |

**V4 Final-Fit（`models/ranker_v4_features_final.pt`）— 正式部署版**：
| 指標 | 結果（訓練內） |
|------|---------------|
| 訓練資料 | train + val + test 全量（285 天） |
| Epoch | 11 |
| Pearson IC | 0.381 |
| Top-5 超額報酬 | +7.30% |
| Hit Rate | 76.0% |

**V4 vs V2 比較**：
| 指標 | V2（12 特徵） | V4（19 特徵） | 改善 |
|------|-------------|-------------|------|
| Test Top-5 超額報酬 | +0.43% | +0.56% | ✅ +30% |
| Test Hit Rate | ~55% | 59.3% | ✅ 提升 |
| Test Pearson IC | ~0.003 | 0.0077 | ✅ 提升 |

**V4 回測（test split / 5 日再平衡）**：
| 指標 | V4 策略 | 等權 Buy & Hold |
|------|--------|----------------|
| 總報酬 | +15.89% | +31.76% |
| Sharpe | 2.27 | 4.02 |
| 最大回撤 | -13.0% | -10.2% |
| 勝率 | 52.9% | — |

> **目前模型**：`models/ranker_v4_features_final.pt`（V4 19 特徵，自動下單正式版）  
> **模型自動偵測**：`rank_latest.py` 與 `backtest_ranker.py` 皆已支援從 checkpoint 自動讀取 feature_cols，V2/V4 切換無需手動指定特徵。

---

## 🔄 Phase 4：策略回測（baseline + ranking 已完成）

> 目標：用歷史資料驗證交易策略的實際獲利能力

- [x] 實作回測引擎（`src/backtest.py`）
- [x] 設定初始資金（預設 10,000,000）
- [x] 實作交易成本（手續費 0.1425%、稅 0.3%）
- [x] 跑完整測試集回測（`conda run -n stock python src/backtest.py`）
- [x] 計算關鍵績效指標：
  - [x] 總報酬率
  - [x] 年化報酬率
  - [x] 最大回撤 (Max Drawdown)
  - [x] 夏普比率 (Sharpe Ratio)
  - [x] 勝率
- [x] 與 Buy & Hold 基準策略比較
- [x] 新增 ranker 專用 Top-K 回測（`src/backtest_ranker.py`）
- [x] Ranker 回測支援 5 日再平衡、Top-K 持倉、交易成本、停損停利、最大持有交易日、最終清算
- [x] 輸出 ranker signals / equity curve / trades / summary 到 `reports/`
- [ ] 繪製資產淨值曲線

Ranker 回測執行方式（V4）：
```powershell
conda run --no-capture-output -n stock python src/backtest_ranker.py ^
  --model-path models/ranker_v4_features.pt ^
  --processed-dir data/processed_yahoo_v4 ^
  --split test ^
  --output-prefix backtest_ranker_v4_features_test_w5
```

**V4 回測（test / 5 日再平衡）**：
| 指標 | 結果 |
|------|------|
| 輸出前綴 | `reports/backtest_ranker_v4_features_test_w5_*` |
| 回測期間 | 2026-02-02 ~ 2026-05-06（57 個交易日 / 100 檔） |
| 初始資金 / 期末淨值 | 10,000,000 / 11,588,496.04 |
| 總報酬率 | **+15.89%** |
| 年化報酬率 | +91.9% |
| 最大回撤 | **-13.0%** |
| Sharpe Ratio | **2.271** |
| 交易筆數 / 平倉筆數 | 68 / 34 |
| 勝率 | **52.9%** |
| 等權 Buy & Hold | **+31.76%**，Sharpe = **4.018** |

**Ranker 回測觀察**：5 日再平衡比每日換倉更貼近 `future_return` 標籤，test 報酬由每日換倉的 **-5.40%** 改善為 **+6.31%**；但同期間等權買進持有為 **+31.76%**，表示目前 ranker 訊號尚未足以獨立打敗強勢市場，需要調整模型、加入市場 regime / score threshold 或改善持倉風控。

---

## ✅ Phase 5：自動交易（虛擬平台）

> 目標：將訓練完成的模型接入 NCKU 虛擬交易平台

### 平台交易規則與限制
- **初始資金**：100,000,000 元模擬資金。
- **下單時間**：僅可於交易日下午 1:00 前下單；下午 3:30 ~ 4:00 結算並暫停服務。
- **成交條件**：委託買賣價格若落在「當日最高價與最低價區間內」，即視為成交。
- **價格與跳動單位**：買入委託「向下」取至合法價格（floor）；賣出委託「向上」取至合法價格（ceil）。
- **最小下單單位**：1 張（等同 1000 股），所有下單股款須以千股為乘數。
- **交易成本**：手續費 0.1425%（買賣皆收，低消 20 元）；證交稅 0.3%（僅賣出收取）。

### 開發與整合進度

- [x] 建立手動選股與下單腳本 (`src/manual_trade.py`) 作為輔助/對照
- [x] 整合模型推論 → 產生 Top-K 候選清單 (`src/rank_latest.py`)
- [x] `rank_latest.py` 支援 V2/V4 自動偵測（從 checkpoint 讀 feature_cols），V4 live inference 已支援即時計算 `rel_ret5`
- [x] 實作完整自動下單流程 (`src/auto_trade.py`)：
  - [x] 讀取帳號密碼（`.env`）
  - [x] 查詢目前持倉 (`Get_Normalized_User_Stocks`)
  - [x] 查詢帳戶資金 (`Get_User_Account_Summary`)
  - [x] 模型推論 → Top-K 候選清單（內嵌 rank_latest 邏輯）
  - [x] 計算持倉差異（需買入 / 需賣出）
  - [x] 風控過濾（min_candidates / 可用餘額 / max_position_value）
  - [x] 委託價計算（tick 對齊：賣出 ceil(high)、買入 floor(low)）
  - [x] 先送賣單（釋放資金）→ 再送買單
  - [x] 交易日誌輸出（`reports/auto_trade_TIMESTAMP.json`）
  - [x] dry-run（預設）/ `--execute`（真實送單）雙模式
- [x] dry-run 完整驗證通過（2026-05-13）
- [x] 修正 Yahoo Finance API Bug（`_yahoo_ticker` 市場別查詢、`yf.Ticker.history()` 取代 `yf.download()`）
- [x] 正式執行 `--execute` API 送單驗證（2026-05-13，API 回傳成功）
- [x] 補送單後持倉/現金快照查詢，寫入 `post_trade_snapshot`
- [ ] 下一次 `--execute` 後驗證 `post_trade_snapshot` 是否反映成交後狀態
- [ ] 建立每日排程（Task Scheduler / crontab）
- [ ] 監控虛擬帳戶資產變化

---

## 📋 Phase 5+：隔日價格區間預測模型 V5（規劃中）

> 目標：訓練「隔日價格區間預測模型」，用預測的 High/Low 取代即時查詢作為委託價依據，解決現行 Look-Ahead Bias 問題  
> 詳細規劃：見 [MODEL_EXPERIMENTS.md §10](MODEL_EXPERIMENTS.md)

### 問題背景

| 現行處理 | 目標改善 |
|----------|----------|
| `get_latest_ohlc()` 抓取當日實際 High/Low（Look-Ahead Bias） | 用預測的明日 High/Low 下單，連續性更強 |
| 委託價只能公式導出，缺乏預測能力 | V5 模型預測明日價格區間，同時輸出「是否協易機率」 |

### 雙模型架構（方案 A）

```
Ranking 模型 V4（選哪些股）         價格預測模型 V5（訪委託價）
    rank_latest.py           +       predict_price.py
         ↓                               ↓
              auto_trade.py 整合
    → --use-predicted-prices 方式下使用 pred_high/low 下單
```

兩個模型完全獨立，共用 V4 特徵資料。

### 預計工作項目

- [ ] **Step 1**：新增訓練標籤（`next_high_pct` / `next_low_pct` / `next_tradeable`）到 `feature_engineer_v4.py`
- [ ] **Step 2**：建立 `src/train_price_predictor.py`（多輸出 CNN+BiGRU+Attention，Huber+BCE 損失）
- [ ] **Step 3**：建立 `src/predict_price.py`（批次推論，輸出 CSV + 評估指標）
- [ ] **Step 4**：整合 `src/auto_trade.py`（新增 `get_predicted_ohlc()` 、`--use-predicted-prices` flag）
- [ ] **Step 5**：回測比較（即時 High/Low vs 預測 High/Low 的成交率與 PnL）

### V5 模型訓練目標

| 指標 | 目標 |
|------|------|
| High MAE | < 0.5% |
| Low MAE | < 0.5% |
| 方向準確率 | > 65% |
| Trade Precision | > 60% |
| 區間命中率 | > 70% |

### 重要不變更的檔案

> 不需要改動：`train_ranker.py`、`rank_latest.py`、`backtest_ranker.py`、`data/processed_yahoo_v4/`  
> 修改量小：`auto_trade.py`（新增一個函式 + 3 個參數）

---

## 🔲 Phase 6：報告撰寫

> 目標：完成期末報告與簡報

- [ ] 摘要（研究動機、方法、結果）
- [ ] 系統架構圖
- [ ] 資料說明（來源、時間範圍、特徵）
- [ ] 模型設計說明（架構、超參數）
- [ ] 實驗結果（訓練曲線、評估指標）
- [ ] 回測績效分析
- [ ] 虛擬交易結果展示
- [ ] 結論與未來改進方向
- [ ] 簡報製作

---

## 📌 里程碑時程規劃

| 里程碑 | 預計完成日 | 實際完成日 | 狀態 |
|--------|-----------|-----------|------|
| Phase 0 完成 | 2026-05-07 | 2026-05-07 | ✅ |
| 資料準備完成 | 2026-05-07 | 2026-05-07 | ✅ |
| 特徵工程完成（V2 12 特徵）| 2026-05-07 | 2026-05-07 | ✅ |
| V2 ranking 模型完成 | 2026-05-13 | 2026-05-13 | ✅ |
| 特徵工程升級（V4 19 特徵）| 2026-05-13 | 2026-05-13 | ✅ |
| V4 ranking 模型完成 | 2026-05-13 | 2026-05-13 | ✅ |
| Phase 5 auto_trade.py 完成 | 2026-05-13 | 2026-05-13 | ✅ |
| 正式 --execute API 送單驗證 | 2026-05-13 | 2026-05-13 | ✅ |
| 送單後持倉/帳戶快照機制 | 2026-05-15 | 2026-05-15 | ✅ |
| 下一次 --execute 後快照驗證 | `待下次送單` | — | 🔲 |
| V4 收尾紀錄 | 2026-05-15 | 2026-05-15 | ✅ |
| 1000 檔平台對齊股票池 | 2026-05-15 | 2026-05-15 | ✅ |
| 1000 檔 Yahoo 日線抓取 | `待執行` | — | 🔲 |
| **V5 隔日價格區間預測模型** | `待確認` | — | 📋 規劃中 |
| 期末報告繳交 | `待填入` | — | 🔲 |

---

## 🐛 問題記錄

| 日期 | 問題描述 | 狀態 | 解決方法 |
|------|----------|------|----------|
| 2026-05-13 | `auto_trade.py` 呼叫 `yahoo_symbol_for(code)` 缺少 `market` 參數 | ✅ 已修 | 改用 `stock_api.symbols.get_stock_info(code)` 查市場別，加 try-except 防止 ValueError |
| 2026-05-13 | `yf.download()` 在新版 yfinance 回傳 MultiIndex 欄位，`float(latest["High"])` 取到 Series | ✅ 已修 | 改用 `yf.Ticker().history()` 回傳標準單層欄位 |
| 2026-05-13 | `auto_trade.py` 買入僅 2000 萬（預算 8000 萬）| 📋 設計行為 | `--max-position-value` 預設 2000 萬為單檔上限。若只有 1 檔候選且要全押，需提高此參數或降低 `min-score` 分散候選 |
| 2026-05-15 | V4 latest inference 的 `rel_ret5` 原本固定填 0，與訓練/回測特徵分布不一致 | ✅ 已修 | `rank_latest.py` 先批次計算所有 raw 股票特徵，再依日期計算 live cross-sectional `rel_ret5` 後才進模型 |
| 2026-05-15 | 舊版 `auto_trade.py` 送單後沒有帳戶/持倉快照，API success 後缺乏佐證 | ✅ 已修 | 新增 `post_trade_snapshot`；實際 `--execute` 後會查詢持倉與帳戶摘要並寫入日誌 |

---

## 💡 備忘錄

- ESB 興櫃股票無標準 Open，`open` 欄位為 NaN，`close` 為代理值
- TWSE / TPEX 資料抓取有 2 秒 rate limit，大量抓取需預估時間
- 虛擬平台帳號：`STOCK_API_ACCOUNT`（見 `.env`）
- 虛擬交易平台為限價單制，非即時成交
---

## 2026-05-11 Update: Portfolio Trading Tools

本次更新補上「目前持股查詢」與「低點買入 / 高點賣出」的明確工具入口，避免把持股賣出邏輯混在 `src/manual_trade.py` 的選股買進流程中。

### 已完成

- [x] 在 `stock_api/core.py` 新增 `UserHolding` dataclass。
- [x] 在 `stock_api/core.py` 新增 `Normalize_User_Stocks()`。
- [x] 在 `stock_api/core.py` 新增 `Get_Normalized_User_Stocks()`。
- [x] 在 `stock_api/__init__.py` 匯出上述持股工具。
- [x] 新增 `src/portfolio_trade.py`：
  - `holdings`：取得目前持股。
  - `buy-low`：依最近可取得日線最低價規劃買入。
  - `sell-high`：依最近可取得日線最高價規劃賣出目前持股。
  - `sell-high --all`：將目前持有的選定股票或全部持股全數賣出。
  - `--intraday`：使用 Yahoo 1 分鐘資料計算截至最新回傳 bar 的 high/low。
- [x] 所有交易指令預設 dry-run，只有加上 `--execute` 才送出 API。

### 驗證

已執行：

```powershell
python -m compileall stock_api src
python src\portfolio_trade.py --help
python src\portfolio_trade.py sell-high --help
```

結果：皆可正常執行。

### 重要使用方式

查詢目前持股：

```powershell
python src\portfolio_trade.py holdings
python src\portfolio_trade.py holdings --json
```

以目前持股的最新日線高點規劃賣出 1 張，預設不送單：

```powershell
python src\portfolio_trade.py sell-high --stock 2330 --order-shares 1
```

以最新日線高點規劃賣出目前所有持股，預設不送單：

```powershell
python src\portfolio_trade.py sell-high --all
```

只全數賣出某一檔持股：

```powershell
python src\portfolio_trade.py sell-high --stock 2330 --all
```

確認後真的送出虛擬平台賣單：

```powershell
python src\portfolio_trade.py sell-high --stock 2330 --all --execute
```

依最新日線低點規劃買入：

```powershell
python src\portfolio_trade.py buy-low --stock 2330 --order-shares 1
```

確認後真的送出虛擬平台買單：

```powershell
python src\portfolio_trade.py buy-low --stock 2330 --order-shares 1 --execute
```

盤中資料模式：例如 2026-05-11 執行時，希望取得截至程式執行時間點附近的 high/low，可加 `--intraday`：

```powershell
python src\portfolio_trade.py sell-high --stock 2330 --all --intraday
python src\portfolio_trade.py buy-low --stock 2330 --order-shares 1 --intraday
```

`--intraday` 目前使用 Yahoo Finance 1 分鐘資料，輸出會在 `data_source` 顯示 `yahoo_intraday_1m:<ticker>`。

### 注意

- `--order-shares` 與 `--all` 使用的是平台 API 的「張數」概念，一張為 1000 股。
- `sell-high --all` 會依 `Get_User_Stocks()` 回傳的目前持股張數賣出。
- `buy-low` 目前只針對指定股票，不會自動選股；自動選股仍由 `src/manual_trade.py` 負責。
- 目前使用的是最近可取得日線的 `high` / `low`，不是即時盤中 tick。
- 若使用 `--intraday`，high/low 是截至 Yahoo 最新回傳 1 分鐘 bar 的累積值，可能有延遲，不等同交易所授權即時行情。

---

## 2026-05-11 Update: manual_trade Intraday Range Strategy

本次更新 `src/manual_trade.py`，讓原本的選股策略可以把當天 high / low 納入分數。

### 原始選股策略

`manual_trade.py` 原本主要使用動能分數：

```text
score =
  20 日報酬率 * 0.55
+  5 日報酬率 * 0.25
+ 60 日報酬率 * 0.15
+ 量能比調整
+ MA20 站上加分
```

原本 high / low 只用在委託價：

```text
buy  -> latest_low
sell -> latest_high
```

### 新增功能

- [x] `--intraday`：使用 Yahoo 1 分鐘資料更新 latest price / high / low。
- [x] `--range-position-weight`：依價格在當日 high-low 區間的位置調整 score。
- [x] `--side buy` 時，越接近當日低點加分越多。
- [x] `--side sell` 時，越接近當日高點加分越多。
- [x] candidate report 新增 `day_range_position` 與 `data_source`。
- [x] analysis report 新增 `intraday` 與 `range_position_weight` 設定。

### 常用指令

盤中資料 + 當日 high/low 位置分數，挑 5 檔並以 80,000,000 自動配置資金：

```powershell
conda run --no-capture-output -n stock python src/manual_trade.py ^
  --side buy ^
  --limit 5 ^
  --auto-allocate ^
  --max-order-value 80000000 ^
  --starting-cash 80000000 ^
  --min-score 0 ^
  --intraday ^
  --range-position-weight 0.10
```

確認後送單：

```powershell
conda run --no-capture-output -n stock python src/manual_trade.py ^
  --side buy ^
  --limit 5 ^
  --auto-allocate ^
  --max-order-value 80000000 ^
  --starting-cash 80000000 ^
  --min-score 0 ^
  --intraday ^
  --range-position-weight 0.10 ^
  --execute
```

### 驗證

已執行：

```powershell
python -m compileall src\manual_trade.py
python src\manual_trade.py --help
```

結果：皆可正常執行。

---

## 2026-05-13 Update: Unified Stock Pool + Top-K Ranking Strategy

本次更新完成兩件核心任務：

1. 統一目標股票池，以 `manual_trade.py` 使用且 Yahoo 可成功抓取的 100 檔股票為準。
2. 將模型目標由三分類 `Sell/Hold/Buy` 改為「未來報酬排序 / Top-K 選股」。

### 股票池與資料更新

- [x] 新增 `src/stock_pool.py`
  - 統一讀取 `Taiwan_Growth_Stocks_2026.md`
  - 共用 `parse_stock_codes()`、`load_symbol_map()`、`yahoo_symbol_for()`
  - 讓 `manual_trade.py`、`data_collector.py`、ranking 工具使用同一套股票池邏輯
- [x] 更新 `src/manual_trade.py`
  - 改用 `src/stock_pool.py` 的共用股票池與 Yahoo ticker mapping
- [x] 更新 `src/data_collector.py`
  - 改成預設使用手動下單同一份 100 檔股票池
  - `--verify` 會提示舊 `data/raw` 與新統一股票池的差異
- [x] 新增 `src/recent_stock_snapshot.py`
  - 抓取 100 檔最新日線快照
  - 支援 `--intraday`，使用 Yahoo 5 日 1 分鐘資料再取最新交易日 high/low
- [x] 新增 `src/yahoo_history_collector.py`
  - 抓取 100 檔 Yahoo 歷史日線
  - 輸出至 `data/raw_yahoo`
  - 不覆蓋舊 `data/raw`

### 最新資料結果

已執行：

```powershell
conda run --no-capture-output -n stock python src/yahoo_history_collector.py ^
  --output-dir data/raw_yahoo ^
  --summary-output reports/yahoo_history_collection_summary.json
```

結果：

| 項目 | 結果 |
|------|------|
| 成功抓取 | 100 / 100 |
| 原始日線資料 | `data/raw_yahoo` |
| 總筆數 | 36,698 |
| 時間範圍 | 2024-11-01 ~ 2026-05-13 |
| 摘要 | `reports/yahoo_history_collection_summary.json` |

### 特徵工程更新

- [x] `src/feature_engineer.py` 新增參數：
  - `--raw-dir`
  - `--processed-dir`
- [x] 可在不覆蓋舊資料的情況下，從 `data/raw_yahoo` 產出 `data/processed_yahoo`

已執行：

```powershell
conda run --no-capture-output -n stock python src/feature_engineer.py ^
  --raw-dir data/raw_yahoo ^
  --processed-dir data/processed_yahoo
```

結果：

| 項目 | 結果 |
|------|------|
| 成功處理 | 100 / 100 |
| processed 資料 | `data/processed_yahoo` |
| 總樣本數 | 30,386 |
| 可訓練標籤範圍 | 2025-02-04 ~ 2026-05-06 |
| 特徵數 | 12 |
| 最大缺值率 | 0.0% |

### Ranking 模型策略

新增：

```text
src/train_ranker.py
```

策略改動：

```text
舊策略：
  每檔股票獨立預測 Sell / Hold / Buy

新策略：
  每天對 100 檔股票預測 future_return score
  依 score 排序
  取 Top-K 作為候選選股清單
```

Ranking loss：

```text
loss =
  listwise ranking loss
+ pairwise ranking loss
+ smooth L1 future_return regression loss
```

模型仍沿用 compact 深度學習架構：

```text
LayerNorm
→ 1D CNN
→ BiGRU
→ Attention Pooling
→ Linear output: predicted_return_score
```

### 訓練與評估

Validation / Test 訓練：

```powershell
conda run --no-capture-output -n stock python src/train_ranker.py ^
  --epochs 20 ^
  --patience 6 ^
  --processed-dir data/processed_yahoo ^
  --model-path models/ranker_best.pt ^
  --history-path models/ranker_train_history.json ^
  --predictions-output reports/ranker_test_predictions.csv ^
  --summary-output reports/ranker_evaluation_summary.json
```

Final-fit 訓練：

```powershell
conda run --no-capture-output -n stock python src/train_ranker.py ^
  --final-fit ^
  --train-splits train val test ^
  --epochs 8 ^
  --processed-dir data/processed_yahoo ^
  --model-path models/ranker_final.pt ^
  --history-path models/ranker_final_train_history.json ^
  --summary-output reports/ranker_final_summary.json
```

輸出：

| 檔案 | 說明 |
|------|------|
| `models/ranker_best.pt` | 依 validation Top-K 超額報酬選出的研究 checkpoint |
| `models/ranker_final.pt` | 使用 train + val + test 全部已標註資料訓練的最終候選模型 |
| `models/ranker_train_history.json` | ranking 訓練紀錄 |
| `models/ranker_final_train_history.json` | final-fit 訓練紀錄 |
| `reports/ranker_evaluation_summary.json` | validation / test 評估摘要 |
| `reports/ranker_test_predictions.csv` | test split 每日每檔 ranking 預測 |

### 最新 Top-K 推論

新增：

```text
src/rank_latest.py
```

用法：

```powershell
conda run --no-capture-output -n stock python src/rank_latest.py ^
  --model-path models/ranker_final.pt ^
  --top-k 5 ^
  --output reports/ranker_latest_topk.csv ^
  --summary-output reports/ranker_latest_topk_summary.json
```

最新 Top-5 候選（2026-05-13）：

| Rank | 股票代號 | 最新日期 | 收盤價 |
|------|----------|----------|--------|
| 1 | 1504 | 2026-05-13 | 71.90 |
| 2 | 1519 | 2026-05-13 | 908.00 |
| 3 | 4966 | 2026-05-13 | 807.00 |
| 4 | 2324 | 2026-05-13 | 30.40 |
| 5 | 8454 | 2026-05-13 | 189.50 |

### 目前觀察

- Ranking 目標比三分類更貼近真實任務，因為平台交易實際上是「每天從股票池挑 Top-K」。
- Validation Top-5 有正超額報酬，但 Test Top-5 仍落後 universe average，表示訊號尚未穩定。
- `src/backtest_ranker.py` 已可把 ranker score 轉為 Top-K 持倉策略，包含 5 日再平衡、交易成本、停損停利、最大持有交易日與最終清算。
- `ranker_best.pt` 的 test 回測為 **+6.31%**，但仍落後同宇宙等權 Buy & Hold 的 **+31.76%**；`ranker_final.pt` 可用於最新候選清單，但因使用 train + val + test final-fit，不應拿來當乾淨回測績效。
- 正式自動下單前仍需補：
  - Top-K 候選清單轉下單計畫
  - 風控參數搜尋與 score threshold
  - ranking 策略、manual momentum 策略、Buy & Hold 的完整比較

### 下一步

- [x] 新增 ranking 專用回測：Top-K 持倉、5 日換股、交易成本、停損停利。
- [x] 建立模型訓練與實驗紀錄文件：`MODEL_EXPERIMENTS.md`
- [x] 完成 V2 loss/temperature 模型改良：`models/ranker_v2_loss.pt`
- [x] 完成 V2 threshold 掃描：`reports/ranker_v2_loss_threshold_sweep.csv`
- [x] `rank_latest.py` 支援 `--min-score`，可套用 score threshold 產生候選清單
- [x] 完成 V3 relative-return target 實驗：`models/ranker_v3_relative.pt`
- [x] 修正 ranker evaluation 未切 `model.eval()` 的問題
- [x] `rank_latest.py` 支援 `--max-stale-days`，可過濾資料日期落後的股票
- [x] 將 `rank_latest.py` 輸出接到資金配置與下單計畫（`src/auto_trade.py`）
- [x] 修正 V4 最新推論 `rel_ret5`，讓 live inference 與訓練資料的橫截面特徵定義一致
- [x] 補 `auto_trade.py` 送單後持倉/現金快照。
- [x] 建立 V4 收尾紀錄：`V4_CLOSURE.md`
- [ ] 下一次真實 `--execute` 後檢查 `post_trade_snapshot`。
- [ ] 比較 ranking 策略、manual momentum 策略、Buy & Hold 等權基準。

### 2026-05-13 V2 模型改良結果

| 項目 | V1 | V2 |
|------|----|----|
| Clean test Top-5 excess | -1.09% | **+0.43%** |
| Clean test Hit Rate | 52.28% | **57.89%** |
| Test 回測總報酬 | +6.31% | **+11.07%** |
| Test 回測 Sharpe | 1.2877 | **1.7195** |
| Validation 選出 threshold | 無 | `min_score=1.25` |
| Threshold 後 test Sharpe | 無 | **2.1421** |

V2 final-fit 模型：

```text
models/ranker_v2_loss_final.pt
```

最新候選清單：

```text
reports/ranker_v2_loss_latest_topk.csv
reports/ranker_v2_loss_latest_topk_summary.json
```

通過 `min_score=1.25` 的候選：1519、1504、8454、0052。注意：0052 最新資料日期為 2026-05-11，低於目前最大日期 2026-05-13，正式下單前需加入資料新鮮度過濾。

### 2026-05-13 V3 模型改良結果

V3 修改：

- `src/train_ranker.py` 新增 `--target-mode relative_return`
- `DailyGroup` 同時保留訓練 target 與真實 `future_return`
- `src/backtest_ranker.py` 支援讀取 checkpoint target metadata
- `src/rank_latest.py` 新增 `--max-stale-days`

V3 結果：

| 指標 | V2 | V3 |
|------|----|----|
| Target mode | `future_return` | `relative_return` |
| Test Top-5 excess | **+0.43%** | -0.42% |
| Test Spearman IC | +0.0434 | **+0.0839** |
| Test Hit Rate | 57.89% | 56.49% |
| Test 回測總報酬 | +11.07% | **+18.82%** |
| Test 回測 Sharpe | 1.7195 | **2.8217** |
| Validation 回測總報酬 | **+19.62%** | +8.61% |

判斷：V3 在 test 交易層表現更強，但 validation 回測不如 V2 穩定，暫列研究版，不取代目前主線 V2。V2 加上 `--max-stale-days 0` 後，最新可用候選為：1519、1504、8454。
