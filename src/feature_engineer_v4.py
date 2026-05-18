"""
Phase 2 V4：特徵工程（19 個特徵版本）
========================================
在 V2 的 12 個技術指標基礎上，新增 7 個特徵：
  per-stock（單檔時序）：
    ret5, ret10, ret20     個股 5/10/20 日動能
    vol20                  近 20 日日報酬標準差（波動率）
    max_dd20               近 20 日最大回撤
    vol5_change            成交量放量縮量比（vol_ma5 / vol_ma20 - 1）
  cross-sectional（橫截面）：
    rel_ret5               個股 5 日報酬 - 同日股票池均值（標準化後）

用法：
    # 產生 V4 processed 資料（不覆蓋舊 V2）
    python src/feature_engineer_v4.py \\
        --raw-dir data/raw_yahoo \\
        --processed-dir data/processed_yahoo_v4

    # 驗證
    python src/feature_engineer_v4.py \\
        --verify \\
        --processed-dir data/processed_yahoo_v4
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── 路徑設定 ─────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).resolve().parent.parent
RAW_DIR       = ROOT_DIR / "data" / "raw_yahoo"
PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4"

# ── 超參數 ────────────────────────────────────────────────────────────
FORWARD_DAYS   = 5      # 預測目標：未來 N 日
BUY_THRESHOLD  = 0.02   # 報酬率 >  +2% → Buy
SELL_THRESHOLD = -0.02  # 報酬率 < -2% → Sell
LABEL_MAP      = {0: "Sell", 1: "Hold", 2: "Buy"}
N_CLASSES      = 3

# ── Logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def display_path(path: Path) -> str:
    """Return a readable path for logs."""
    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


# ══════════════════════════════════════════════════════════════════════
# 技術指標計算（V2 原有）
# ══════════════════════════════════════════════════════════════════════

def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    for n in [5, 20, 60]:
        df[f"ma{n}"]       = df["close"].rolling(n).mean()
        df[f"close_ma{n}"] = df["close"] / df[f"ma{n}"] - 1
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    df["vol_ma5"]  = df["capacity"].rolling(5).mean()
    df["vol_ma20"] = df["capacity"].rolling(20).mean()
    df["vol_ratio"] = df["capacity"] / df["vol_ma20"].replace(0, np.nan)
    return df


def add_daily_return(df: pd.DataFrame) -> pd.DataFrame:
    df["daily_return"] = df["close"].pct_change()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta    = df["close"].diff()
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df[f"rsi{period}"] = 100 - (100 / (1 + rs))
    return df


def add_macd(
    df: pd.DataFrame,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    ema_fast    = df["close"].ewm(span=fast,   adjust=False).mean()
    ema_slow    = df["close"].ewm(span=slow,   adjust=False).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    df["macd"]        = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"]   = macd_line - signal_line
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    mid   = df["close"].rolling(period).mean()
    std   = df["close"].rolling(period).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    df["bb_mid"]   = mid
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    band_width     = (upper - lower).replace(0, np.nan)
    df["bb_pct"]   = (df["close"] - lower) / band_width
    return df


def add_kd(df: pd.DataFrame, period: int = 9, smooth: int = 3) -> pd.DataFrame:
    lowest  = df["low"].rolling(period).min()
    highest = df["high"].rolling(period).max()
    denom   = (highest - lowest).replace(0, np.nan)
    fast_k  = (df["close"] - lowest) / denom * 100
    df["kd_k"] = fast_k.ewm(span=smooth, adjust=False).mean()
    df["kd_d"] = df["kd_k"].ewm(span=smooth, adjust=False).mean()
    return df


# ══════════════════════════════════════════════════════════════════════
# 新增：動能 / 波動率 / 成交量變化（V4 新增 per-stock 特徵）
# ══════════════════════════════════════════════════════════════════════

def add_momentum_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """新增 V4 的 per-stock 動能與波動特徵。

    特徵說明：
        ret5       : 近 5 日報酬率（個股動能短期）
        ret10      : 近 10 日報酬率（個股動能中期）
        ret20      : 近 20 日報酬率（個股動能長期）
        vol20      : 近 20 日日報酬標準差（波動率）
        max_dd20   : 近 20 日最大回撤（風險指標）
        vol5_change: vol_ma5 / vol_ma20 - 1（量能加速 / 衰減）
    """
    # 動能
    df["ret5"]  = df["close"].pct_change(5)
    df["ret10"] = df["close"].pct_change(10)
    df["ret20"] = df["close"].pct_change(20)

    # 波動率
    df["vol20"] = df["daily_return"].rolling(20).std()

    # 近 20 日最大回撤
    roll_max         = df["close"].rolling(20).max()
    df["max_dd20"]   = (df["close"] - roll_max) / roll_max.replace(0, np.nan)

    # 成交量放量縮量
    df["vol5_change"] = df["vol_ma5"] / df["vol_ma20"].replace(0, np.nan) - 1

    return df


# ══════════════════════════════════════════════════════════════════════
# 標籤生成
# ══════════════════════════════════════════════════════════════════════

def add_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    future_close        = df["close"].shift(-FORWARD_DAYS)
    df["future_return"] = (future_close - df["close"]) / df["close"]
    conditions = [
        df["future_return"] > BUY_THRESHOLD,
        df["future_return"] < SELL_THRESHOLD,
    ]
    choices    = [2, 0]
    df["label"] = np.select(conditions, choices, default=1).astype(float)
    df.loc[df.index[-FORWARD_DAYS:], ["future_return", "label"]] = np.nan
    return df


# ══════════════════════════════════════════════════════════════════════
# 特徵欄位清單（V4 = 19 個）
# ══════════════════════════════════════════════════════════════════════

# V2 原有 12 個
_V2_FEATURE_COLS: list[str] = [
    "close_ma5", "close_ma20", "close_ma60",
    "vol_ratio",
    "daily_return",
    "rsi14",
    "macd", "macd_signal", "macd_hist",
    "bb_pct",
    "kd_k", "kd_d",
]

# V4 新增 7 個（其中 rel_ret5 是橫截面，由 cross_section_patch 填入）
_V4_NEW_COLS: list[str] = [
    "ret5", "ret10", "ret20",
    "vol20",
    "max_dd20",
    "vol5_change",
    "rel_ret5",      # 橫截面特徵，cross_section_patch 填入
]

FEATURE_COLS: list[str] = _V2_FEATURE_COLS + _V4_NEW_COLS  # 19 個


# ══════════════════════════════════════════════════════════════════════
# 單支股票完整處理流程
# ══════════════════════════════════════════════════════════════════════

def process_one(raw_path: Path) -> Optional[pd.DataFrame]:
    """讀取單支股票 Parquet，計算 per-stock 特徵與標籤（不含橫截面特徵）。

    注意：rel_ret5 此時填入 0.0 作為佔位，後續由 cross_section_patch() 更新。
    """
    try:
        df = pd.read_parquet(raw_path)
        df = df.sort_values("date").reset_index(drop=True)

        # V2 指標
        df = add_moving_averages(df)
        df = add_volume_features(df)
        df = add_daily_return(df)
        df = add_rsi(df)
        df = add_macd(df)
        df = add_bollinger_bands(df)
        df = add_kd(df)

        # V4 新增 per-stock 特徵（vol5_change 需要 vol_ma5 / vol_ma20，需先呼叫 add_volume_features）
        df = add_momentum_volatility(df)

        # 標籤
        df = add_label(df)

        # 橫截面特徵佔位（後續 cross_section_patch 會覆蓋）
        df["rel_ret5"] = 0.0

        # 移除 NaN（per-stock 指標暖機期 + 最後 N 筆）
        per_stock_cols = [c for c in FEATURE_COLS if c != "rel_ret5"]
        df = df.dropna(subset=per_stock_cols + ["label"]).reset_index(drop=True)
        df["label"] = df["label"].astype(int)

        return df

    except Exception as exc:
        log.error(f"  處理失敗 {raw_path.name}: {exc}")
        return None


# ══════════════════════════════════════════════════════════════════════
# 橫截面 Patch：計算 rel_ret5
# ══════════════════════════════════════════════════════════════════════

def cross_section_patch(processed_dir: Path) -> None:
    """計算橫截面相對強弱特徵 rel_ret5，並更新已儲存的 parquet。

    邏輯：
        1. 讀取所有 parquet，合併 date × ret5 欄位
        2. 對每個 date，計算 ret5 的均值與標準差
        3. rel_ret5 = (ret5 - date_mean_ret5) / (date_std_ret5 + ε)
        4. 將計算結果寫回各 parquet

    注意：若某日只有 1 檔股票（std=0），rel_ret5 = 0.0。
    """
    log.info("── 橫截面 Patch：計算 rel_ret5 ──")
    parquet_files = sorted(processed_dir.glob("*.parquet"))
    if not parquet_files:
        log.warning("找不到任何 processed parquet，跳過橫截面 patch")
        return

    # Step 1：收集 (stock_code, date, ret5) 對
    records: list[dict] = []
    for path in tqdm(parquet_files, desc="讀取 ret5", unit="支", ncols=80):
        df = pd.read_parquet(path, columns=["date", "ret5"])
        for _, row in df.iterrows():
            records.append({
                "stock_code": path.stem,
                "date": str(row["date"])[:10],
                "ret5": float(row["ret5"]),
            })

    all_df = pd.DataFrame(records)

    # Step 2：計算每日均值與標準差
    date_stats = (
        all_df.groupby("date")["ret5"]
        .agg(date_mean="mean", date_std="std")
        .reset_index()
    )
    date_stats["date_std"] = date_stats["date_std"].fillna(0.0)

    all_df = all_df.merge(date_stats, on="date", how="left")
    eps = 1e-8
    all_df["rel_ret5"] = (
        (all_df["ret5"] - all_df["date_mean"]) /
        (all_df["date_std"] + eps)
    )
    # clip 防止極端值
    all_df["rel_ret5"] = all_df["rel_ret5"].clip(-5.0, 5.0)
    all_df["date"] = all_df["date"].astype(str)

    # 建立 (code, date) → rel_ret5 的查詢字典
    lookup: dict[tuple[str, str], float] = {
        (row["stock_code"], row["date"]): row["rel_ret5"]
        for _, row in all_df.iterrows()
    }

    # Step 3：寫回各 parquet
    for path in tqdm(parquet_files, desc="寫回 rel_ret5", unit="支", ncols=80):
        code = path.stem
        df   = pd.read_parquet(path)
        date_strs = df["date"].astype(str).str[:10]
        df["rel_ret5"] = [
            lookup.get((code, d), 0.0)
            for d in date_strs
        ]
        df.to_parquet(path, index=False, engine="pyarrow")

    log.info("橫截面 rel_ret5 已更新至所有 parquet")


# ══════════════════════════════════════════════════════════════════════
# 批次處理 + class_weight 計算
# ══════════════════════════════════════════════════════════════════════

def compute_class_weights(label_counts: dict[int, int]) -> dict[int, float]:
    total = sum(label_counts.values())
    return {
        label: round(total / (N_CLASSES * count), 4)
        for label, count in label_counts.items()
    }


def engineer_all(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    """批次處理所有股票（per-stock 指標），接著執行橫截面 patch，最後輸出 class_weights.json。"""
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob("*.parquet"))
    if not raw_files:
        log.warning(f"找不到任何原始 Parquet 檔（{raw_dir}）")
        return

    log.info("=" * 60)
    log.info("Phase 2 V4 特徵工程開始（19 個特徵）")
    log.info(f"輸入目錄：{raw_dir}")
    log.info(f"輸出目錄：{processed_dir}")
    log.info(f"特徵數量：{len(FEATURE_COLS)}（含橫截面 rel_ret5）")
    log.info("=" * 60)

    global_label_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    success_count = 0
    failed_list: list[str] = []

    # ── Step 1：per-stock 計算 ────────────────────────────────────────
    pbar = tqdm(raw_files, desc="per-stock 特徵", unit="支", ncols=80, colour="green")
    for raw_path in pbar:
        code = raw_path.stem
        pbar.set_postfix({"股票": code, "完成": success_count})

        out_path = processed_dir / f"{code}.parquet"
        df = process_one(raw_path)

        if df is None:
            failed_list.append(code)
            continue

        df.to_parquet(out_path, index=False, engine="pyarrow")

        for label, cnt in df["label"].value_counts().items():
            global_label_counts[int(label)] += int(cnt)

        success_count += 1

    log.info(f"per-stock 特徵完成：{success_count} 支 / 失敗 {len(failed_list)} 支")

    # ── Step 2：橫截面 Patch ──────────────────────────────────────────
    cross_section_patch(processed_dir)

    # ── class_weight ──────────────────────────────────────────────────
    class_weights = compute_class_weights(global_label_counts)
    weights_out = {
        "label_map":      LABEL_MAP,
        "label_counts":   {str(k): v for k, v in global_label_counts.items()},
        "class_weights":  {str(k): v for k, v in class_weights.items()},
        "forward_days":   FORWARD_DAYS,
        "buy_threshold":  BUY_THRESHOLD,
        "sell_threshold": SELL_THRESHOLD,
        "feature_cols":   FEATURE_COLS,
        "n_features":     len(FEATURE_COLS),
    }
    weights_path = processed_dir / "class_weights.json"
    weights_path.write_text(
        json.dumps(weights_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── 摘要 ──────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info(f"完成！成功：{success_count} 支｜失敗：{len(failed_list)} 支")
    log.info(f"特徵欄位（{len(FEATURE_COLS)} 個）：{FEATURE_COLS}")
    log.info("標籤分佈：")
    total_labels = sum(global_label_counts.values())
    for label in [0, 1, 2]:
        cnt = global_label_counts[label]
        pct = cnt / total_labels * 100 if total_labels else 0
        w   = class_weights[label]
        log.info(f"  {LABEL_MAP[label]:4s} ({label})：{cnt:6d} 筆 ({pct:5.1f}%)  class_weight = {w:.4f}")
    log.info(f"class_weights 已儲存至：{display_path(weights_path)}")
    if failed_list:
        log.warning(f"失敗清單：{failed_list}")
    log.info("=" * 60)


# ══════════════════════════════════════════════════════════════════════
# 驗證模式
# ══════════════════════════════════════════════════════════════════════

def verify_all(processed_dir: Path = PROCESSED_DIR) -> None:
    """讀取已處理的 Parquet，顯示特徵統計與標籤分佈。"""
    processed_files = sorted(processed_dir.glob("*.parquet"))
    if not processed_files:
        log.warning(f"找不到任何已處理 Parquet（{processed_dir}）")
        return

    rows = []
    for path in processed_files:
        try:
            df = pd.read_parquet(path)
            label_counts = df["label"].value_counts().to_dict()
            present_cols = [c for c in FEATURE_COLS if c in df.columns]
            rows.append({
                "code":   path.stem,
                "total":  len(df),
                "Sell(0)": label_counts.get(0, 0),
                "Hold(1)": label_counts.get(1, 0),
                "Buy(2)":  label_counts.get(2, 0),
                "features": len(present_cols),
                "null%":   f"{df[present_cols].isnull().mean().mean():.1%}" if present_cols else "N/A",
            })
        except Exception as exc:
            log.error(f"  {path.name} 讀取失敗：{exc}")

    if rows:
        summary = pd.DataFrame(rows).set_index("code")
        print("\n" + summary.to_string())
        total_samples = summary["total"].sum()
        print(f"\n共 {len(rows)} 支，{total_samples} 筆，{len(FEATURE_COLS)} 個特徵")
        print(f"\n特徵列表：{FEATURE_COLS}")

    weights_path = processed_dir / "class_weights.json"
    if weights_path.exists():
        weights = json.loads(weights_path.read_text(encoding="utf-8"))
        print("\n── class_weights ──")
        for k, w in weights["class_weights"].items():
            name = LABEL_MAP[int(k)]
            cnt  = weights["label_counts"][k]
            print(f"  {name:4s}({k})：weight = {w:.4f}  count = {cnt}")
        if "n_features" in weights:
            print(f"\n特徵數：{weights['n_features']}")


# ══════════════════════════════════════════════════════════════════════
# 主程式
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 V4 特徵工程（19 個特徵）")
    parser.add_argument("--verify", action="store_true", help="只顯示統計，不重新計算")
    parser.add_argument("--raw-dir",       type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    if args.verify:
        verify_all(args.processed_dir)
    else:
        engineer_all(args.raw_dir, args.processed_dir)
