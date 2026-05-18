"""
Phase 2：特徵工程
================
讀取 data/raw/*.parquet → 計算技術指標 → 生成 3 類標籤 → 儲存至 data/processed/

標籤策略：分類（方案 A：class_weight）
    Buy  (2)：未來 5 日累計報酬率 >  +2%
    Hold (1)：-2% ≤ 未來 5 日累計報酬率 ≤ +2%
    Sell (0)：未來 5 日累計報酬率 < -2%

不平衡處理：計算 class_weight 供 CrossEntropyLoss 使用（不做過採樣）

用法：
    python src/feature_engineer.py           # 處理所有股票
    python src/feature_engineer.py --verify  # 只顯示統計摘要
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
ROOT_DIR       = Path(__file__).resolve().parent.parent
RAW_DIR        = ROOT_DIR / "data" / "raw"
PROCESSED_DIR  = ROOT_DIR / "data" / "processed"
WEIGHTS_PATH   = PROCESSED_DIR / "class_weights.json"

# ── 超參數 ────────────────────────────────────────────────────────────
FORWARD_DAYS   = 5      # 預測目標：未來 N 日
BUY_THRESHOLD  = 0.02   # 報酬率 >  +2% → Buy
SELL_THRESHOLD = -0.02  # 報酬率< -2% → Sell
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
    """Return a readable path for logs, falling back when it is relative."""

    try:
        return str(path.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


# ══════════════════════════════════════════════════════════════════════
# 技術指標計算
# ══════════════════════════════════════════════════════════════════════

def add_moving_averages(df: pd.DataFrame) -> pd.DataFrame:
    """計算 MA5 / MA20 / MA60 及與收盤價的比值（相對位置）。"""
    for n in [5, 20, 60]:
        df[f"ma{n}"]       = df["close"].rolling(n).mean()
        df[f"close_ma{n}"] = df["close"] / df[f"ma{n}"] - 1  # 偏離度
    return df


def add_volume_features(df: pd.DataFrame) -> pd.DataFrame:
    """計算成交量移動平均與相對強度。

    注意：原始欄位名稱為 capacity（成交股數），而非 volume。
    """
    df["vol_ma5"]  = df["capacity"].rolling(5).mean()
    df["vol_ma20"] = df["capacity"].rolling(20).mean()
    # 避免除以零
    df["vol_ratio"] = df["capacity"] / df["vol_ma20"].replace(0, np.nan)
    return df


def add_daily_return(df: pd.DataFrame) -> pd.DataFrame:
    """計算每日漲跌幅（%）。"""
    df["daily_return"] = df["close"].pct_change()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """計算 RSI（Wilder's smoothed EMA 版本）。

    Args:
        df: 含 close 欄位的 DataFrame
        period: RSI 週期，預設 14

    Returns:
        加入 rsi14 欄位的 DataFrame
    """
    delta = df["close"].diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    # 使用 Wilder's smoothing（adjust=False 模擬 RMA）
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
    """計算 MACD、Signal 線與 Histogram。

    Args:
        df: 含 close 欄位的 DataFrame
        fast: 快線 EMA 週期，預設 12
        slow: 慢線 EMA 週期，預設 26
        signal: 信號線 EMA 週期，預設 9

    Returns:
        加入 macd / macd_signal / macd_hist 欄位的 DataFrame
    """
    ema_fast    = df["close"].ewm(span=fast,   adjust=False).mean()
    ema_slow    = df["close"].ewm(span=slow,   adjust=False).mean()
    macd_line   = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    df["macd"]        = macd_line
    df["macd_signal"] = signal_line
    df["macd_hist"]   = macd_line - signal_line
    return df


def add_bollinger_bands(df: pd.DataFrame, period: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """計算布林通道中軌、上軌、下軌與 %B（位置百分位）。

    Args:
        df: 含 close 欄位的 DataFrame
        period: 移動平均週期，預設 20
        n_std: 標準差倍數，預設 2

    Returns:
        加入 bb_mid / bb_upper / bb_lower / bb_pct 欄位的 DataFrame
    """
    mid   = df["close"].rolling(period).mean()
    std   = df["close"].rolling(period).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    df["bb_mid"]   = mid
    df["bb_upper"] = upper
    df["bb_lower"] = lower
    # %B：收盤價在布林通道的相對位置（0=下軌，1=上軌）
    band_width = (upper - lower).replace(0, np.nan)
    df["bb_pct"] = (df["close"] - lower) / band_width
    return df


def add_kd(df: pd.DataFrame, period: int = 9, smooth: int = 3) -> pd.DataFrame:
    """計算 KD 隨機指標（Stochastic Oscillator）。

    Args:
        df: 含 high / low / close 欄位的 DataFrame
        period: 週期（預設 9）
        smooth: K/D 平滑週期（預設 3）

    Returns:
        加入 kd_k / kd_d 欄位的 DataFrame
    """
    lowest  = df["low"].rolling(period).min()
    highest = df["high"].rolling(period).max()
    denom   = (highest - lowest).replace(0, np.nan)
    fast_k  = (df["close"] - lowest) / denom * 100
    df["kd_k"] = fast_k.ewm(span=smooth, adjust=False).mean()
    df["kd_d"] = df["kd_k"].ewm(span=smooth, adjust=False).mean()
    return df


# ══════════════════════════════════════════════════════════════════════
# 標籤生成
# ══════════════════════════════════════════════════════════════════════

def add_label(
    df: pd.DataFrame,
    forward_days: int = FORWARD_DAYS,
    buy_thr: float   = BUY_THRESHOLD,
    sell_thr: float  = SELL_THRESHOLD,
) -> pd.DataFrame:
    """生成未來 N 日累計報酬率及 3 類標籤。

    標籤定義：
        2 (Buy) ：future_return > buy_thr
        1 (Hold)：sell_thr ≤ future_return ≤ buy_thr
        0 (Sell)：future_return < sell_thr

    注意：最後 N 筆資料因無未來價格，標籤為 NaN，後續會被移除。

    Args:
        df: 含 close 欄位且按日期升序排列的 DataFrame
        forward_days: 預測天數，預設 5
        buy_thr: 買進閾值，預設 +2%
        sell_thr: 賣出閾值，預設 -2%

    Returns:
        加入 future_return / label 欄位的 DataFrame
    """
    df = df.copy()
    future_close          = df["close"].shift(-forward_days)
    df["future_return"]   = (future_close - df["close"]) / df["close"]

    conditions = [
        df["future_return"] > buy_thr,
        df["future_return"] < sell_thr,
    ]
    choices = [2, 0]
    df["label"] = np.select(conditions, choices, default=1).astype(float)
    # 最後 N 筆（無未來資料）設為 NaN
    df.loc[df.index[-forward_days:], ["future_return", "label"]] = np.nan
    return df


# ══════════════════════════════════════════════════════════════════════
# 單支股票完整處理流程
# ══════════════════════════════════════════════════════════════════════

FEATURE_COLS: list[str] = [
    # 價格相對位置
    "close_ma5", "close_ma20", "close_ma60",
    # 量能
    "vol_ratio",
    # 動能
    "daily_return",
    # RSI
    "rsi14",
    # MACD
    "macd", "macd_signal", "macd_hist",
    # 布林通道
    "bb_pct",
    # KD
    "kd_k", "kd_d",
]


def process_one(raw_path: Path) -> Optional[pd.DataFrame]:
    """讀取單支股票的原始 Parquet，計算所有特徵與標籤。

    Args:
        raw_path: 原始 Parquet 檔案路徑

    Returns:
        處理完畢的 DataFrame（已移除 NaN 行），失敗時回傳 None
    """
    try:
        df = pd.read_parquet(raw_path)
        df = df.sort_values("date").reset_index(drop=True)

        # 計算技術指標
        df = add_moving_averages(df)
        df = add_volume_features(df)
        df = add_daily_return(df)
        df = add_rsi(df)
        df = add_macd(df)
        df = add_bollinger_bands(df)
        df = add_kd(df)

        # 生成標籤
        df = add_label(df)

        # 移除 NaN（指標暖機期 + 最後 N 筆）
        df = df.dropna(subset=FEATURE_COLS + ["label"]).reset_index(drop=True)
        df["label"] = df["label"].astype(int)

        return df

    except Exception as exc:
        log.error(f"  處理失敗 {raw_path.name}: {exc}")
        return None


# ══════════════════════════════════════════════════════════════════════
# 批次處理 + class_weight 計算
# ══════════════════════════════════════════════════════════════════════

def compute_class_weights(label_counts: dict[int, int]) -> dict[int, float]:
    """以 sklearn 公式計算 class_weight（balanced）。

    weight_i = total / (n_classes * count_i)

    Args:
        label_counts: {label: count} 字典

    Returns:
        {label: weight} 字典（浮點數，已四捨五入至 4 位小數）
    """
    total  = sum(label_counts.values())
    return {
        label: round(total / (N_CLASSES * count), 4)
        for label, count in label_counts.items()
    }


def engineer_all(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> None:
    """批次處理所有股票並輸出 class_weights.json。"""
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(raw_dir.glob("*.parquet"))
    if not raw_files:
        log.warning(f"找不到任何原始 Parquet 檔（{raw_dir}）")
        return

    log.info("=" * 60)
    log.info("Phase 2 特徵工程開始")
    log.info(f"輸入目錄：{raw_dir}")
    log.info(f"輸出目錄：{processed_dir}")
    log.info(f"標籤策略：3 類分類（Buy/Hold/Sell，閾值 ±{BUY_THRESHOLD*100:.0f}%，{FORWARD_DAYS} 日）")
    log.info(f"不平衡策略：class_weight（方案 A）")
    log.info("=" * 60)

    global_label_counts: dict[int, int] = {0: 0, 1: 0, 2: 0}
    success_count = 0
    failed_list: list[str] = []

    pbar = tqdm(raw_files, desc="特徵工程", unit="支", ncols=80, colour="green")
    for raw_path in pbar:
        code = raw_path.stem
        pbar.set_postfix({"股票": code, "完成": success_count})

        out_path = processed_dir / f"{code}.parquet"
        df = process_one(raw_path)

        if df is None:
            failed_list.append(code)
            continue

        df.to_parquet(out_path, index=False, engine="pyarrow")

        # 累計標籤分佈
        for label, cnt in df["label"].value_counts().items():
            global_label_counts[int(label)] += int(cnt)

        success_count += 1

    # ── class_weight ──────────────────────────────────────────────────
    class_weights = compute_class_weights(global_label_counts)

    weights_out = {
        "label_map":      LABEL_MAP,
        "label_counts":   {str(k): v for k, v in global_label_counts.items()},
        "class_weights":  {str(k): v for k, v in class_weights.items()},
        "forward_days":   FORWARD_DAYS,
        "buy_threshold":  BUY_THRESHOLD,
        "sell_threshold": SELL_THRESHOLD,
    }
    weights_path = processed_dir / "class_weights.json"
    weights_path.write_text(
        json.dumps(weights_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── 摘要 ──────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info(f"完成！成功：{success_count} 支｜失敗：{len(failed_list)} 支")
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
            rows.append({
                "code":   path.stem,
                "total":  len(df),
                "Sell(0)": label_counts.get(0, 0),
                "Hold(1)": label_counts.get(1, 0),
                "Buy(2)":  label_counts.get(2, 0),
                "features": len(FEATURE_COLS),
                "null%":   f"{df[FEATURE_COLS].isnull().mean().mean():.1%}",
            })
        except Exception as exc:
            log.error(f"  {path.name} 讀取失敗：{exc}")

    if rows:
        summary = pd.DataFrame(rows).set_index("code")
        print("\n" + summary.to_string())
        print(f"\n共 {len(rows)} 支，{summary['total'].sum()} 筆，{len(FEATURE_COLS)} 個特徵")

    weights_path = processed_dir / "class_weights.json"
    if weights_path.exists():
        weights = json.loads(weights_path.read_text(encoding="utf-8"))
        print("\n── class_weights ──")
        for k, w in weights["class_weights"].items():
            name = LABEL_MAP[int(k)]
            cnt  = weights["label_counts"][k]
            print(f"  {name:4s}({k})：weight = {w:.4f}  count = {cnt}")


# ══════════════════════════════════════════════════════════════════════
# 主程式
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 2 特徵工程")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="只顯示已處理資料的統計，不重新計算",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DIR,
        help="原始 Parquet 輸入目錄",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=PROCESSED_DIR,
        help="特徵工程輸出目錄",
    )
    args = parser.parse_args()

    if args.verify:
        verify_all(args.processed_dir)
    else:
        engineer_all(args.raw_dir, args.processed_dir)
