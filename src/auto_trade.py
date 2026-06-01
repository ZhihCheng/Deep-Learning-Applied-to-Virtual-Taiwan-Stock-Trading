"""
Phase 5：自動交易 — 模型推論 → 持倉差異計算 → 風控 → 下單
===========================================================

流程：
    1. 讀取帳號（.env 或環境變數）
    2. [選用] --auto-refresh：根據現在台北時間自動判斷資料截止日，
       更新 raw Yahoo 日線並重算 19 特徵後再執行推論。
       時間規則：
         - 09:00 前（盤前）→ 使用前一個交易日收盤資料
         - 09:00 ~ 16:00（盤中）→ 使用前一個交易日（今日尚未收盤）
         - 16:00 後（收盤後）→ 使用今日收盤資料
    3. 查詢目前持倉 (Get_Normalized_User_Stocks)
    4. 查詢帳戶資金 (Get_User_Account_Summary)
    5. 執行 rank_latest 推論 → 取得 Top-K 候選清單
    6. 計算目標持倉 vs 目前持倉差異：
       - 需賣出：目前持有但不在 Top-K 的股票
       - 需買入：Top-K 中尚未持有的股票
    7. 風控檢查：
       - 候選股數量不足 → 不交易
       - 帳戶可用餘額不足 → 跳過
       - 個股最大部位限制
    8. 委託價計算
       - V5：Stage 2 模型預測下一日 low/high
       - fallback：最新日線/盤中 low/high
    9. 先送賣單（釋放資金），再送買單
   10. 輸出交易日誌

用法（預設 dry-run，不送單）：
    conda run --no-capture-output -n stock python src/auto_trade.py \\
        --model-path models/v5_stage1_ranker_1000_v54_risk_10y_current.pt \\
        --top-k 5 --min-score 1.25 --max-stale-days 0 \\
        --rebalance-budget 100000000

開盤前自動更新資料並 dry-run（推薦的每日使用方式）：
    conda run --no-capture-output -n stock python src/auto_trade.py \\
        --auto-refresh \\
        --model-path models/v5_stage1_ranker_1000_v54_risk_10y_current.pt \\
        --top-k 5 --min-score 1.25 --max-stale-days 0 \\
        --rebalance-budget 100000000

確認後真正送單：
    conda run --no-capture-output -n stock python src/auto_trade.py \\
        --auto-refresh --execute \\
        --model-path models/v5_stage1_ranker_1000_v54_risk_10y_current.pt \\
        --top-k 5 --min-score 1.25 --max-stale-days 0 \\
        --rebalance-budget 100000000
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))
sys.path.insert(0, str(ROOT_DIR))

from stock_api.core import (  # noqa: E402
    Buy_Stock,
    Get_Normalized_User_Stocks,
    Get_User_Account_Summary,
    Sell_Stock,
    UserHolding,
)

RAW_DIR       = ROOT_DIR / "data" / "raw_yahoo_1000_10y"
REPORT_DIR    = ROOT_DIR / "reports"
LOG_DIR       = REPORT_DIR
DEFAULT_PRICE_MODEL_PATH = ROOT_DIR / "models" / "v5_price_range.pt"
DEFAULT_STAGE1_MODEL_PATH = ROOT_DIR / "models" / "v5_stage1_ranker_1000_v54_risk_10y_current.pt"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v54_1000_10y"
DEFAULT_PRICE_PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4_1000_10y"
DEFAULT_STOCK_FILE       = ROOT_DIR / "Taiwan_Stock_Universe_1000.md"
DEFAULT_DATA_START_DATE  = "2016-01-01"
DEFAULT_REBALANCE_BUDGET = 100_000_000
EXECUTE_PROFILES = ("baseline", "conservative")
TAIPEI_TZ                = ZoneInfo("Asia/Taipei")

# 台股交易時段定義（台北時間）
_MARKET_OPEN_HOUR  = 9    # 09:00 開盤
_MARKET_CLOSE_HOUR = 16   # 16:00 後視為收盤資料已定案

# 虛擬平台交易成本
COMMISSION_RATE = 0.001425   # 手續費 0.1425%（買賣皆收）
MIN_COMMISSION  = 20         # 最低手續費 20 元
TAX_RATE        = 0.003      # 證交稅 0.3%（僅賣出）
LOT_SIZE        = 1000       # 1 張 = 1000 股

# 價格跳動單位（台股合法報價）
TICK_TABLE = [
    (10,    0.01),
    (50,    0.05),
    (100,   0.10),
    (500,   0.50),
    (1000,  1.00),
    (float("inf"), 5.00),
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# 資料截止日期判斷與自動更新
# ══════════════════════════════════════════════════════════════════════

def resolve_data_cutoff_date(now: datetime | None = None) -> str:
    """根據目前台北時間，判斷應使用哪一天的收盤資料作為截止日。

    規則：
        - 09:00 前（盤前）  → 使用「昨日」（前一個自然日，跳過週末）
        - 09:00 ~ 16:00     → 使用「昨日」（今日尚在盤中，資料未定案）
        - 16:00 後（收盤後）→ 使用「今日」

    週末處理：若計算結果落在週六/週日，自動往前退至週五。

    Returns:
        YYYY-MM-DD 格式的截止日字串。
    """
    if now is None:
        now = datetime.now(TAIPEI_TZ)

    # 決定基準日
    if now.hour < _MARKET_CLOSE_HOUR:  # 16:00 前，包含盤前與盤中
        base_date = now.date() - timedelta(days=1)
    else:  # 16:00 後，今日資料已定案
        base_date = now.date()

    # 若落在週末，退到週五
    while base_date.weekday() >= 5:  # 5=Saturday, 6=Sunday
        base_date -= timedelta(days=1)

    return base_date.isoformat()


def refresh_raw_data(
    raw_dir: Path,
    stock_file: Path,
    start_date: str,
    end_date: str,
    retries: int = 4,
) -> None:
    """更新 raw_yahoo_1000 目錄中的日線 parquet 至指定截止日。

    直接呼叫 yahoo_history_collector 的核心邏輯，不透過 subprocess。
    """
    from yahoo_history_collector import fetch_yahoo_daily  # noqa: E402
    from stock_pool import load_target_stock_pool, DEFAULT_SYMBOL_MAP  # noqa: E402
    from tqdm import tqdm  # noqa: E402

    log.info("[AutoRefresh] 更新原始日線資料 → %s（截止 %s）", raw_dir, end_date)
    entries = load_target_stock_pool(stock_file, DEFAULT_SYMBOL_MAP, require_yahoo=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    success, failed = 0, 0
    pbar = tqdm(entries, desc="AutoRefresh 日線更新", unit="股", ncols=80, dynamic_ncols=True)
    for entry in pbar:
        pbar.set_postfix({"代號": entry.code, "成功": success, "失敗": failed})
        try:
            df = fetch_yahoo_daily(entry, start_date, end_date, retries)
            out_path = raw_dir / f"{entry.code}.parquet"
            df.to_parquet(out_path, index=False, engine="pyarrow")
            success += 1
        except Exception as exc:
            log.warning("[AutoRefresh] %s 下載失敗：%s", entry.code, exc)
            failed += 1
    pbar.close()

    log.info("[AutoRefresh] 原始資料更新完成：成功 %d 支 / 失敗 %d 支", success, failed)


def refresh_features(
    raw_dir: Path,
    processed_dir: Path,
) -> None:
    """重新計算 V4/V5.4 特徵並更新 processed parquet 目錄。

    直接呼叫 feature_engineer_v4 的核心邏輯，不透過 subprocess。
    """
    from feature_engineer_v4 import engineer_all  # noqa: E402

    log.info("[AutoRefresh] 重算 V4/V5.4 特徵 raw=%s → processed=%s", raw_dir, processed_dir)
    engineer_all(raw_dir=raw_dir, processed_dir=processed_dir)
    log.info("[AutoRefresh] 特徵重算完成")


def auto_refresh_data(
    raw_dir: Path,
    processed_dir: Path,
    stock_file: Path,
    start_date: str,
    cutoff_date: str | None = None,
) -> str:
    """判斷截止日並依序執行 raw 更新 → 特徵重算，回傳實際使用的截止日。"""
    if cutoff_date is None:
        cutoff_date = resolve_data_cutoff_date()

    now_str = datetime.now(TAIPEI_TZ).strftime("%Y-%m-%d %H:%M:%S %Z")
    log.info("[AutoRefresh] 現在時間：%s", now_str)
    log.info("[AutoRefresh] 資料截止日：%s", cutoff_date)

    refresh_raw_data(
        raw_dir=raw_dir,
        stock_file=stock_file,
        start_date=start_date,
        end_date=cutoff_date,
    )
    refresh_features(raw_dir=raw_dir, processed_dir=processed_dir)
    return cutoff_date


# ══════════════════════════════════════════════════════════════════════
# 價格工具
# ══════════════════════════════════════════════════════════════════════

def _tick_size(price: float) -> float:
    """Return the legal tick size for a given price."""
    for limit, tick in TICK_TABLE:
        if price < limit:
            return tick
    return 5.0


def floor_price(price: float) -> float:
    """向下取至合法報價（買入委託）。"""
    tick = _tick_size(price)
    return math.floor(price / tick) * tick


def ceil_price(price: float) -> float:
    """向上取至合法報價（賣出委託）。"""
    tick = _tick_size(price)
    return math.ceil(price / tick) * tick


def estimate_buy_cost(price_per_share: float, shares: int) -> float:
    """估算買入總成本（含手續費）。"""
    principal  = price_per_share * shares
    commission = max(principal * COMMISSION_RATE, MIN_COMMISSION)
    return principal + commission


def estimate_sell_proceeds(price_per_share: float, shares: int) -> float:
    """估算賣出實得金額（扣手續費＋稅）。"""
    principal  = price_per_share * shares
    commission = max(principal * COMMISSION_RATE, MIN_COMMISSION)
    tax        = principal * TAX_RATE
    return principal - commission - tax


def holding_to_log_row(holding: UserHolding) -> dict[str, Any]:
    """Serialize a normalized holding for JSON logs."""

    return {
        "stock_code": holding.stock_code,
        "stock_name": holding.stock_name,
        "shares": holding.shares,
        "average_price": holding.average_price,
    }


def query_account_snapshot(account: str, password: str, label: str) -> dict[str, Any]:
    """Query holdings and cash summary for audit logging."""

    snapshot: dict[str, Any] = {
        "label": label,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "holdings": [],
        "account_summary": {},
        "errors": [],
    }

    try:
        holdings = Get_Normalized_User_Stocks(account, password)
        snapshot["holdings"] = [holding_to_log_row(h) for h in holdings]
    except Exception as exc:
        snapshot["errors"].append({
            "source": "Get_Normalized_User_Stocks",
            "error": f"{type(exc).__name__}: {exc}",
        })

    try:
        snapshot["account_summary"] = Get_User_Account_Summary(account, password)
    except Exception as exc:
        snapshot["errors"].append({
            "source": "Get_User_Account_Summary",
            "error": f"{type(exc).__name__}: {exc}",
        })

    return snapshot


# ══════════════════════════════════════════════════════════════════════
# 取得最新日線 high / low
# ══════════════════════════════════════════════════════════════════════

def _yahoo_ticker(code: str) -> str:
    """轉換台股代號為 Yahoo Finance ticker（例：2330 → 2330.TW，6488 → 6488.TWO）。

    查詢邏輯（依 stock_api/stock_symbol_map.json 的 type 欄位）：
        TWSE / ETF → {code}.TW
        OTC        → {code}.TWO
        ESB        → {code}.TWO（興櫃，Yahoo 掛 .TWO）
        找不到     → fallback {code}.TW
    """
    from stock_api.symbols import get_stock_info  # noqa: E402
    try:
        info = get_stock_info(code)
        market = str(info.get("type", ""))
    except (ValueError, KeyError):
        market = ""
    if market in {"OTC", "ESB"}:
        return f"{code}.TWO"
    return f"{code}.TW"



def get_latest_ohlc(code: str, use_intraday: bool = False) -> dict[str, float | None]:
    """取得最新日線（或盤中）high / low / close。

    使用 yf.Ticker.history()（而非 yf.download）避免新版 yfinance MultiIndex 欄位問題。
    """
    ticker_sym = _yahoo_ticker(code)
    try:
        ticker = yf.Ticker(ticker_sym)
        if use_intraday:
            hist = ticker.history(period="1d", interval="1m")
            if hist.empty:
                raise ValueError("盤中資料為空")
            return {
                "high":  float(hist["High"].max()),
                "low":   float(hist["Low"].min()),
                "close": float(hist["Close"].iloc[-1]),
                "source": "intraday_1m",
            }
        else:
            hist = ticker.history(period="5d", interval="1d")
            if hist.empty:
                raise ValueError("日線資料為空")
            latest = hist.iloc[-1]
            return {
                "high":  float(latest["High"]),
                "low":   float(latest["Low"]),
                "close": float(latest["Close"]),
                "source": "daily",
            }
    except Exception as exc:
        log.warning(f"  {code} OHLC 取得失敗：{exc}")
        return {"high": None, "low": None, "close": None, "source": "error"}


def get_v5_price_predictions(
    model_path: Path,
    raw_dir: Path,
    processed_dir: Path | None,
    stock_codes: set[str],
) -> dict[str, dict[str, Any]]:
    """Predict next-day low/high for selected codes with the V5 Stage 2 model."""

    if not stock_codes:
        return {}

    import torch
    from predict_price_range import latest_price_range_rows  # noqa: E402
    from train_price_range import load_price_checkpoint  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, checkpoint = load_price_checkpoint(model_path, device)
    resolved_processed_dir = processed_dir
    if resolved_processed_dir is None:
        ckpt_pdir = checkpoint.get("processed_dir")
        resolved_processed_dir = (
            Path(ckpt_pdir)
            if ckpt_pdir
            else DEFAULT_PRICE_PROCESSED_DIR
        )
    if not resolved_processed_dir.is_absolute():
        resolved_processed_dir = ROOT_DIR / resolved_processed_dir
    if not resolved_processed_dir.exists() and DEFAULT_PRICE_PROCESSED_DIR.exists():
        log.warning(
            "Stage 2 checkpoint processed_dir 不存在：%s；改用 10y baseline：%s",
            resolved_processed_dir,
            DEFAULT_PRICE_PROCESSED_DIR,
        )
        resolved_processed_dir = DEFAULT_PRICE_PROCESSED_DIR

    rows, issues, _ = latest_price_range_rows(
        raw_dir=raw_dir,
        processed_dir=resolved_processed_dir,
        model_path=model_path,
        stock_codes=stock_codes,
    )
    if issues:
        log.warning("V5 Stage 2 有 %d 檔價格預測失敗，將對該檔 fallback 至 Yahoo OHLC", len(issues))
    predictions = {str(row["stock_code"]): row for row in rows}
    log.info("V5 Stage 2 價格預測成功：%d / %d 檔", len(predictions), len(stock_codes))
    return predictions


def prediction_price_reference(
    code: str,
    side: str,
    price_predictions: dict[str, dict[str, Any]] | None,
) -> dict[str, Any] | None:
    """Return a V5 predicted order-price reference for BUY/SELL if available."""

    if not price_predictions:
        return None
    prediction = price_predictions.get(code)
    if not prediction:
        return None

    if side == "BUY":
        raw_price = prediction.get("pred_next_low")
        source = "v5_price_model_next_low"
        order_price = floor_price(float(raw_price)) if raw_price is not None else None
    elif side == "SELL":
        raw_price = prediction.get("pred_next_high")
        source = "v5_price_model_next_high"
        order_price = ceil_price(float(raw_price)) if raw_price is not None else None
    else:
        raise ValueError(f"未知 side：{side}")

    if order_price is None or order_price <= 0:
        return None
    return {
        "order_price": order_price,
        "ohlc_source": source,
        "price_reference": {
            "stage": "v5_stage2",
            "latest_date": prediction.get("latest_date"),
            "close": prediction.get("close"),
            "pred_next_low": prediction.get("pred_next_low"),
            "pred_next_high": prediction.get("pred_next_high"),
            "pred_next_low_return": prediction.get("pred_next_low_return"),
            "pred_next_high_return": prediction.get("pred_next_high_return"),
        },
    }



# ══════════════════════════════════════════════════════════════════════
# 推論：rank_latest wrapper
# ══════════════════════════════════════════════════════════════════════

def get_top_k_candidates(
    model_path: Path,
    top_k: int,
    candidate_pool_size: int | None,
    min_score: float | None,
    max_stale_days: int | None,
    raw_dir: Path,
    processed_dir: Path | None,
) -> list[dict[str, Any]]:
    """呼叫 rank_latest 邏輯，回傳通過門檻的 Top-K 候選清單。"""
    import torch
    from rank_latest import latest_rank_rows  # noqa: E402
    from train_ranker import load_checkpoint   # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, checkpoint = load_checkpoint(model_path, device)

    # 解析 processed_dir
    _processed_dir = processed_dir
    if _processed_dir is None:
        ckpt_pdir = checkpoint.get("processed_dir")
        _processed_dir = Path(ckpt_pdir) if ckpt_pdir else DEFAULT_PROCESSED_DIR
    if not _processed_dir.is_absolute():
        _processed_dir = ROOT_DIR / _processed_dir

    rows, issues, _ = latest_rank_rows(raw_dir, _processed_dir, model_path)

    if issues:
        log.warning(f"  {len(issues)} 檔推論失敗，將跳過")

    # 計算最新日期
    latest_date_max = max((r["latest_date"] for r in rows), default=None)
    min_allowed_date = None
    if latest_date_max is not None and max_stale_days is not None:
        min_allowed_date = (
            pd.Timestamp(latest_date_max) - pd.Timedelta(days=max_stale_days)
        ).date().isoformat()

    pool_size = max(top_k, candidate_pool_size or top_k)
    candidates = []
    for row in rows:
        passes_score = (min_score is None or row["predicted_return_score"] >= min_score)
        passes_fresh = (min_allowed_date is None or row["latest_date"] >= min_allowed_date)
        if passes_score and passes_fresh:
            candidates.append(row)
        if len(candidates) >= pool_size:
            break

    log.info(
        "候選池：%d 檔（top_k=%d, candidate_pool_size=%s, min_score=%s, max_stale_days=%s）",
        len(candidates),
        top_k,
        candidate_pool_size,
        min_score,
        max_stale_days,
    )
    for c in candidates:
        log.info(f"  Rank {c['rank']:3d}  {c['stock_code']}  score={c['predicted_return_score']:.4f}  date={c['latest_date']}")
    return candidates


def _finite_candidate_float(candidate: dict[str, Any], key: str) -> float | None:
    """Return a finite float from a candidate row, or None when missing."""

    value = candidate.get(key)
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value_float):
        return None
    return value_float


def candidate_trade_gate_reasons(
    candidate: dict[str, Any],
    *,
    min_vol_ma20: float,
    min_volume_percentile: float,
    max_entry_vol20: float | None,
) -> list[str]:
    """Return live candidate rejection reasons using V5.5-compatible gates."""

    reasons: list[str] = []
    if min_vol_ma20 > 0:
        vol_ma20 = _finite_candidate_float(candidate, "vol_ma20")
        if vol_ma20 is None or vol_ma20 < min_vol_ma20:
            reasons.append("low_vol_ma20")

    if min_volume_percentile > 0:
        volume_percentile = _finite_candidate_float(candidate, "vol_ratio_pct")
        if volume_percentile is None or volume_percentile < min_volume_percentile:
            reasons.append("low_volume_percentile")

    if max_entry_vol20 is not None:
        vol20 = _finite_candidate_float(candidate, "vol20")
        if vol20 is None or vol20 > max_entry_vol20:
            reasons.append("high_entry_vol20")

    return reasons


def filter_trade_gate_candidates(
    candidates: list[dict[str, Any]],
    *,
    min_vol_ma20: float,
    min_volume_percentile: float,
    max_entry_vol20: float | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter already-selected Top-K candidates with optional live trade gates."""

    gate_active = (
        min_vol_ma20 > 0
        or min_volume_percentile > 0
        or max_entry_vol20 is not None
    )
    summary: dict[str, Any] = {
        "active": gate_active,
        "input_count": len(candidates),
        "passed_count": len(candidates),
        "rejected_count": 0,
        "reason_counts": {},
    }
    if not gate_active:
        return candidates, summary

    passed: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}
    for candidate in candidates:
        reasons = candidate_trade_gate_reasons(
            candidate,
            min_vol_ma20=min_vol_ma20,
            min_volume_percentile=min_volume_percentile,
            max_entry_vol20=max_entry_vol20,
        )
        candidate["trade_gate_reasons"] = reasons
        if not reasons:
            passed.append(candidate)
            continue
        for reason in reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        log.info(
            "Trade gate rejected %s: %s",
            candidate.get("stock_code"),
            ",".join(reasons),
        )

    summary.update(
        {
            "passed_count": len(passed),
            "rejected_count": len(candidates) - len(passed),
            "reason_counts": reason_counts,
        }
    )
    log.info(
        "Trade gate: %d passed / %d rejected (%s)",
        summary["passed_count"],
        summary["rejected_count"],
        reason_counts,
    )
    return passed, summary


def apply_execute_profile(args: argparse.Namespace) -> None:
    """Apply named live-trading profile defaults without changing baseline mode."""

    if args.execute_profile != "conservative":
        return

    if args.min_score == 1.25:
        args.min_score = 0.8
    if args.candidate_pool_size is None:
        args.candidate_pool_size = 10
    if args.hold_pool_size is None:
        args.hold_pool_size = max(args.top_k, args.candidate_pool_size or args.top_k)
    if args.min_volume_percentile == 0.0:
        args.min_volume_percentile = 0.3
    if args.max_entry_vol20 is None:
        args.max_entry_vol20 = 0.04
    if args.max_rebalance_sells is None:
        args.max_rebalance_sells = 1
    if args.max_rebalance_buys is None:
        args.max_rebalance_buys = 1
    if args.max_total_positions is None:
        args.max_total_positions = args.top_k
    if args.max_position_value == 20_000_000:
        args.max_position_value = 15_000_000


def _holding_notional_value(holding: UserHolding) -> float:
    """Estimate current holding size from average cost for stable sell ordering."""

    if holding.average_price is None:
        return 0.0
    try:
        average_price = float(holding.average_price)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(average_price):
        return 0.0
    return average_price * holding.shares * LOT_SIZE


# ══════════════════════════════════════════════════════════════════════
# 主要交易邏輯
# ══════════════════════════════════════════════════════════════════════

def plan_trades(
    candidates: list[dict[str, Any]],
    holdings: list[UserHolding],
    available_balance: float,
    rebalance_budget: float,
    max_position_value: float,
    use_intraday: bool,
    price_predictions: dict[str, dict[str, Any]] | None = None,
    keep_candidates: list[dict[str, Any]] | None = None,
    max_sell_orders: int | None = None,
    max_buy_orders: int | None = None,
    max_total_positions: int | None = None,
) -> dict[str, Any]:
    """計算需要賣出與買入的股票清單，回傳交易計畫。"""

    target_codes  = {c["stock_code"] for c in candidates}
    keep_codes = {c["stock_code"] for c in (keep_candidates or candidates)}
    holding_codes = {h.stock_code: h for h in holdings}

    # ── 賣出計畫：持有但不在 keep pool 的股票 ───────────────────────
    sell_plan: list[dict[str, Any]] = []
    deferred_sell_plan: list[dict[str, Any]] = []
    sell_candidates = [
        holding
        for code, holding in holding_codes.items()
        if code not in keep_codes
    ]
    sell_candidates.sort(key=_holding_notional_value, reverse=True)
    if max_sell_orders is not None:
        active_sell_candidates = sell_candidates[:max_sell_orders]
        deferred_sell_candidates = sell_candidates[max_sell_orders:]
    else:
        active_sell_candidates = sell_candidates
        deferred_sell_candidates = []

    for holding in deferred_sell_candidates:
        deferred_sell_plan.append({
            "action": "SELL",
            "stock_code": holding.stock_code,
            "shares_lots": holding.shares,
            "shares": holding.shares * LOT_SIZE,
            "reason": "低換手限制，本輪延後賣出",
        })

    for holding in active_sell_candidates:
        code = holding.stock_code
        price_ref = prediction_price_reference(code, "SELL", price_predictions)
        if price_ref is None:
            ohlc = get_latest_ohlc(code, use_intraday)
            if ohlc["high"] is None:
                log.warning(f"  {code} 無法取得 high，跳過賣單")
                continue
            order_price = ceil_price(ohlc["high"])
            price_ref = {
                "order_price": order_price,
                "ohlc_source": ohlc["source"],
                "price_reference": {
                    "stage": "yahoo_ohlc_fallback",
                    "high": ohlc["high"],
                    "low": ohlc["low"],
                    "close": ohlc["close"],
                },
            }
        else:
            order_price = float(price_ref["order_price"])
        shares      = holding.shares * LOT_SIZE
        proceeds    = estimate_sell_proceeds(order_price, shares)
        sell_plan.append({
            "action":       "SELL",
            "stock_code":   code,
            "shares_lots":  holding.shares,
            "shares":       shares,
            "order_price":  order_price,
            "estimated_proceeds": proceeds,
            "ohlc_source":  price_ref["ohlc_source"],
            "price_reference": price_ref["price_reference"],
            "reason":       "不在 keep pool，低換手出清持倉",
        })

    estimated_sell_proceeds = sum(p["estimated_proceeds"] for p in sell_plan)

    # ── 買入計畫：Top-K 中尚未持有的股票 ─────────────────────────────
    new_targets = [c for c in candidates if c["stock_code"] not in holding_codes]
    if max_total_positions is not None:
        positions_after_sells = max(0, len(holdings) - len(sell_plan))
        open_slots = max(0, max_total_positions - positions_after_sells)
        new_targets = new_targets[:open_slots]
    if max_buy_orders is not None:
        new_targets = new_targets[:max_buy_orders]
    n_new       = len(new_targets)

    budget_for_buy = min(
        rebalance_budget,
        available_balance + estimated_sell_proceeds,
    )
    per_stock_budget = (budget_for_buy / n_new) if n_new > 0 else 0

    buy_plan: list[dict[str, Any]] = []
    for cand in new_targets:
        code = cand["stock_code"]
        price_ref = prediction_price_reference(code, "BUY", price_predictions)
        if price_ref is None:
            ohlc = get_latest_ohlc(code, use_intraday)
            if ohlc["low"] is None:
                log.warning(f"  {code} 無法取得 low，跳過買單")
                continue
            order_price = floor_price(ohlc["low"])
            price_ref = {
                "order_price": order_price,
                "ohlc_source": ohlc["source"],
                "price_reference": {
                    "stage": "yahoo_ohlc_fallback",
                    "high": ohlc["high"],
                    "low": ohlc["low"],
                    "close": ohlc["close"],
                },
            }
        else:
            order_price = float(price_ref["order_price"])
        if order_price <= 0:
            log.warning(f"  {code} order_price={order_price}，跳過")
            continue

        # 計算張數（依 per_stock_budget 與 max_position_value 取較小值）
        position_budget = min(per_stock_budget, max_position_value)
        cost_per_lot    = estimate_buy_cost(order_price, LOT_SIZE)
        lots            = int(position_budget // cost_per_lot)
        if lots <= 0:
            log.warning(f"  {code} 資金不足（需 {cost_per_lot:.0f}），跳過")
            continue

        total_cost = estimate_buy_cost(order_price, lots * LOT_SIZE)
        buy_plan.append({
            "action":        "BUY",
            "stock_code":    code,
            "shares_lots":   lots,
            "shares":        lots * LOT_SIZE,
            "order_price":   order_price,
            "estimated_cost": total_cost,
            "predicted_return_score": cand["predicted_return_score"],
            "ohlc_source":   price_ref["ohlc_source"],
            "price_reference": price_ref["price_reference"],
            "reason":        f"Top-K score={cand['predicted_return_score']:.4f}",
        })

    return {
        "sell_plan":  sell_plan,
        "deferred_sell_plan": deferred_sell_plan,
        "buy_plan":   buy_plan,
        "budget_for_buy": budget_for_buy,
        "estimated_sell_proceeds": estimated_sell_proceeds,
        "target_codes": sorted(target_codes),
        "keep_codes": sorted(keep_codes),
        "low_turnover_config": {
            "max_sell_orders": max_sell_orders,
            "max_buy_orders": max_buy_orders,
            "max_total_positions": max_total_positions,
        },
    }


def execute_trades(
    trade_plan: dict[str, Any],
    account: str,
    password: str,
    dry_run: bool,
) -> dict[str, Any]:
    """依計畫執行賣出 → 買入，回傳執行結果。"""

    results: list[dict[str, Any]] = []
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── 先送賣單 ────────────────────────────────────────────────────
    for item in trade_plan["sell_plan"]:
        log.info(
            "[%s] %s  %s  %d 張 @%.2f  預估入帳=%.0f",
            "DRY-RUN" if dry_run else "EXECUTE",
            item["action"],
            item["stock_code"],
            item["shares_lots"],
            item["order_price"],
            item["estimated_proceeds"],
        )
        success = None
        if not dry_run:
            success = Sell_Stock(
                account,
                password,
                item["stock_code"],
                item["shares_lots"],
                item["order_price"],
            )
        results.append({**item, "success": success, "dry_run": dry_run, "timestamp": ts})

    # ── 再送買單 ─────────────────────────────────────────────────────
    for item in trade_plan["buy_plan"]:
        log.info(
            "[%s] %s  %s  %d 張 @%.2f  預估成本=%.0f",
            "DRY-RUN" if dry_run else "EXECUTE",
            item["action"],
            item["stock_code"],
            item["shares_lots"],
            item["order_price"],
            item["estimated_cost"],
        )
        success = None
        if not dry_run:
            success = Buy_Stock(
                account,
                password,
                item["stock_code"],
                item["shares_lots"],
                item["order_price"],
            )
        results.append({**item, "success": success, "dry_run": dry_run, "timestamp": ts})

    return {"timestamp": ts, "dry_run": dry_run, "results": results}


# ══════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Phase 5 自動交易：rank_latest → 持倉差異 → 風控 → 下單",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # ── 資料自動更新 ──────────────────────────────────────────────────
    parser.add_argument(
        "--auto-refresh", action="store_true",
        help=(
            "執行推論前自動更新 raw Yahoo 日線與特徵。"
            "截止日依台北時間自動判斷：09:00 前或盤中使用昨日收盤，16:00 後使用今日收盤。"
        ),
    )
    parser.add_argument(
        "--data-start-date", default=DEFAULT_DATA_START_DATE,
        help="資料收集起始日（--auto-refresh 時使用）",
    )
    parser.add_argument(
        "--data-cutoff-date", default=None,
        help="強制指定資料截止日 YYYY-MM-DD（預設由時間自動判斷，--auto-refresh 時有效）",
    )
    parser.add_argument(
        "--stock-file", type=Path, default=DEFAULT_STOCK_FILE,
        help="股票池定義檔（--auto-refresh 時使用）",
    )
    # ── 模型與資料路徑 ────────────────────────────────────────────────
    parser.add_argument(
        "--model-path", type=Path,
        default=DEFAULT_STAGE1_MODEL_PATH,
        help="Ranker checkpoint 路徑",
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument(
        "--processed-dir", type=Path, default=None,
        help="Processed parquet 目錄；None 時從 checkpoint 讀取",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Top-K 選股數")
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=None,
        help="Optional pre-gate candidate pool size; defaults to --top-k.",
    )
    parser.add_argument(
        "--hold-pool-size",
        type=int,
        default=None,
        help="Optional post-gate keep pool for existing holdings; defaults to --top-k.",
    )
    parser.add_argument(
        "--min-score", type=float, default=1.25,
        help="最低 ranker score 門檻（0 = 不過濾）",
    )
    parser.add_argument(
        "--min-vol-ma20",
        type=float,
        default=0.0,
        help="Optional live trade gate: require latest vol_ma20 to be at least this value.",
    )
    parser.add_argument(
        "--min-volume-percentile",
        type=float,
        default=0.0,
        help="Optional live trade gate: require latest vol_ratio_pct percentile in [0, 1].",
    )
    parser.add_argument(
        "--max-entry-vol20",
        type=float,
        default=None,
        help="Optional live trade gate: reject candidates with latest vol20 above this value.",
    )
    parser.add_argument(
        "--max-stale-days", type=int, default=0,
        help="允許最新資料落後整體最大日期的日曆天數（0 = 必須為最新日）",
    )
    parser.add_argument(
        "--min-candidates", type=int, default=1,
        help="候選股數量不足此值時不交易（訊號不足保護）",
    )
    parser.add_argument(
        "--rebalance-budget", type=float, default=DEFAULT_REBALANCE_BUDGET,
        help="本次再平衡總預算（含現有持倉賣出後可用資金上限）",
    )
    parser.add_argument(
        "--max-position-value", type=float, default=20_000_000,
        help="單檔最大持倉市值（元）",
    )
    parser.add_argument(
        "--max-rebalance-sells",
        type=int,
        default=None,
        help="Low-turnover guard: maximum SELL orders in one rebalance.",
    )
    parser.add_argument(
        "--max-rebalance-buys",
        type=int,
        default=None,
        help="Low-turnover guard: maximum BUY orders in one rebalance.",
    )
    parser.add_argument(
        "--max-total-positions",
        type=int,
        default=None,
        help="Low-turnover guard: do not plan new BUYs when positions would exceed this count.",
    )
    parser.add_argument(
        "--execute-profile",
        choices=EXECUTE_PROFILES,
        default="baseline",
        help="Named dry-run/execute profile; conservative enables low-turnover guards.",
    )
    parser.add_argument(
        "--intraday", action="store_true",
        help="使用 Yahoo 盤中 1 分鐘資料取 high/low（適合盤中執行）",
    )
    parser.add_argument(
        "--price-model-path",
        type=Path,
        default=DEFAULT_PRICE_MODEL_PATH,
        help=(
            "V5 Stage 2 price-range checkpoint；指定後用模型預測下一日 low/high "
            "作為買賣限價來源。無法預測的個股才 fallback 至 Yahoo OHLC。"
        ),
    )
    parser.add_argument(
        "--price-raw-dir",
        type=Path,
        default=None,
        help="V5 Stage 2 raw parquet 目錄；None 時沿用 --raw-dir",
    )
    parser.add_argument(
        "--price-processed-dir",
        type=Path,
        default=DEFAULT_PRICE_PROCESSED_DIR,
        help="V5 Stage 2 processed parquet 目錄",
    )
    parser.add_argument(
        "--execute", action="store_true",
        help="真正送出 API 訂單（不加此參數為 dry-run 模式）",
    )
    parser.add_argument(
        "--skip-post-trade-check", action="store_true",
        help="實際送單後不重新查詢持倉與帳戶快照",
    )
    parser.add_argument(
        "--log-output", type=Path, default=None,
        help="交易日誌輸出路徑（預設：reports/auto_trade_TIMESTAMP.json）",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""

    load_dotenv(ROOT_DIR / ".env")
    args = build_parser().parse_args()
    apply_execute_profile(args)

    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than 0")
    if args.candidate_pool_size is not None and args.candidate_pool_size <= 0:
        raise ValueError("--candidate-pool-size must be greater than 0")
    if args.hold_pool_size is not None and args.hold_pool_size <= 0:
        raise ValueError("--hold-pool-size must be greater than 0")
    if args.min_candidates <= 0:
        raise ValueError("--min-candidates must be greater than 0")
    if args.min_vol_ma20 < 0:
        raise ValueError("--min-vol-ma20 must be non-negative")
    if not 0 <= args.min_volume_percentile <= 1:
        raise ValueError("--min-volume-percentile must be between 0 and 1")
    if args.max_entry_vol20 is not None and args.max_entry_vol20 <= 0:
        raise ValueError("--max-entry-vol20 must be greater than 0")
    if args.max_rebalance_sells is not None and args.max_rebalance_sells < 0:
        raise ValueError("--max-rebalance-sells must be non-negative")
    if args.max_rebalance_buys is not None and args.max_rebalance_buys < 0:
        raise ValueError("--max-rebalance-buys must be non-negative")
    if args.max_total_positions is not None and args.max_total_positions <= 0:
        raise ValueError("--max-total-positions must be greater than 0")

    # ── 讀取帳號密碼 ─────────────────────────────────────────────────
    account  = os.environ.get("STOCK_API_ACCOUNT", "")
    password = os.environ.get("STOCK_API_PASSWORD", "")
    if not account or not password:
        log.error("請在 .env 設定 STOCK_API_ACCOUNT 與 STOCK_API_PASSWORD")
        sys.exit(1)

    dry_run = not args.execute
    mode_str = "DRY-RUN（不送單）" if dry_run else "EXECUTE（真實送單！）"
    log.info("=" * 60)
    log.info("Phase 5 自動交易開始  模式：%s", mode_str)
    log.info("execute_profile=%s", args.execute_profile)
    log.info("模型：%s", args.model_path)
    log.info("Top-K=%d  candidate_pool_size=%s  hold_pool_size=%s  min_score=%.2f  max_stale_days=%s  budget=%.0f",
             args.top_k, args.candidate_pool_size, args.hold_pool_size,
             args.min_score if args.min_score else 0,
             args.max_stale_days, args.rebalance_budget)
    if (
        args.max_rebalance_sells is not None
        or args.max_rebalance_buys is not None
        or args.max_total_positions is not None
    ):
        log.info(
            "Low-turnover guards: max_sells=%s  max_buys=%s  max_total_positions=%s",
            args.max_rebalance_sells,
            args.max_rebalance_buys,
            args.max_total_positions,
        )
    if (
        args.min_vol_ma20 > 0
        or args.min_volume_percentile > 0
        or args.max_entry_vol20 is not None
    ):
        log.info(
            "Trade gate: min_vol_ma20=%.4f  min_volume_percentile=%.2f  max_entry_vol20=%s",
            args.min_vol_ma20,
            args.min_volume_percentile,
            args.max_entry_vol20,
        )
    if args.price_model_path:
        log.info("V5 Stage 2 價格模型：%s", args.price_model_path)
    log.info("=" * 60)

    # ── 0. 自動更新資料（若啟用 --auto-refresh）────────────────────────
    if args.auto_refresh:
        # 解析 processed_dir：CLI 指定 > checkpoint 預設路徑
        refresh_processed_dir = args.processed_dir
        if refresh_processed_dir is None:
            refresh_processed_dir = DEFAULT_PROCESSED_DIR
        cutoff = auto_refresh_data(
            raw_dir=args.raw_dir,
            processed_dir=refresh_processed_dir,
            stock_file=args.stock_file,
            start_date=args.data_start_date,
            cutoff_date=args.data_cutoff_date,
        )
        log.info("[AutoRefresh] 資料已更新至截止日 %s，開始推論", cutoff)
        log.info("=" * 60)

    # ── 1. Top-K 推論 ─────────────────────────────────────────────────
    effective_candidate_pool_size = max(
        args.top_k,
        args.candidate_pool_size or args.top_k,
        args.hold_pool_size or args.top_k,
    )
    raw_candidates = get_top_k_candidates(
        model_path       = args.model_path,
        top_k            = args.top_k,
        candidate_pool_size = effective_candidate_pool_size,
        min_score        = args.min_score,
        max_stale_days   = args.max_stale_days,
        raw_dir          = args.raw_dir,
        processed_dir    = args.processed_dir,
    )
    gated_candidates, candidate_gate_summary = filter_trade_gate_candidates(
        raw_candidates,
        min_vol_ma20=args.min_vol_ma20,
        min_volume_percentile=args.min_volume_percentile,
        max_entry_vol20=args.max_entry_vol20,
    )
    candidates = gated_candidates[: args.top_k]
    keep_pool_size = max(args.top_k, args.hold_pool_size or args.top_k)
    keep_candidates = gated_candidates[:keep_pool_size]
    candidate_gate_summary["selected_count"] = len(candidates)
    candidate_gate_summary["keep_pool_count"] = len(keep_candidates)

    if len(candidates) < args.min_candidates:
        log.warning(
            "候選股數量 %d < min_candidates %d，本日不交易",
            len(candidates),
            args.min_candidates,
        )
        sys.exit(0)

    # ── 2. 查詢帳戶 ──────────────────────────────────────────────────
    log.info("查詢目前持倉...")
    holdings = Get_Normalized_User_Stocks(account, password)
    log.info("目前持倉：%d 檔", len(holdings))
    for h in holdings:
        log.info("  %s  %d 張  均價 %.2f", h.stock_code, h.shares, h.average_price or 0)

    log.info("查詢帳戶資金...")
    try:
        account_summary = Get_User_Account_Summary(account, password)
        available_balance = float(account_summary.get("available_balance", 0))
        total_assets      = float(account_summary.get("total_assets", 0))
        log.info("可用餘額：%.0f  資產總額：%.0f", available_balance, total_assets)
    except Exception as exc:
        log.warning("帳戶資金查詢失敗：%s  使用預設值 0", exc)
        available_balance = 0.0
        total_assets      = 0.0

    # ── 3. 計算交易計畫 ──────────────────────────────────────────────
    price_predictions: dict[str, dict[str, Any]] = {}
    if args.price_model_path is not None:
        target_codes = {str(c["stock_code"]) for c in candidates}
        keep_codes = {str(c["stock_code"]) for c in keep_candidates}
        sell_candidate_codes = {
            h.stock_code
            for h in holdings
            if h.stock_code not in keep_codes
        }
        price_codes = target_codes | sell_candidate_codes
        price_predictions = get_v5_price_predictions(
            model_path=args.price_model_path,
            raw_dir=args.price_raw_dir or args.raw_dir,
            processed_dir=args.price_processed_dir,
            stock_codes=price_codes,
        )
        for cand in candidates:
            prediction = price_predictions.get(str(cand["stock_code"]))
            if prediction:
                cand["stage2_pred_next_low"] = prediction.get("pred_next_low")
                cand["stage2_pred_next_high"] = prediction.get("pred_next_high")
                cand["stage2_pred_next_low_return"] = prediction.get("pred_next_low_return")
                cand["stage2_pred_next_high_return"] = prediction.get("pred_next_high_return")

    log.info("計算交易計畫...")
    trade_plan = plan_trades(
        candidates         = candidates,
        holdings           = holdings,
        available_balance  = available_balance,
        rebalance_budget   = args.rebalance_budget,
        max_position_value = args.max_position_value,
        use_intraday       = args.intraday,
        price_predictions  = price_predictions,
        keep_candidates    = keep_candidates,
        max_sell_orders    = args.max_rebalance_sells,
        max_buy_orders     = args.max_rebalance_buys,
        max_total_positions = args.max_total_positions,
    )

    log.info(
        "賣出計畫：%d 筆  延後賣出：%d 筆  買入計畫：%d 筆",
        len(trade_plan["sell_plan"]),
        len(trade_plan.get("deferred_sell_plan", [])),
        len(trade_plan["buy_plan"]),
    )

    if not trade_plan["sell_plan"] and not trade_plan["buy_plan"]:
        log.info("無需調整持倉，結束。")
        sys.exit(0)

    # ── 4. 執行交易 ──────────────────────────────────────────────────
    execution_result = execute_trades(
        trade_plan = trade_plan,
        account    = account,
        password   = password,
        dry_run    = dry_run,
    )

    # ── 5. 送單後查詢快照 ────────────────────────────────────────────
    post_trade_snapshot: dict[str, Any] | None = None
    if dry_run:
        log.info("Dry-run 模式：跳過送單後持倉/帳戶快照")
    elif args.skip_post_trade_check:
        log.info("已指定 --skip-post-trade-check，跳過送單後持倉/帳戶快照")
    else:
        log.info("送單後查詢持倉與帳戶快照...")
        post_trade_snapshot = query_account_snapshot(
            account,
            password,
            label="after_execute",
        )
        errors = post_trade_snapshot.get("errors", [])
        if errors:
            log.warning("送單後快照查詢有 %d 個錯誤，請檢查交易日誌", len(errors))
        else:
            after_holdings = post_trade_snapshot.get("holdings", [])
            after_summary = post_trade_snapshot.get("account_summary", {})
            log.info(
                "送單後快照：持倉 %d 檔，可用餘額 %.0f，資產總額 %.0f",
                len(after_holdings),
                float(after_summary.get("available_balance", 0)),
                float(after_summary.get("total_assets", 0)),
            )

    # ── 6. 輸出日誌 ──────────────────────────────────────────────────
    ts = execution_result["timestamp"]
    log_path = args.log_output or (LOG_DIR / f"auto_trade_{ts}.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    full_log = {
        "timestamp":      ts,
        "dry_run":        dry_run,
        "model_path":     str(args.model_path),
        "execute_profile": args.execute_profile,
        "top_k":          args.top_k,
        "candidate_pool_size": args.candidate_pool_size,
        "effective_candidate_pool_size": effective_candidate_pool_size,
        "hold_pool_size": args.hold_pool_size,
        "min_score":      args.min_score,
        "max_stale_days": args.max_stale_days,
        "trade_gate_config": {
            "min_vol_ma20": args.min_vol_ma20,
            "min_volume_percentile": args.min_volume_percentile,
            "max_entry_vol20": args.max_entry_vol20,
        },
        "candidate_gate_summary": candidate_gate_summary,
        "rebalance_budget": args.rebalance_budget,
        "max_position_value": args.max_position_value,
        "low_turnover_config": {
            "max_rebalance_sells": args.max_rebalance_sells,
            "max_rebalance_buys": args.max_rebalance_buys,
            "max_total_positions": args.max_total_positions,
        },
        "price_model_path": str(args.price_model_path) if args.price_model_path else None,
        "price_raw_dir": str(args.price_raw_dir or args.raw_dir) if args.price_model_path else None,
        "price_processed_dir": str(args.price_processed_dir) if args.price_processed_dir else None,
        "available_balance": available_balance,
        "total_assets":   total_assets,
        "raw_candidates": raw_candidates,
        "candidates":     candidates,
        "keep_candidates": keep_candidates,
        "holdings_before": [holding_to_log_row(h) for h in holdings],
        "price_predictions": price_predictions,
        "trade_plan":     trade_plan,
        "execution":      execution_result,
        "post_trade_snapshot": post_trade_snapshot,
    }
    log_path.write_text(
        json.dumps(full_log, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    log.info("交易日誌已儲存：%s", log_path)
    log.info("=" * 60)
    log.info("完成！  模式：%s", mode_str)
    log.info("=" * 60)


if __name__ == "__main__":
    main()
