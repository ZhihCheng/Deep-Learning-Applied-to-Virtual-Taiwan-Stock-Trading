"""quick_trade.py — 快速預設交易指令

提供兩個一鍵式預設操作，方便每日快速下單：

  sell-all-high   以 Yahoo 最新日線 HIGH 賣出帳戶中所有持股全部張數。
  buy-top5-low    以現有可用餘額全數買入動能最高前 N 檔股票，委託限價為日線 LOW。
  buy-limit-up-low 以現有可用餘額買入今日觸及漲停的股票，委託限價為日線 LOW。
  sell-then-buy-limit-up 分析持倉後先賣出，再用資金買入新的 Top5 漲停股。

典型用法（Dry-run）：
    python src/quick_trade.py sell-all-high
    python src/quick_trade.py buy-top5-low
    python src/quick_trade.py buy-limit-up-low
    python src/quick_trade.py sell-then-buy-limit-up

正式送單：
    python src/quick_trade.py sell-all-high --execute --yes
    python src/quick_trade.py buy-top5-low  --execute --yes
    python src/quick_trade.py buy-limit-up-low --execute --yes
    python src/quick_trade.py sell-then-buy-limit-up --execute --yes
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from stock_api import (  # noqa: E402
    Buy_Stock,
    Get_Normalized_User_Stocks,
    Get_User_Account_Summary,
    Sell_Stock,
    UserHolding,
    get_taiwan_stock_data,
    get_stock_market,
)
from order_utils import (  # noqa: E402
    LOT_SIZE,
    estimate_cash_change,
    estimate_fee,
    estimate_tax,
    round_to_tick,
    tick_size,
)

# ---------------------------------------------------------------------------
# 常數
# ---------------------------------------------------------------------------

YAHOO_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
TAIPEI_TZ = ZoneInfo("Asia/Taipei")
DEFAULT_LOG_DIR = ROOT_DIR / "reports"
DEFAULT_STOCK_FILE = ROOT_DIR / "Taiwan_Stock_Universe_1000.md"
DEFAULT_SYMBOL_MAP = ROOT_DIR / "stock_api" / "stock_symbol_map.json"
SELL_RULES = (
    "all",
    "profitable",
    "limit-up",
    "profitable-or-limit-up",
    "manual",
    "none",
)


# ---------------------------------------------------------------------------
# 通用顯示工具
# ---------------------------------------------------------------------------


def display_width(value: object) -> int:
    """計算終端顯示寬度（CJK 全形佔 2 格）。"""
    text = "" if value is None else str(value)
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
    return width


def pad_cell(value: object, width: int, *, align: str = "left") -> str:
    text = "" if value is None else str(value)
    padding = max(width - display_width(text), 0)
    if align == "right":
        return (" " * padding) + text
    return text + (" " * padding)


def print_table(
    rows: list[dict[str, object]],
    columns: list[tuple[str, str]],
    *,
    right_align: set[str] | None = None,
) -> None:
    """印出終端對齊表格（支援中文全形字元）。"""
    right_align = right_align or set()
    if not rows:
        print("(無資料)")
        return
    widths: dict[str, int] = {}
    for key, header in columns:
        widths[key] = display_width(header)
        for row in rows:
            widths[key] = max(widths[key], display_width(row.get(key, "")))

    def render_row(row: dict[str, object], *, header: bool = False) -> str:
        cells = []
        for key, label in columns:
            align = "left" if header or key not in right_align else "right"
            cells.append(pad_cell(label if header else row.get(key, ""), widths[key], align=align))
        return " | ".join(cells)

    print(render_row({}, header=True))
    print("-+-".join("-" * widths[key] for key, _ in columns))
    for row in rows:
        print(render_row(row))


def format_money(value: float) -> str:
    return f"{value:,.0f}"


def confirm(prompt: str) -> bool:
    answer = input(f"{prompt} [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


# ---------------------------------------------------------------------------
# 帳號載入
# ---------------------------------------------------------------------------


def load_credentials() -> tuple[str, str]:
    load_dotenv(ROOT_DIR / ".env")
    account = os.getenv("STOCK_API_ACCOUNT", "").strip()
    password = os.getenv("STOCK_API_PASSWORD", "").strip()
    if not account or not password:
        raise RuntimeError(
            "Missing STOCK_API_ACCOUNT or STOCK_API_PASSWORD in .env"
        )
    return account, password


# ---------------------------------------------------------------------------
# Yahoo Finance 日線工具
# ---------------------------------------------------------------------------


def yahoo_symbol_for(stock_code: str) -> str:
    """轉換台股代號為 Yahoo Finance ticker。"""
    market = get_stock_market(stock_code)
    if market == "TPEX":
        return f"{stock_code}.TWO"
    if market in {"TWSE", "ETF"}:
        return f"{stock_code}.TW"
    raise ValueError(f"{stock_code} market {market!r} 不支援 Yahoo Finance 查詢")


def get_latest_daily_row(stock_code: str, lookback_days: int) -> dict[str, Any]:
    """從官方日線資料取得最近一個交易日的 OHLC。"""
    end = date.today()
    start = end - timedelta(days=lookback_days)
    df = get_taiwan_stock_data(
        stock_code,
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
    )
    if df.empty:
        raise RuntimeError(f"找不到 {stock_code} 的市場資料")
    row = df.sort_values("date").iloc[-1]
    raw_date = row["date"]
    return {
        "date": str(raw_date.date() if hasattr(raw_date, "date") else raw_date),
        "low": float(row["low"]),
        "high": float(row["high"]),
        "close": float(row["close"]),
        "source": "official_daily",
    }


def get_yahoo_daily_row(stock_code: str, lookback_days: int) -> dict[str, Any]:
    """從 Yahoo Finance 日線 API 取得最近一個交易日的 OHLC（較快，無需官方爬蟲等待）。"""
    yahoo_symbol = yahoo_symbol_for(stock_code)
    response = requests.get(
        YAHOO_CHART_URL.format(symbol=yahoo_symbol),
        params={"range": f"{lookback_days}d", "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()
    raw = response.json()
    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        raise RuntimeError(f"{stock_code} Yahoo 日線無資料")

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    timestamps = result.get("timestamp") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    volumes = quote.get("volume") or []

    rows = []
    for ts, high, low, close, vol in zip(timestamps, highs, lows, closes, volumes):
        if high is None or low is None or close is None:
            continue
        local_dt = datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(TAIPEI_TZ)
        rows.append({
            "date": local_dt.date(),
            "high": round(float(high), 2),
            "low": round(float(low), 2),
            "close": round(float(close), 2),
            "volume": float(vol or 0),
        })

    if not rows:
        raise RuntimeError(f"{stock_code} Yahoo 日線無可用 bar")

    # 取最後一個交易日
    latest = rows[-1]
    return {
        "date": str(latest["date"]),
        "low": latest["low"],
        "high": latest["high"],
        "close": latest["close"],
        "volume": latest["volume"],
        "source": f"yahoo_daily:{yahoo_symbol}",
    }


# ---------------------------------------------------------------------------
# 資料結構
# ---------------------------------------------------------------------------


@dataclass
class QuickOrderResult:
    """一筆快速下單的執行結果與費用明細。"""

    side: str
    stock_code: str
    stock_name: str
    lots: int
    limit_price: float
    latest_date: str
    latest_high: float
    latest_low: float
    latest_close: float
    data_source: str
    estimated_principal: float
    estimated_fee: float
    estimated_tax: float
    estimated_cash_change: float
    executed: bool = False
    success: bool | None = None


@dataclass
class HoldingProfitAnalysis:
    """持倉即時損益與漲停狀態分析。"""

    stock_code: str
    stock_name: str
    lots: int
    average_price: float | None
    latest_date: str
    latest_high: float
    latest_low: float
    latest_close: float
    data_source: str
    hit_limit_up: bool
    limit_up_return_pct: float | None
    market_value: float
    cost_basis: float | None
    unrealized_profit: float | None
    unrealized_profit_pct: float | None
    sell_reason: str | None = None


# ---------------------------------------------------------------------------
# ① sell-all-high：以日線 HIGH 賣出全部持股
# ---------------------------------------------------------------------------


def _fetch_sell_plan(
    holding: UserHolding,
    lookback_days: int,
    price_buffer_pct: float,
) -> QuickOrderResult:
    """為單一持股建立賣出計畫（含 Yahoo 日線查詢）。"""
    market_row = get_yahoo_daily_row(holding.stock_code, lookback_days)
    target_price = market_row["high"] * (1 + price_buffer_pct / 100)
    limit_price = round_to_tick(target_price, "sell")
    lots = holding.shares  # 已是張數（portfolio_trade 的 UserHolding.shares 為張數）
    principal = limit_price * lots * LOT_SIZE
    fee = estimate_fee(principal)
    tax = estimate_tax(principal, "sell")
    cash_change = estimate_cash_change(principal, fee, tax, "sell")
    return QuickOrderResult(
        side="sell",
        stock_code=holding.stock_code,
        stock_name=holding.stock_name,
        lots=lots,
        limit_price=limit_price,
        latest_date=market_row["date"],
        latest_high=market_row["high"],
        latest_low=market_row["low"],
        latest_close=market_row["close"],
        data_source=market_row["source"],
        estimated_principal=principal,
        estimated_fee=fee,
        estimated_tax=tax,
        estimated_cash_change=cash_change,
    )


def build_sell_all_high_plans(
    holdings: list[UserHolding],
    lookback_days: int,
    price_buffer_pct: float,
    workers: int = 4,
) -> list[QuickOrderResult]:
    """平行為所有持股建立賣出計畫。"""
    if not holdings:
        return []
    plans: list[QuickOrderResult] = []
    errors: list[str] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_holding = {
            executor.submit(_fetch_sell_plan, h, lookback_days, price_buffer_pct): h
            for h in holdings
        }
        for future in concurrent.futures.as_completed(future_to_holding):
            holding = future_to_holding[future]
            try:
                plans.append(future.result())
            except Exception as exc:
                errors.append(f"  [Failed] {holding.stock_code} {holding.stock_name}: {exc}")

    if errors:
        print("\n以下股票無法取得市場資料（將跳過）：")
        for err in errors:
            print(err)

    return plans


# ---------------------------------------------------------------------------
# ② buy-top5-low：動能選股後以日線 LOW 全額買入
# ---------------------------------------------------------------------------


def _load_stock_codes(stock_file: Path) -> list[str]:
    """從 Taiwan_Stock_Universe_1000.md 解析股票代號。

    支援以下三種格式（自動判斷）：
      - 編號清單：``1. 0050 元大台灣50``
      - Markdown 表格：``| 2330 | 台積電 | ...``
      - 純代號行：``2330``
    """
    import re

    codes: list[str] = []
    # 4~6 位數字，且不是純粹的序號（後面跟著 "." 或 "." 之後有內容）
    code_pattern = re.compile(r"^\d{4,6}$")

    with stock_file.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith(">"):
                continue

            # ① 編號清單格式：「N. CODE 名稱」
            #    e.g. "1. 0050 元大台灣50"  或 "10. 006208 富邦台50"
            numbered = re.match(r"^\d+\.\s+(\d{4,6})\b", line)
            if numbered:
                codes.append(numbered.group(1))
                continue

            # ② Markdown 表格格式：「| CODE | ... |」
            if line.startswith("|"):
                parts = [p.strip() for p in line.split("|")]
                for part in parts:
                    if code_pattern.match(part):
                        codes.append(part)
                        break
                continue

            # ③ 純代號行
            if code_pattern.match(line):
                codes.append(line)

    return list(dict.fromkeys(codes))  # 去重並保序



def _fetch_momentum_score(
    stock_code: str,
    lookback_days: int,
    retries: int = 3,
) -> dict[str, Any] | None:
    """從 Yahoo 取得日線並計算動能分數。失敗時回傳 None。"""
    try:
        yahoo_symbol = yahoo_symbol_for(stock_code)
    except ValueError:
        return None

    url = YAHOO_CHART_URL.format(symbol=yahoo_symbol)
    params = {"range": "6mo", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    raw: dict[str, Any] | None = None

    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            raw = resp.json()
            break
        except Exception:
            time.sleep(1.0)

    if raw is None:
        return None

    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        return None

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    closes_raw = quote.get("close") or []
    highs_raw = quote.get("high") or []
    lows_raw = quote.get("low") or []
    timestamps = result.get("timestamp") or []
    volumes_raw = quote.get("volume") or []

    rows = []
    for ts, close, high, low, vol in zip(timestamps, closes_raw, highs_raw, lows_raw, volumes_raw):
        if close is None:
            continue
        rows.append({
            "close": round(float(close), 2),
            "high": round(float(high), 2) if high is not None else round(float(close), 2),
            "low": round(float(low), 2) if low is not None else round(float(close), 2),
            "volume": float(vol or 0),
        })

    if len(rows) < 21:
        return None

    closes = [r["close"] for r in rows]
    volumes = [r["volume"] for r in rows]
    latest_price = closes[-1]
    latest_high = rows[-1]["high"]
    latest_low = rows[-1]["low"]

    # 動能分數計算（與 manual_trade.py 一致）
    def pct(c, p):
        return c / p - 1.0 if p != 0 else 0.0

    ret_5d = pct(latest_price, closes[-6]) if len(closes) >= 6 else 0.0
    ret_20d = pct(latest_price, closes[-21]) if len(closes) >= 21 else 0.0
    ret_60d = pct(latest_price, closes[-61]) if len(closes) >= 61 else 0.0
    avg_vol20 = sum(volumes[-20:]) / 20 if len(volumes) >= 20 else 1.0
    vol_ratio = (volumes[-1] / avg_vol20) if avg_vol20 else 0.0
    ma20 = sum(closes[-20:]) / 20
    above_ma20 = latest_price > ma20

    score = (
        ret_20d * 0.55
        + ret_5d * 0.25
        + ret_60d * 0.15
        + (min(vol_ratio, 3.0) - 1.0) * 0.02
    )
    if above_ma20:
        score += 0.03

    # 最新日線 HIGH / LOW / CLOSE
    return {
        "stock_code": stock_code,
        "yahoo_symbol": yahoo_symbol,
        "latest_price": latest_price,
        "latest_high": latest_high,
        "latest_low": latest_low,
        "latest_date": str(
            datetime.fromtimestamp(int(timestamps[-1]), tz=timezone.utc)
            .astimezone(TAIPEI_TZ)
            .date()
        ),
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "ret_60d": ret_60d,
        "vol_ratio": vol_ratio,
        "above_ma20": above_ma20,
        "score": score,
        "source": f"yahoo_daily:{yahoo_symbol}",
    }


def select_top_stocks(
    codes: list[str],
    limit: int,
    min_score: float,
    lookback_days: int,
    workers: int,
) -> list[dict[str, Any]]:
    """平行計算動能分數並選出前 N 檔。"""
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_fetch_momentum_score, code, lookback_days): code for code in codes}
        done = 0
        total = len(codes)
        for future in concurrent.futures.as_completed(futures):
            done += 1
            if done % 50 == 0 or done == total:
                print(f"\r  掃描股票池進度：{done}/{total}", end="", flush=True)
            try:
                data = future.result()
            except Exception:
                data = None
            if data is not None and data["score"] >= min_score:
                results.append(data)
    print()  # 換行

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:limit]


# ---------------------------------------------------------------------------
# ③ buy-limit-up-low：掃描今日漲停股並以日線 LOW 全額買入
# ---------------------------------------------------------------------------


def _fetch_limit_up_status(
    stock_code: str,
    lookback_days: int = 5,
    retries: int = 3,
) -> dict[str, Any] | None:
    """判斷今日是否觸發漲停。回傳 None 表示未觸發或獲取失敗。"""
    try:
        yahoo_symbol = yahoo_symbol_for(stock_code)
    except ValueError:
        return None

    url = YAHOO_CHART_URL.format(symbol=yahoo_symbol)
    params = {"range": f"{lookback_days}d", "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    raw: dict[str, Any] | None = None

    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=20)
            if resp.status_code == 429:
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            raw = resp.json()
            break
        except Exception:
            time.sleep(1.0)

    if raw is None:
        return None

    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        return None

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    closes_raw = quote.get("close") or []
    highs_raw = quote.get("high") or []
    lows_raw = quote.get("low") or []
    timestamps = result.get("timestamp") or []

    rows = []
    for ts, close, high, low in zip(timestamps, closes_raw, highs_raw, lows_raw):
        if close is None:
            continue
        rows.append({
            "close": round(float(close), 2),
            "high": round(float(high), 2) if high is not None else round(float(close), 2),
            "low": round(float(low), 2) if low is not None else round(float(close), 2),
            "date": datetime.fromtimestamp(int(ts), tz=timezone.utc).astimezone(TAIPEI_TZ).date(),
        })

    if len(rows) < 2:
        return None

    latest = rows[-1]
    prev = rows[-2]

    # 判斷是否觸發漲停（今日最高價 >= 昨日收盤價 * 1.095）
    limit_up_price = prev["close"] * 1.095
    if latest["high"] >= limit_up_price:
        return {
            "stock_code": stock_code,
            "yahoo_symbol": yahoo_symbol,
            "latest_price": latest["close"],
            "latest_high": latest["high"],
            "latest_low": latest["low"],
            "latest_date": str(latest["date"]),
            "source": f"yahoo_daily:{yahoo_symbol}",
            "score": latest["high"] / prev["close"] - 1.0,  # 用當日最高漲幅作為分數排序
        }
    return None


def select_limit_up_stocks(
    codes: list[str],
    limit: int,
    workers: int,
    lookback_days: int = 5,
) -> list[dict[str, Any]]:
    """平行掃描並選出今日觸及漲停的股票。"""
    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_fetch_limit_up_status, code, lookback_days): code for code in codes}
        done = 0
        total = len(codes)
        for future in concurrent.futures.as_completed(futures):
            done += 1
            if done % 50 == 0 or done == total:
                print(f"\r  掃描股票池進度：{done}/{total}", end="", flush=True)
            try:
                data = future.result()
            except Exception:
                data = None
            if data is not None:
                results.append(data)
    print()

    # 依漲停強度排序
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:limit]


def _estimated_buy_cash_needed(limit_price: float, lots: int) -> float:
    """估算買入指定張數需要占用的現金。"""
    principal = limit_price * lots * LOT_SIZE
    return principal + estimate_fee(principal)


def _max_affordable_lots(cash: float, limit_price: float) -> int:
    """以估算手續費反推現金可負擔的最大張數。"""
    if cash <= 0 or limit_price <= 0:
        return 0

    approx_cost_per_lot = limit_price * LOT_SIZE * (1 + 0.001425)
    lots = max(0, math.floor(cash / approx_cost_per_lot))
    while lots > 0 and _estimated_buy_cash_needed(limit_price, lots) > cash:
        lots -= 1
    return lots


def build_buy_plans(
    selected: list[dict[str, Any]],
    available_balance: float,
    limit: int,
    price_buffer_pct: float,
) -> list[QuickOrderResult]:
    """依可用餘額平均分配，為每檔建立買入計畫，避免估算後超出現金。"""
    if not selected or available_balance <= 0:
        return []

    candidates: list[tuple[dict[str, Any], float]] = []
    for data in selected[:limit]:
        target_price = data["latest_low"] * (1 - price_buffer_pct / 100)
        limit_price = round_to_tick(target_price, "buy")
        if limit_price > 0:
            candidates.append((data, limit_price))

    plans: list[QuickOrderResult] = []
    remaining_cash = float(available_balance)
    remaining_candidates = len(candidates)

    for data, limit_price in candidates:
        if remaining_candidates <= 0:
            break

        per_stock_budget = remaining_cash / remaining_candidates
        lots = _max_affordable_lots(per_stock_budget, limit_price)
        if lots <= 0:
            lots = 1 if _estimated_buy_cash_needed(limit_price, 1) <= remaining_cash else 0
        remaining_candidates -= 1
        if lots <= 0:
            continue

        principal = limit_price * lots * LOT_SIZE
        fee = estimate_fee(principal)
        tax = estimate_tax(principal, "buy")
        cash_change = estimate_cash_change(principal, fee, tax, "buy")
        if remaining_cash + cash_change < -1e-6:
            lots = _max_affordable_lots(remaining_cash, limit_price)
            if lots <= 0:
                continue
            principal = limit_price * lots * LOT_SIZE
            fee = estimate_fee(principal)
            tax = estimate_tax(principal, "buy")
            cash_change = estimate_cash_change(principal, fee, tax, "buy")

        plans.append(QuickOrderResult(
            side="buy",
            stock_code=data["stock_code"],
            stock_name=data.get("name", ""),
            lots=lots,
            limit_price=limit_price,
            latest_date=data["latest_date"],
            latest_high=data["latest_high"],
            latest_low=data["latest_low"],
            latest_close=data["latest_price"],
            data_source=data["source"],
            estimated_principal=principal,
            estimated_fee=fee,
            estimated_tax=tax,
            estimated_cash_change=cash_change,
        ))
        remaining_cash += cash_change

    return plans


# ---------------------------------------------------------------------------
# ④ sell-then-buy-limit-up：持倉分析、賣出決策、再投入漲停股
# ---------------------------------------------------------------------------


def _normalize_code_set(values: list[str] | None) -> set[str]:
    codes: set[str] = set()
    for value in values or []:
        for part in str(value).replace(",", " ").split():
            code = part.strip()
            if code:
                codes.add(code)
    return codes


def _fetch_holding_analysis(
    holding: UserHolding,
    lookback_days: int,
    limit_up_lookback_days: int,
) -> HoldingProfitAnalysis:
    market_row = get_yahoo_daily_row(holding.stock_code, lookback_days)
    limit_up_row = _fetch_limit_up_status(holding.stock_code, limit_up_lookback_days)

    average_price = holding.average_price
    if average_price is not None:
        average_price = float(average_price)
        if average_price <= 0:
            average_price = None

    lots = int(holding.shares)
    market_value = market_row["close"] * lots * LOT_SIZE
    cost_basis = average_price * lots * LOT_SIZE if average_price is not None else None
    unrealized_profit = market_value - cost_basis if cost_basis is not None else None
    unrealized_profit_pct = (
        (market_row["close"] / average_price - 1.0) * 100
        if average_price is not None
        else None
    )

    return HoldingProfitAnalysis(
        stock_code=holding.stock_code,
        stock_name=holding.stock_name,
        lots=lots,
        average_price=average_price,
        latest_date=market_row["date"],
        latest_high=market_row["high"],
        latest_low=market_row["low"],
        latest_close=market_row["close"],
        data_source=market_row["source"],
        hit_limit_up=limit_up_row is not None,
        limit_up_return_pct=limit_up_row["score"] * 100 if limit_up_row else None,
        market_value=market_value,
        cost_basis=cost_basis,
        unrealized_profit=unrealized_profit,
        unrealized_profit_pct=unrealized_profit_pct,
    )


def analyze_holdings(
    holdings: list[UserHolding],
    lookback_days: int,
    limit_up_lookback_days: int,
    workers: int,
) -> list[HoldingProfitAnalysis]:
    if not holdings:
        return []

    results: list[tuple[int, HoldingProfitAnalysis]] = []
    errors: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_item = {
            executor.submit(_fetch_holding_analysis, holding, lookback_days, limit_up_lookback_days): (idx, holding)
            for idx, holding in enumerate(holdings)
        }
        for future in concurrent.futures.as_completed(future_to_item):
            idx, holding = future_to_item[future]
            try:
                results.append((idx, future.result()))
            except Exception as exc:
                errors.append(f"  [Failed] {holding.stock_code} {holding.stock_name}: {exc}")

    if errors:
        print("\n以下持股無法完成損益/漲停分析（將跳過）：")
        for err in errors:
            print(err)

    results.sort(key=lambda item: item[0])
    return [analysis for _, analysis in results]


def choose_sell_analyses(
    analyses: list[HoldingProfitAnalysis],
    sell_rule: str,
    min_profit_pct: float,
    sell_codes: set[str],
) -> list[HoldingProfitAnalysis]:
    selected: list[HoldingProfitAnalysis] = []
    for analysis in analyses:
        analysis.sell_reason = None
        is_manual = analysis.stock_code in sell_codes
        is_profitable = (
            analysis.unrealized_profit_pct is not None
            and analysis.unrealized_profit_pct >= min_profit_pct
        )

        reasons: list[str] = []
        should_sell = False
        if sell_rule == "all":
            should_sell = True
            reasons.append("全部賣出")
        elif sell_rule == "profitable":
            should_sell = is_profitable
        elif sell_rule == "limit-up":
            should_sell = analysis.hit_limit_up
        elif sell_rule == "profitable-or-limit-up":
            should_sell = is_profitable or analysis.hit_limit_up
        elif sell_rule == "manual":
            should_sell = is_manual
        elif sell_rule == "none":
            should_sell = False

        if is_manual and sell_rule != "none":
            should_sell = True
            reasons.append("人工指定")
        if is_profitable and sell_rule in {"profitable", "profitable-or-limit-up"}:
            reasons.append(f"獲利>={min_profit_pct:.2f}%")
        if analysis.hit_limit_up and sell_rule in {"limit-up", "profitable-or-limit-up"}:
            reasons.append("觸及漲停")

        if should_sell:
            analysis.sell_reason = ",".join(dict.fromkeys(reasons)) or sell_rule
            selected.append(analysis)

    return selected


def _sell_plan_from_analysis(
    analysis: HoldingProfitAnalysis,
    price_buffer_pct: float,
) -> QuickOrderResult:
    target_price = analysis.latest_high * (1 + price_buffer_pct / 100)
    limit_price = round_to_tick(target_price, "sell")
    principal = limit_price * analysis.lots * LOT_SIZE
    fee = estimate_fee(principal)
    tax = estimate_tax(principal, "sell")
    cash_change = estimate_cash_change(principal, fee, tax, "sell")
    return QuickOrderResult(
        side="sell",
        stock_code=analysis.stock_code,
        stock_name=analysis.stock_name,
        lots=analysis.lots,
        limit_price=limit_price,
        latest_date=analysis.latest_date,
        latest_high=analysis.latest_high,
        latest_low=analysis.latest_low,
        latest_close=analysis.latest_close,
        data_source=analysis.data_source,
        estimated_principal=principal,
        estimated_fee=fee,
        estimated_tax=tax,
        estimated_cash_change=cash_change,
    )


def build_sell_plans_from_analyses(
    analyses: list[HoldingProfitAnalysis],
    price_buffer_pct: float,
) -> list[QuickOrderResult]:
    return [
        _sell_plan_from_analysis(analysis, price_buffer_pct)
        for analysis in analyses
        if analysis.lots > 0
    ]


def print_holding_analysis(analyses: list[HoldingProfitAnalysis]) -> None:
    rows = []
    for analysis in analyses:
        rows.append({
            "stock_code": analysis.stock_code,
            "stock_name": analysis.stock_name,
            "lots": f"{analysis.lots:,}",
            "avg": "-" if analysis.average_price is None else f"{analysis.average_price:.2f}",
            "close": f"{analysis.latest_close:.2f}",
            "profit": "-" if analysis.unrealized_profit is None else format_money(analysis.unrealized_profit),
            "profit_pct": "-" if analysis.unrealized_profit_pct is None else f"{analysis.unrealized_profit_pct:.2f}%",
            "limit_up": "Y" if analysis.hit_limit_up else "-",
            "reason": analysis.sell_reason or "",
        })
    print_table(
        rows,
        [
            ("stock_code", "代號"),
            ("stock_name", "名稱"),
            ("lots", "張數"),
            ("avg", "均價"),
            ("close", "收盤"),
            ("profit", "未實現損益"),
            ("profit_pct", "報酬率"),
            ("limit_up", "漲停"),
            ("reason", "賣出原因"),
        ],
        right_align={"lots", "avg", "close", "profit", "profit_pct"},
    )


def print_selected_limit_up(selected: list[dict[str, Any]]) -> None:
    rows = [
        {
            "rank": idx,
            "stock_code": data["stock_code"],
            "score": f"{data['score'] * 100:.2f}%",
            "high": f"{data['latest_high']:.2f}",
            "low": f"{data['latest_low']:.2f}",
            "close": f"{data['latest_price']:.2f}",
            "date": data["latest_date"],
        }
        for idx, data in enumerate(selected, 1)
    ]
    print_table(
        rows,
        [
            ("rank", "#"),
            ("stock_code", "代號"),
            ("score", "當日最高漲幅"),
            ("high", "HIGH"),
            ("low", "LOW"),
            ("close", "CLOSE"),
            ("date", "日期"),
        ],
        right_align={"rank", "score", "high", "low", "close"},
    )


def build_sell_then_buy_payload(
    *,
    command: str,
    execute: bool,
    account_available_balance: float,
    estimated_sell_proceeds: float,
    planned_buy_capital: float,
    actual_buy_capital: float | None,
    buy_capital_source: str,
    holding_analysis: list[HoldingProfitAnalysis],
    selected_limit_up: list[dict[str, Any]],
    sell_plans: list[QuickOrderResult],
    buy_plans: list[QuickOrderResult],
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "command": command,
        "execute": execute,
        "account_available_balance": account_available_balance,
        "estimated_sell_proceeds": estimated_sell_proceeds,
        "planned_buy_capital": planned_buy_capital,
        "actual_buy_capital": actual_buy_capital,
        "buy_capital_source": buy_capital_source,
        "holding_analysis": [asdict(item) for item in holding_analysis],
        "selected_limit_up": selected_limit_up,
        "sell_count": len(sell_plans),
        "buy_count": len(buy_plans),
        "sell_plans": [asdict(plan) for plan in sell_plans],
        "buy_plans": [asdict(plan) for plan in buy_plans],
    }


def write_payload_log(payload: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 印出計畫
# ---------------------------------------------------------------------------


def print_plans(plans: list[QuickOrderResult], as_json: bool) -> None:
    if as_json:
        print(json.dumps([asdict(p) for p in plans], ensure_ascii=False, indent=2))
        return
    if not plans:
        print("（無下單計畫）")
        return

    table_rows = [
        {
            "side": p.side.upper(),
            "stock_code": p.stock_code,
            "stock_name": p.stock_name,
            "lots": f"{p.lots:,}",
            "limit": f"{p.limit_price:.2f}",
            "high": f"{p.latest_high:.2f}",
            "low": f"{p.latest_low:.2f}",
            "close": f"{p.latest_close:.2f}",
            "principal": format_money(p.estimated_principal),
            "fee": format_money(p.estimated_fee),
            "tax": format_money(p.estimated_tax),
            "net": format_money(abs(p.estimated_cash_change)),
            "date": p.latest_date,
            "executed": str(p.executed),
            "success": "" if p.success is None else str(p.success),
        }
        for p in plans
    ]
    print_table(
        table_rows,
        [
            ("side", "方向"),
            ("stock_code", "代號"),
            ("stock_name", "名稱"),
            ("lots", "張數"),
            ("limit", "委託限價"),
            ("high", "日線HIGH"),
            ("low", "日線LOW"),
            ("close", "收盤"),
            ("principal", "委託金額"),
            ("fee", "手續費"),
            ("tax", "稅"),
            ("net", "淨現金異動"),
            ("date", "資料日期"),
            ("executed", "已送單"),
            ("success", "結果"),
        ],
        right_align={"lots", "limit", "high", "low", "close", "principal", "fee", "tax", "net"},
    )

    total_net = sum(abs(p.estimated_cash_change) for p in plans)
    side = plans[0].side if plans else ""
    label = "估計支出合計" if side == "buy" else "估計收入合計"
    print(f"\n{label}：{format_money(total_net)} 元  （共 {len(plans)} 檔）")


# ---------------------------------------------------------------------------
# 執行送單
# ---------------------------------------------------------------------------


def execute_plans(
    plans: list[QuickOrderResult],
    account: str,
    password: str,
) -> list[QuickOrderResult]:
    """送出所有計畫委託並回傳附有執行結果的新清單。"""
    executed: list[QuickOrderResult] = []
    for plan in plans:
        if plan.side == "sell":
            success = Sell_Stock(account, password, plan.stock_code, plan.lots, plan.limit_price)
        else:
            success = Buy_Stock(account, password, plan.stock_code, plan.lots, plan.limit_price)
        plan_dict = asdict(plan)
        plan_dict["executed"] = True
        plan_dict["success"] = success
        executed.append(QuickOrderResult(**plan_dict))
    return executed


# ---------------------------------------------------------------------------
# 日誌寫入
# ---------------------------------------------------------------------------


def write_log(
    command: str,
    plans: list[QuickOrderResult],
    execute: bool,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "command": command,
        "execute": execute,
        "count": len(plans),
        "plans": [asdict(p) for p in plans],
    }
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# CLI 解析
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "快速預設交易指令。\n"
            "  sell-all-high：以 Yahoo 日線 HIGH 賣出所有持股全部張數。\n"
            "  buy-top5-low ：以現有餘額全數買入動能最高前 N 檔，委託限價為日線 LOW。\n"
            "  buy-limit-up-low：以現有餘額買入今日觸及漲停的股票。\n"
            "  sell-then-buy-limit-up：分析持倉賣出候選，再買入新的 Top5 漲停股。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subs = parser.add_subparsers(dest="command", required=True)

    # -- sell-all-high -------------------------------------------------------
    sell = subs.add_parser(
        "sell-all-high",
        help="以 Yahoo 日線 HIGH 賣出帳戶所有持股全部張數",
    )
    sell.add_argument(
        "--lookback-days",
        type=int,
        default=14,
        help="查詢日線的追溯天數（預設 14 天）",
    )
    sell.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="在 HIGH 上方加價的百分比（預設 0.0，即直接用 HIGH）",
    )
    sell.add_argument(
        "--workers",
        type=int,
        default=4,
        help="平行查詢 Yahoo 的線程數（預設 4）",
    )
    sell.add_argument(
        "--execute",
        action="store_true",
        help="實際送出賣單（未加此參數為 Dry-run）",
    )
    sell.add_argument(
        "--yes",
        action="store_true",
        help="跳過送單前的 [y/N] 確認提示（配合 --execute 使用）",
    )
    sell.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式輸出計畫",
    )
    sell.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON 日誌輸出路徑（預設：reports/quick_sell_TIMESTAMP.json）",
    )

    # -- buy-top5-low --------------------------------------------------------
    buy = subs.add_parser(
        "buy-top5-low",
        help="以現有餘額全數買入動能最高前 N 檔，委託限價為日線 LOW",
    )
    buy.add_argument(
        "--limit",
        type=int,
        default=5,
        help="選股檔數上限（預設 5）",
    )
    buy.add_argument(
        "--stock-file",
        type=Path,
        default=DEFAULT_STOCK_FILE,
        help="股票池清單檔案路徑",
    )
    buy.add_argument(
        "--lookback-days",
        type=int,
        default=14,
        help="查詢日線的追溯天數（預設 14 天）",
    )
    buy.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="在 LOW 下方折讓的百分比（預設 0.0，即直接用 LOW）",
    )
    buy.add_argument(
        "--min-score",
        type=float,
        default=0.08,
        help="最低動能分數門檻（預設 0.08）",
    )
    buy.add_argument(
        "--workers",
        type=int,
        default=4,
        help="平行查詢 Yahoo 的線程數（預設 4）",
    )
    buy.add_argument(
        "--execute",
        action="store_true",
        help="實際送出買單（未加此參數為 Dry-run）",
    )
    buy.add_argument(
        "--yes",
        action="store_true",
        help="跳過送單前的 [y/N] 確認提示（配合 --execute 使用）",
    )
    buy.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式輸出計畫",
    )
    buy.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON 日誌輸出路徑（預設：reports/quick_buy_TIMESTAMP.json）",
    )

    # -- buy-limit-up-low ----------------------------------------------------
    buylimit = subs.add_parser(
        "buy-limit-up-low",
        help="以現有餘額買入今日觸及漲停的股票，委託限價為日線 LOW",
    )
    buylimit.add_argument(
        "--limit",
        type=int,
        default=5,
        help="選股檔數上限（預設 5）",
    )
    buylimit.add_argument(
        "--stock-file",
        type=Path,
        default=DEFAULT_STOCK_FILE,
        help="股票池清單檔案路徑",
    )
    buylimit.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="在 LOW 下方折讓的百分比（預設 0.0，即直接用 LOW）",
    )
    buylimit.add_argument(
        "--workers",
        type=int,
        default=4,
        help="平行查詢 Yahoo 的線程數（預設 4）",
    )
    buylimit.add_argument(
        "--execute",
        action="store_true",
        help="實際送出買單（未加此參數為 Dry-run）",
    )
    buylimit.add_argument(
        "--yes",
        action="store_true",
        help="跳過送單前的 [y/N] 確認提示（配合 --execute 使用）",
    )
    buylimit.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式輸出計畫",
    )
    buylimit.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON 日誌輸出路徑（預設：reports/quick_buy_limit_TIMESTAMP.json）",
    )

    # -- sell-then-buy-limit-up ---------------------------------------------
    rotate = subs.add_parser(
        "sell-then-buy-limit-up",
        help="分析持倉獲利/漲停，賣出候選後用資金買入新的 Top5 漲停股",
    )
    rotate.add_argument(
        "--limit",
        type=int,
        default=5,
        help="買入漲停股檔數上限（預設 5）",
    )
    rotate.add_argument(
        "--stock-file",
        type=Path,
        default=DEFAULT_STOCK_FILE,
        help="股票池清單檔案路徑",
    )
    rotate.add_argument(
        "--lookback-days",
        type=int,
        default=14,
        help="持倉分析與賣出價查詢日線追溯天數（預設 14 天）",
    )
    rotate.add_argument(
        "--limit-up-lookback-days",
        type=int,
        default=5,
        help="判斷漲停狀態的日線追溯天數（預設 5 天）",
    )
    rotate.add_argument(
        "--sell-rule",
        choices=SELL_RULES,
        default="profitable-or-limit-up",
        help="賣出決策規則（預設 profitable-or-limit-up）",
    )
    rotate.add_argument(
        "--min-profit-pct",
        type=float,
        default=0.0,
        help="獲利賣出門檻百分比，例如 3 表示 3%%（預設 0）",
    )
    rotate.add_argument(
        "--sell-codes",
        nargs="*",
        default=[],
        help="額外指定賣出的股票代號，可用空白或逗號分隔",
    )
    rotate.add_argument(
        "--sell-price-buffer-pct",
        type=float,
        default=0.0,
        help="賣出時在 HIGH 上方加價的百分比（預設 0.0）",
    )
    rotate.add_argument(
        "--buy-price-buffer-pct",
        type=float,
        default=0.0,
        help="買入時在 LOW 下方折讓的百分比（預設 0.0）",
    )
    rotate.add_argument(
        "--include-held-candidates",
        action="store_true",
        help="掃描買入候選時允許納入目前持股（預設排除，尋找新的漲停股）",
    )
    rotate.add_argument(
        "--use-estimated-proceeds-for-buy",
        action="store_true",
        help="正式送單時用 dry-run 估算賣出款建立買單；預設會賣出後重新查詢實際可用餘額",
    )
    rotate.add_argument(
        "--workers",
        type=int,
        default=4,
        help="平行查詢 Yahoo 的線程數（預設 4）",
    )
    rotate.add_argument(
        "--execute",
        action="store_true",
        help="實際送出賣單與買單（未加此參數為 Dry-run）",
    )
    rotate.add_argument(
        "--yes",
        action="store_true",
        help="跳過送單前的 [y/N] 確認提示（配合 --execute 使用）",
    )
    rotate.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式輸出整合計畫",
    )
    rotate.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON 日誌輸出路徑（預設：reports/quick_sell_then_buy_limit_TIMESTAMP.json）",
    )

    return parser


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------


def main() -> None:
    args = build_parser().parse_args()
    account, password = load_credentials()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # =========================================================
    # sell-all-high
    # =========================================================
    if args.command == "sell-all-high":
        print("查詢目前帳戶持倉...")
        holdings = Get_Normalized_User_Stocks(account, password)
        if not holdings:
            print("目前帳戶沒有任何持股。")
            return

        print(f"  找到 {len(holdings)} 檔持股，開始查詢 Yahoo 日線 HIGH...")
        plans = build_sell_all_high_plans(
            holdings,
            lookback_days=args.lookback_days,
            price_buffer_pct=args.price_buffer_pct,
            workers=args.workers,
        )

        if not plans:
            print("無法取得任何持股的市場資料，操作取消。")
            return

        print()
        print("=" * 60)
        print("賣出計畫預覽（以 Yahoo 日線 HIGH 委託）")
        print("=" * 60)
        print_plans(plans, args.json)
        print()

        if args.execute:
            if not args.yes and not confirm("[警告] 確認送出以上所有賣單"):
                print("已取消，無任何委託被送出。")
                return
            plans = execute_plans(plans, account, password)
            print("\n送單完成，執行結果：")
            print_plans(plans, args.json)
        else:
            print("[Dry-run] 加上 --execute 才會真正送出委託。")

        log_path = args.log_output or DEFAULT_LOG_DIR / f"quick_sell_{timestamp}.json"
        write_log("sell-all-high", plans, args.execute, log_path)
        print(f"\n日誌已寫入：{log_path}")

    # =========================================================
    # buy-top5-low
    # =========================================================
    elif args.command == "buy-top5-low":
        # 1. 查詢可用餘額
        print("查詢帳戶可用餘額...")
        try:
            summary = Get_User_Account_Summary(account, password)
            available_balance = float(summary.get("available_balance", 0))
            
            print(f"  可用餘額：{format_money(available_balance)} 元")
        except Exception as exc:
            print(f"  無法查詢帳戶餘額（{exc}）")
            print("  請確認平台連線後再執行，或使用 portfolio_trade.py 手動分批買入。")
            return

        if available_balance <= 0:
            print("可用餘額不足，無法執行買入操作。")
            return

        # 2. 載入股票池
        stock_file = args.stock_file
        if not stock_file.exists():
            print(f"找不到股票池檔案：{stock_file}")
            return
        codes = _load_stock_codes(stock_file)
        print(f"\n股票池：{len(codes)} 檔股票（來源：{stock_file.name}）")
        print(f"掃描動能分數，選取前 {args.limit} 檔（最低分數門檻：{args.min_score}）...")

        # 3. 選股
        selected = select_top_stocks(
            codes,
            limit=args.limit,
            min_score=args.min_score,
            lookback_days=args.lookback_days,
            workers=args.workers,
        )

        if not selected:
            print("沒有股票通過動能分數門檻，操作取消。")
            return

        print(f"\n  選出 {len(selected)} 檔股票：")
        for i, s in enumerate(selected, 1):
            print(
                f"  {i}. {s['stock_code']}  score={s['score']:.4f}  "
                f"HIGH={s['latest_high']:.2f}  LOW={s['latest_low']:.2f}  "
                f"CLOSE={s['latest_price']:.2f}  日期={s['latest_date']}"
            )

        # 4. 建立買入計畫
        plans = build_buy_plans(
            selected,
            available_balance=available_balance,
            limit=args.limit,
            price_buffer_pct=args.price_buffer_pct,
        )

        if not plans:
            print("無法建立任何有效的買入計畫。")
            return

        print()
        print("=" * 60)
        print("買入計畫預覽（以 Yahoo 日線 LOW 委託，餘額均分）")
        print("=" * 60)
        print_plans(plans, args.json)
        print()

        # 5. 送單
        if args.execute:
            if not args.yes and not confirm("確認送出以上所有買單"):
                print("已取消，無任何委託被送出。")
                return
            plans = execute_plans(plans, account, password)
            print("\n送單完成，執行結果：")
            print_plans(plans, args.json)
        else:
            print("Dry-run 模式：加上 --execute 才會真正送出委託。")

        log_path = args.log_output or DEFAULT_LOG_DIR / f"quick_buy_{timestamp}.json"
        write_log("buy-top5-low", plans, args.execute, log_path)
        print(f"\n日誌已寫入：{log_path}")

    # =========================================================
    # buy-limit-up-low
    # =========================================================
    elif args.command == "buy-limit-up-low":
        # 1. 查詢可用餘額
        print("查詢帳戶可用餘額...")
        try:
            summary = Get_User_Account_Summary(account, password)
            available_balance = float(summary.get("available_balance", 0))
            available_balance = float(115853329)
            print(f"  可用餘額：{format_money(available_balance)} 元")
        except Exception as exc:
            print(f"  無法查詢帳戶餘額（{exc}）")
            return

        if available_balance <= 0:
            print("可用餘額不足，無法執行買入操作。")
            return

        # 2. 載入股票池
        stock_file = args.stock_file
        if not stock_file.exists():
            print(f"找不到股票池檔案：{stock_file}")
            return
        codes = _load_stock_codes(stock_file)
        print(f"\n股票池：{len(codes)} 檔股票（來源：{stock_file.name}）")
        print(f"掃描今日漲停股票，選取前 {args.limit} 檔...")

        # 3. 選股
        selected = select_limit_up_stocks(
            codes,
            limit=args.limit,
            workers=args.workers,
        )

        if not selected:
            print("今日股票池內沒有觸發漲停的股票，操作取消。")
            return

        print(f"\n  選出 {len(selected)} 檔漲停股票：")
        for i, s in enumerate(selected, 1):
            print(
                f"  {i}. {s['stock_code']}  漲幅={s['score']*100:.2f}%  "
                f"HIGH={s['latest_high']:.2f}  LOW={s['latest_low']:.2f}  "
                f"CLOSE={s['latest_price']:.2f}  日期={s['latest_date']}"
            )

        # 4. 建立買入計畫
        plans = build_buy_plans(
            selected,
            available_balance=available_balance,
            limit=args.limit,
            price_buffer_pct=args.price_buffer_pct,
        )

        if not plans:
            print("無法建立任何有效的買入計畫。")
            return

        print()
        print("=" * 60)
        print("買入計畫預覽（以 Yahoo 日線 LOW 委託，餘額均分）")
        print("=" * 60)
        print_plans(plans, args.json)
        print()

        # 5. 送單
        if args.execute:
            if not args.yes and not confirm("確認送出以上所有買單"):
                print("已取消，無任何委託被送出。")
                return
            plans = execute_plans(plans, account, password)
            print("\n送單完成，執行結果：")
            print_plans(plans, args.json)
        else:
            print("Dry-run 模式：加上 --execute 才會真正送出委託。")

        log_path = args.log_output or DEFAULT_LOG_DIR / f"quick_buy_limit_{timestamp}.json"
        write_log("buy-limit-up-low", plans, args.execute, log_path)
        print(f"\n日誌已寫入：{log_path}")

    # =========================================================
    # sell-then-buy-limit-up
    # =========================================================
    elif args.command == "sell-then-buy-limit-up":
        print("查詢帳戶可用餘額與目前持倉...")
        try:
            summary = Get_User_Account_Summary(account, password)
            available_balance = float(summary.get("available_balance", 0))
            holdings = Get_Normalized_User_Stocks(account, password)
        except Exception as exc:
            print(f"  無法查詢帳戶資料（{exc}）")
            return

        print(f"  可用餘額：{format_money(available_balance)} 元")
        print(f"  目前持股：{len(holdings)} 檔")

        analyses: list[HoldingProfitAnalysis] = []
        sell_plans: list[QuickOrderResult] = []
        if holdings:
            print("\n分析持倉即時損益與漲停狀態...")
            analyses = analyze_holdings(
                holdings,
                lookback_days=args.lookback_days,
                limit_up_lookback_days=args.limit_up_lookback_days,
                workers=args.workers,
            )
            sell_codes = _normalize_code_set(args.sell_codes)
            selected_analyses = choose_sell_analyses(
                analyses,
                sell_rule=args.sell_rule,
                min_profit_pct=args.min_profit_pct,
                sell_codes=sell_codes,
            )
            sell_plans = build_sell_plans_from_analyses(
                selected_analyses,
                price_buffer_pct=args.sell_price_buffer_pct,
            )

            print()
            print("=" * 72)
            print("持倉分析與賣出決策")
            print("=" * 72)
            if args.json:
                print(json.dumps([asdict(item) for item in analyses], ensure_ascii=False, indent=2))
            else:
                print_holding_analysis(analyses)
        else:
            print("目前沒有持股，將只用可用餘額建立買入計畫。")

        estimated_sell_proceeds = sum(plan.estimated_cash_change for plan in sell_plans)
        planned_buy_capital = available_balance + estimated_sell_proceeds
        actual_buy_capital: float | None = None
        buy_capital_source = "estimated_post_sell"

        print()
        print("=" * 72)
        print("賣出計畫預覽（以 Yahoo 日線 HIGH 委託）")
        print("=" * 72)
        print_plans(sell_plans, args.json)

        print()
        print("資金摘要")
        print("-" * 72)
        print(f"目前可用餘額：{format_money(available_balance)} 元")
        print(f"估計賣出入帳：{format_money(estimated_sell_proceeds)} 元")
        print(f"預估買入資金：{format_money(planned_buy_capital)} 元")

        selected: list[dict[str, Any]] = []
        buy_plans: list[QuickOrderResult] = []
        if planned_buy_capital <= 0:
            print("\n預估買入資金不足，將不建立買入計畫。")
        else:
            stock_file = args.stock_file
            if not stock_file.exists():
                print(f"\n找不到股票池檔案：{stock_file}")
                return
            codes = _load_stock_codes(stock_file)
            if not args.include_held_candidates:
                held_codes = {holding.stock_code for holding in holdings}
                codes = [code for code in codes if code not in held_codes]
            print(f"\n股票池：{len(codes)} 檔股票（來源：{stock_file.name}）")
            print(f"掃描新的漲停股票，選取前 {args.limit} 檔...")

            selected = select_limit_up_stocks(
                codes,
                limit=args.limit,
                workers=args.workers,
                lookback_days=args.limit_up_lookback_days,
            )

            if selected:
                print()
                print("=" * 72)
                print("新的 Top 漲停股票")
                print("=" * 72)
                if args.json:
                    print(json.dumps(selected, ensure_ascii=False, indent=2))
                else:
                    print_selected_limit_up(selected)

                buy_plans = build_buy_plans(
                    selected,
                    available_balance=planned_buy_capital,
                    limit=args.limit,
                    price_buffer_pct=args.buy_price_buffer_pct,
                )
            else:
                print("股票池內沒有新的觸及漲停股票。")

        print()
        print("=" * 72)
        print("買入計畫預覽（以 Yahoo 日線 LOW 委託，預估資金 all-in 分配）")
        print("=" * 72)
        print_plans(buy_plans, args.json)
        print()

        if args.execute:
            if not args.yes and not confirm(
                f"[警告] 將送出 {len(sell_plans)} 筆賣單，接著建立/送出買單"
            ):
                print("已取消，無任何委託被送出。")
                return

            if sell_plans:
                print("\n送出賣單...")
                sell_plans = execute_plans(sell_plans, account, password)
                print("賣單送出完成：")
                print_plans(sell_plans, args.json)
            else:
                print("\n無賣出計畫，略過賣單送出。")

            if args.use_estimated_proceeds_for_buy:
                actual_buy_capital = planned_buy_capital
                buy_capital_source = "estimated_post_sell"
                buy_plans_to_execute = buy_plans
            else:
                print("\n重新查詢賣出後實際可用餘額，建立正式買入計畫...")
                try:
                    refreshed_summary = Get_User_Account_Summary(account, password)
                    actual_buy_capital = float(refreshed_summary.get("available_balance", 0))
                except Exception as exc:
                    print(f"  無法重新查詢帳戶餘額（{exc}），將不送出買單。")
                    actual_buy_capital = 0.0
                buy_capital_source = "refreshed_available_balance"
                buy_plans_to_execute = build_buy_plans(
                    selected,
                    available_balance=actual_buy_capital,
                    limit=args.limit,
                    price_buffer_pct=args.buy_price_buffer_pct,
                )
                buy_plans = buy_plans_to_execute
                print(f"  實際可用餘額：{format_money(actual_buy_capital)} 元")
                print("正式買入計畫：")
                print_plans(buy_plans, args.json)

            if buy_plans_to_execute:
                print("\n送出買單...")
                buy_plans = execute_plans(buy_plans_to_execute, account, password)
                print("買單送出完成：")
                print_plans(buy_plans, args.json)
            else:
                print("\n無買入計畫，略過買單送出。")
        else:
            print("Dry-run 模式：加上 --execute 才會真正送出委託。")

        payload = build_sell_then_buy_payload(
            command="sell-then-buy-limit-up",
            execute=args.execute,
            account_available_balance=available_balance,
            estimated_sell_proceeds=estimated_sell_proceeds,
            planned_buy_capital=planned_buy_capital,
            actual_buy_capital=actual_buy_capital,
            buy_capital_source=buy_capital_source,
            holding_analysis=analyses,
            selected_limit_up=selected,
            sell_plans=sell_plans,
            buy_plans=buy_plans,
        )
        if args.json:
            print()
            print("=" * 72)
            print("整合計畫 JSON")
            print("=" * 72)
            print(json.dumps(payload, ensure_ascii=False, indent=2))

        log_path = args.log_output or DEFAULT_LOG_DIR / f"quick_sell_then_buy_limit_{timestamp}.json"
        write_payload_log(payload, log_path)
        print(f"\n日誌已寫入：{log_path}")


if __name__ == "__main__":
    main()
