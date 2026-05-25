from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from stock_api import (  # noqa: E402
    Buy_Stock,
    Get_User_Account_Summary,
    Sell_Stock,
)
from stock_pool import (  # noqa: E402
    DEFAULT_STOCK_FILE,
    DEFAULT_SYMBOL_MAP,
    load_symbol_map,
    parse_stock_codes,
    yahoo_symbol_for,
)

LOT_SIZE = 1000
DEFAULT_OUTPUT_DIR = ROOT_DIR / "reports"
YAHOO_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
DEFAULT_MIN_SCORE = 0.08
DEFAULT_EXPECTED_RETURN_SCALE = 0.15
DEFAULT_EXPECTED_RETURN_CAP_PCT = 12.0
TAIPEI_TZ = ZoneInfo("Asia/Taipei")


def display_width(value: object) -> int:
    """Return terminal display width, accounting for CJK full-width chars."""

    text = "" if value is None else str(value)
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        width += 2 if unicodedata.east_asian_width(char) in {"F", "W"} else 1
    return width


def pad_cell(value: object, width: int, *, align: str = "left") -> str:
    """Pad one table cell to a terminal display width."""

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
    """Print a compact ASCII table with width-aware alignment."""

    if not rows:
        print("(no rows)")
        return

    right_align = right_align or set()
    widths: dict[str, int] = {}
    for key, header in columns:
        widths[key] = display_width(header)
        for row in rows:
            widths[key] = max(widths[key], display_width(row.get(key, "")))

    def render_row(row: dict[str, object], *, header: bool = False) -> str:
        cells = []
        for key, label in columns:
            align = "left" if header or key not in right_align else "right"
            cells.append(
                pad_cell(label if header else row.get(key, ""), widths[key], align=align)
            )
        return " | ".join(cells)

    print(render_row({}, header=True))
    print("-+-".join("-" * widths[key] for key, _ in columns))
    for row in rows:
        print(render_row(row))


@dataclass(frozen=True)
class TrendRecord:
    """一檔股票的近期 Yahoo Finance 日線趨勢摘要。"""

    code: str
    name: str
    market: str
    yahoo_symbol: str
    latest_date: str
    latest_price: float
    latest_high: float
    latest_low: float
    day_range_position: float
    data_source: str
    ret_5d: float
    ret_20d: float
    ret_60d: float
    vol_ratio_20d: float
    above_ma20: bool
    score: float


@dataclass
class OrderPlan:
    """手動下單前的單筆計畫。"""

    rank: int
    side: str
    code: str
    name: str
    market: str
    yahoo_symbol: str
    latest_date: str
    latest_price: float
    limit_price: float
    stock_shares: int
    estimated_amount: float
    ret_5d: float
    ret_20d: float
    ret_60d: float
    vol_ratio_20d: float
    score: float
    expected_return: float
    expected_profit: float
    cash_after_order: float | None = None
    executed: bool = False
    success: bool | None = None


@dataclass(frozen=True)
class FetchIssue:
    """單一股票未能進入趨勢資料集的原因。"""

    code: str
    name: str
    market: str
    yahoo_symbol: str | None
    stage: str
    reason: str


@dataclass(frozen=True)
class TrendFetchResult:
    """抓取一檔股票後的成功資料或排除原因。"""

    record: TrendRecord | None
    issue: FetchIssue | None


@dataclass(frozen=True)
class SelectionDiagnostics:
    """選股漏斗摘要，協助解釋為何未滿 --limit。"""

    requested_limit: int
    trend_count: int
    affordable_count: int
    over_budget_count: int
    score_passed_count: int
    below_score_count: int
    primary_count: int
    fallback_candidate_count: int
    selected_from_primary: int
    selected_from_fallback: int
    selected_count: int


@dataclass(frozen=True)
class SelectionResult:
    """選股結果與中間集合。"""

    selected: list[TrendRecord]
    affordable: list[TrendRecord]
    over_budget: list[TrendRecord]
    score_passed: list[TrendRecord]
    below_score: list[TrendRecord]
    primary: list[TrendRecord]
    fallback_candidates: list[TrendRecord]
    selected_from_primary: list[TrendRecord]
    selected_from_fallback: list[TrendRecord]
    diagnostics: SelectionDiagnostics


def make_fetch_issue(
    code: str,
    info: dict[str, str],
    stage: str,
    reason: str,
    yahoo_symbol: str | None = None,
) -> FetchIssue:
    """建立一致的抓價診斷紀錄。"""
    market = info.get("type", "")
    return FetchIssue(
        code=code,
        name=info.get("name", code),
        market=market,
        yahoo_symbol=yahoo_symbol,
        stage=stage,
        reason=reason,
    )


def pct_change(current: float, previous: float) -> float:
    """計算報酬率。"""
    if previous == 0 or math.isnan(previous):
        return float("nan")
    return current / previous - 1.0


def zero_if_nan(value: float) -> float:
    """將 NaN 視為 0，避免排序分數失效。"""
    return 0.0 if math.isnan(value) else value


def range_position(price: float, low: float, high: float) -> float:
    """Return where price sits in the day's range: low=0, high=1."""

    if high <= low:
        return 0.5
    return max(0.0, min(1.0, (price - low) / (high - low)))


def fetch_intraday_snapshot(
    yahoo_symbol: str,
    retries: int,
) -> dict[str, Any]:
    """Fetch Yahoo 1-minute bars and summarize high/low up to latest bar."""

    url = YAHOO_CHART_URL.format(symbol=yahoo_symbol)
    # Taiwan tickers often return empty bars for range=1d even when 5d has
    # usable 1-minute data. Fetch a wider range, then keep only the latest
    # local trading day.
    params = {"range": "5d", "interval": "1m"}
    headers = {"User-Agent": "Mozilla/5.0"}
    session = requests.Session()
    raw: dict[str, Any] | None = None

    for attempt in range(retries):
        response = session.get(url, params=params, headers=headers, timeout=20)
        if response.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        response.raise_for_status()
        raw = response.json()
        break

    if raw is None:
        raise RuntimeError(f"{yahoo_symbol} intraday data was rate limited")

    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        raise RuntimeError(f"{yahoo_symbol} intraday data returned no result")

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    rows = []
    for timestamp, close, high, low in zip(
        result.get("timestamp") or [],
        quote.get("close") or [],
        quote.get("high") or [],
        quote.get("low") or [],
    ):
        if high is None or low is None:
            continue
        local_time = datetime.fromtimestamp(
            int(timestamp),
            tz=timezone.utc,
        ).astimezone(TAIPEI_TZ)
        rows.append(
            {
                "timestamp": int(timestamp),
                "local_time": local_time,
                "local_date": local_time.date(),
                "close": float(close if close is not None else high),
                "high": float(high),
                "low": float(low),
            }
        )
    if not rows:
        raise RuntimeError(f"{yahoo_symbol} intraday data has no usable bars")

    latest_local_date = max(row["local_date"] for row in rows)
    day_rows = [row for row in rows if row["local_date"] == latest_local_date]
    latest = day_rows[-1]
    latest_time = latest["local_time"]
    return {
        "latest_date": latest_time.isoformat(timespec="minutes"),
        "latest_price": latest["close"],
        "latest_high": max(row["high"] for row in day_rows),
        "latest_low": min(row["low"] for row in day_rows),
        "data_source": f"yahoo_intraday_1m:{yahoo_symbol}",
    }


def apply_range_score(
    score: float,
    side: str,
    position: float,
    weight: float,
) -> float:
    """Adjust score by today's high/low position."""

    if weight <= 0:
        return score
    if side == "buy":
        return score + (1.0 - position) * weight
    return score + position * weight


def fetch_trend(
    code: str,
    info: dict[str, str],
    range_value: str,
    retries: int,
    side: str,
    intraday: bool,
    range_position_weight: float,
) -> TrendFetchResult:
    """抓取一檔股票的 Yahoo Finance 日線並計算動能分數。"""
    if not info:
        return TrendFetchResult(
            record=None,
            issue=make_fetch_issue(
                code,
                info,
                "symbol_map",
                "股票代號不在 stock_symbol_map.json 中",
            ),
        )

    market = info.get("type", "")
    yahoo_symbol = yahoo_symbol_for(code, market)
    if yahoo_symbol is None:
        return TrendFetchResult(
            record=None,
            issue=make_fetch_issue(
                code,
                info,
                "unsupported_market",
                f"市場類別 {market or '(空白)'} 無法轉成 Yahoo Finance ticker",
            ),
        )

    url = YAHOO_CHART_URL.format(symbol=yahoo_symbol)
    params = {"range": range_value, "interval": "1d"}
    headers = {"User-Agent": "Mozilla/5.0"}
    session = requests.Session()
    raw: dict[str, Any] | None = None

    for attempt in range(retries):
        response = session.get(url, params=params, headers=headers, timeout=20)
        if response.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        response.raise_for_status()
        raw = response.json()
        break

    if raw is None:
        return TrendFetchResult(
            record=None,
            issue=make_fetch_issue(
                code,
                info,
                "rate_limit",
                f"{yahoo_symbol} 被 Yahoo Finance 暫時限流",
                yahoo_symbol,
            ),
        )

    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        return TrendFetchResult(
            record=None,
            issue=make_fetch_issue(
                code,
                info,
                "yahoo_no_result",
                "Yahoo Finance 沒有回傳 chart result",
                yahoo_symbol,
            ),
        )

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    rows: list[dict[str, Any]] = []
    for timestamp, close, volume, high, low in zip(
        result.get("timestamp") or [],
        quote.get("close") or [],
        quote.get("volume") or [],
        quote.get("high") or [],
        quote.get("low") or [],
    ):
        if close is None:
            continue
        rows.append({
            "date": pd.to_datetime(timestamp, unit="s", utc=True)
            .tz_convert("Asia/Taipei")
            .date(),
            "close": float(close),
            "high": float(high) if high is not None else float(close),
            "low": float(low) if low is not None else float(close),
            "volume": float(volume or 0),
        })

    df = pd.DataFrame(rows).dropna()
    if len(df) < 21:
        return TrendFetchResult(
            record=None,
            issue=make_fetch_issue(
                code,
                info,
                "insufficient_history",
                f"有效日線只有 {len(df)} 筆，至少需要 21 筆才能計算 20 日報酬",
                yahoo_symbol,
            ),
        )

    latest = df.iloc[-1]
    latest_price = float(latest["close"])
    latest_high = float(latest["high"])
    latest_low = float(latest["low"])
    latest_date = str(latest["date"])
    data_source = f"yahoo_daily:{yahoo_symbol}"

    if intraday:
        intraday_snapshot = fetch_intraday_snapshot(yahoo_symbol, retries)
        latest_price = float(intraday_snapshot["latest_price"])
        latest_high = float(intraday_snapshot["latest_high"])
        latest_low = float(intraday_snapshot["latest_low"])
        latest_date = str(intraday_snapshot["latest_date"])
        data_source = str(intraday_snapshot["data_source"])

    day_position = range_position(latest_price, latest_low, latest_high)
    ma20 = float(df["close"].tail(20).mean())
    avg_volume20 = float(df["volume"].tail(20).mean())

    ret_5d = (
        pct_change(latest_price, float(df.iloc[-6]["close"]))
        if len(df) >= 6
        else float("nan")
    )
    ret_20d = (
        pct_change(latest_price, float(df.iloc[-21]["close"]))
        if len(df) >= 21
        else float("nan")
    )
    ret_60d = (
        pct_change(latest_price, float(df.iloc[-61]["close"]))
        if len(df) >= 61
        else float("nan")
    )
    vol_ratio_20d = float(latest["volume"]) / avg_volume20 if avg_volume20 else 0.0

    score = (
        zero_if_nan(ret_20d) * 0.55
        + zero_if_nan(ret_5d) * 0.25
        + zero_if_nan(ret_60d) * 0.15
        + (min(vol_ratio_20d, 3.0) - 1.0) * 0.02
    )
    above_ma20 = latest_price > ma20
    if above_ma20:
        score += 0.03
    score = apply_range_score(
        score,
        side,
        day_position,
        range_position_weight,
    )

    return TrendFetchResult(
        record=TrendRecord(
            code=code,
            name=info.get("name", code),
            market=market,
            yahoo_symbol=yahoo_symbol,
            latest_date=latest_date,
            latest_price=latest_price,
            latest_high=latest_high,
            latest_low=latest_low,
            day_range_position=day_position,
            data_source=data_source,
            ret_5d=ret_5d,
            ret_20d=ret_20d,
            ret_60d=ret_60d,
            vol_ratio_20d=vol_ratio_20d,
            above_ma20=above_ma20,
            score=score,
        ),
        issue=None,
    )


def fetch_all_trends(
    codes: list[str],
    symbol_map: dict[str, dict[str, str]],
    range_value: str,
    retries: int,
    workers: int,
    side: str,
    intraday: bool,
    range_position_weight: float,
) -> tuple[list[TrendRecord], list[FetchIssue]]:
    """平行抓取股票池趨勢。"""
    records: list[TrendRecord] = []
    issues: list[FetchIssue] = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                fetch_trend,
                code,
                symbol_map.get(code, {}),
                range_value,
                retries,
                side,
                intraday,
                range_position_weight,
            ): code
            for code in codes
        }
        for future in concurrent.futures.as_completed(futures):
            code = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                info = symbol_map.get(code, {})
                issues.append(
                    make_fetch_issue(
                        code,
                        info,
                        "exception",
                        f"{type(exc).__name__}: {exc}",
                        yahoo_symbol_for(code, info.get("type", "")),
                    )
                )
                continue
            if result.record is not None:
                records.append(result.record)
            if result.issue is not None:
                issues.append(result.issue)

    return records, issues


def tick_size(price: float) -> float:
    """台股常用跳動單位。"""
    if price < 10:
        return 0.01
    if price < 50:
        return 0.05
    if price < 100:
        return 0.1
    if price < 500:
        return 0.5
    if price < 1000:
        return 1.0
    return 5.0


def round_to_tick(price: float, side: str) -> float:
    """依買賣方向把價格取到合法跳動單位。"""
    step = tick_size(price)
    if side == "buy":
        return math.floor(price / step) * step
    return math.ceil(price / step) * step


def plan_limit_price(
    trend: TrendRecord,
    side: str,
    price_buffer_pct: float,
) -> float:
    """依交易方向與緩衝比例計算委託限價（買在 low，賣在 high）。"""
    base_price = trend.latest_low if side == "buy" else trend.latest_high
    multiplier = 1 + price_buffer_pct if side == "buy" else 1 - price_buffer_pct
    return round_to_tick(base_price * multiplier, side)


def estimated_order_amount(
    trend: TrendRecord,
    side: str,
    stock_shares: int,
    price_buffer_pct: float,
) -> float:
    """以實際下單限價估算單筆金額。"""
    limit_price = plan_limit_price(trend, side, price_buffer_pct)
    return limit_price * LOT_SIZE * stock_shares


def estimate_expected_return(
    score: float,
    scale: float,
    cap_pct: float,
) -> float:
    """將動能分數保守轉換成預期報酬率。"""
    if math.isnan(score) or score <= 0 or scale <= 0 or cap_pct <= 0:
        return 0.0
    return min(score * scale, cap_pct / 100)


def estimate_transaction_costs(amount: float, side: str) -> float:
    """計算手續費與證交稅。"""
    fee = max(20.0, amount * 0.001425)
    tax = amount * 0.003 if side == "sell" else 0.0
    return fee + tax


def update_cash_after_orders(
    plans: list[OrderPlan],
    starting_cash: float | None,
) -> None:
    """依照下單順序估算每筆成交後的剩餘現金（包含交易成本）。"""
    if starting_cash is None:
        for plan in plans:
            plan.cash_after_order = None
        return

    cash = starting_cash
    for plan in plans:
        cost = estimate_transaction_costs(plan.estimated_amount, plan.side)
        if plan.side == "buy":
            cash -= (plan.estimated_amount + cost)
        else:
            cash += (plan.estimated_amount - cost)
        plan.cash_after_order = cash


def resolve_effective_order_budget(
    max_order_value: float,
    starting_cash: float | None,
    side: str,
    allow_cash_overrun: bool,
) -> float:
    """Resolve the strict total budget used for order selection."""

    budget_candidates: list[float] = []
    if max_order_value > 0:
        budget_candidates.append(max_order_value)
    if (
        side == "buy"
        and starting_cash is not None
        and starting_cash > 0
        and not allow_cash_overrun
    ):
        budget_candidates.append(starting_cash)
    return min(budget_candidates) if budget_candidates else 0.0


def enforce_buy_cash_limit(
    plans: list[OrderPlan],
    starting_cash: float | None,
    *,
    allow_cash_overrun: bool,
) -> tuple[list[OrderPlan], list[OrderPlan]]:
    """Drop buy plans that would exceed cash after estimated fees."""

    if allow_cash_overrun or starting_cash is None:
        return plans, []
    if not plans or any(plan.side != "buy" for plan in plans):
        return plans, []

    kept: list[OrderPlan] = []
    dropped: list[OrderPlan] = []
    cash = starting_cash
    for plan in plans:
        impact = plan.estimated_amount + estimate_transaction_costs(
            plan.estimated_amount,
            plan.side,
        )
        if impact <= cash:
            kept.append(plan)
            cash -= impact
        else:
            plan.cash_after_order = None
            dropped.append(plan)

    update_cash_after_orders(kept, starting_cash)
    return kept, dropped


def primary_filter_reasons(trend: TrendRecord) -> list[str]:
    """列出未通過主動能篩選的原因。"""
    reasons: list[str] = []
    if math.isnan(trend.ret_5d) or trend.ret_5d <= 0:
        reasons.append("5日報酬<=0")
    if math.isnan(trend.ret_20d) or trend.ret_20d <= 0:
        reasons.append("20日報酬<=0")
    if not trend.above_ma20:
        reasons.append("跌破20日均線")
    return reasons


def selection_block_reasons(
    trend: TrendRecord,
    over_budget_codes: set[str],
    below_score_codes: set[str],
) -> list[str]:
    """列出股票未進入主篩選池的完整原因。"""
    reasons: list[str] = []
    if trend.code in over_budget_codes:
        reasons.append("超過單筆上限")
    if trend.code in below_score_codes:
        reasons.append("低於分數閾值")
    reasons.extend(primary_filter_reasons(trend))
    return reasons


def analyze_selection(
    trends: list[TrendRecord],
    limit: int,
    stock_shares: int,
    max_order_value: float,
    side: str,
    price_buffer_pct: float,
    min_score: float,
    allow_budget_overshoot: bool = False,
) -> SelectionResult:
    """依總金額上限與動能規則選出下單候選，並保留篩選診斷。"""
    score_passed = [
        trend for trend in trends
        if trend.score >= min_score
    ]
    below_score = [
        trend for trend in trends
        if trend.score < min_score
    ]
    primary = [
        trend
        for trend in score_passed
        if not primary_filter_reasons(trend)
    ]
    sorted_primary = sorted(
        primary,
        key=lambda trend: trend.score,
        reverse=True,
    )

    selected_codes = {trend.code for trend in sorted_primary}
    fallback_candidates = [
        trend for trend in score_passed
        if trend.code not in selected_codes
    ]
    sorted_fallback = sorted(
        fallback_candidates,
        key=lambda trend: trend.score,
        reverse=True,
    )

    selected_from_primary = []
    selected_from_fallback = []
    selected = []
    over_budget = []
    current_total = 0.0

    # 先從 primary 選
    for trend in sorted_primary:
        if len(selected) >= limit:
            break
        if max_order_value > 0 and current_total >= max_order_value:
            over_budget.append(trend)
            continue

        amount = estimated_order_amount(trend, side, stock_shares, price_buffer_pct)
        if max_order_value > 0 and current_total + amount > max_order_value:
            # 判斷加上這筆是否比不加更接近目標總額（允許稍微超額，但不允許超額太多）
            if not allow_budget_overshoot:
                over_budget.append(trend)
                continue
            if (current_total + amount) - max_order_value > max_order_value - current_total:
                over_budget.append(trend)
                continue

        selected_from_primary.append(trend)
        selected.append(trend)
        current_total += amount

    # 再從 fallback 選
    for trend in sorted_fallback:
        if len(selected) >= limit:
            break
        if max_order_value > 0 and current_total >= max_order_value:
            over_budget.append(trend)
            continue

        amount = estimated_order_amount(trend, side, stock_shares, price_buffer_pct)
        if max_order_value > 0 and current_total + amount > max_order_value:
            if not allow_budget_overshoot:
                over_budget.append(trend)
                continue
            if (current_total + amount) - max_order_value > max_order_value - current_total:
                over_budget.append(trend)
                continue

        selected_from_fallback.append(trend)
        selected.append(trend)
        current_total += amount

    affordable = [t for t in trends if t not in over_budget]

    diagnostics = SelectionDiagnostics(
        requested_limit=limit,
        trend_count=len(trends),
        affordable_count=len(affordable),
        over_budget_count=len(over_budget),
        score_passed_count=len(score_passed),
        below_score_count=len(below_score),
        primary_count=len(primary),
        fallback_candidate_count=len(fallback_candidates),
        selected_from_primary=len(selected_from_primary),
        selected_from_fallback=len(selected_from_fallback),
        selected_count=len(selected),
    )

    return SelectionResult(
        selected=selected,
        affordable=affordable,
        over_budget=over_budget,
        score_passed=score_passed,
        below_score=below_score,
        primary=primary,
        fallback_candidates=fallback_candidates,
        selected_from_primary=selected_from_primary,
        selected_from_fallback=selected_from_fallback,
        diagnostics=diagnostics,
    )


def select_trends(
    trends: list[TrendRecord],
    limit: int,
    stock_shares: int,
    max_order_value: float,
    side: str = "buy",
    price_buffer_pct: float = 0.0,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[TrendRecord]:
    """依動能分數選出下單候選。"""
    return analyze_selection(
        trends,
        limit,
        stock_shares,
        max_order_value,
        side,
        price_buffer_pct,
        min_score,
    ).selected


def allocate_shares(
    selected: list[TrendRecord],
    max_order_value: float,
    side: str,
    price_buffer_pct: float,
    expected_return_scale: float,
    expected_return_cap_pct: float,
) -> dict[str, int]:
    """自動分配資金：依預期報酬加權分配基礎張數，剩餘資金貪婪分配（含最小距離逼近）。"""
    if not selected or max_order_value <= 0:
        return {trend.code: 1 for trend in selected}

    budget = max_order_value
    shares_map = {}

    def _impact(t: TrendRecord, shares: int) -> float:
        if shares == 0:
            return 0.0
        amt = estimated_order_amount(t, side, shares, price_buffer_pct)
        return amt + estimate_transaction_costs(amt, side)

    # 計算各檔股票的權重 (以預期報酬率作為權重基準)
    weights = {}
    total_weight = 0.0
    for trend in selected:
        er = estimate_expected_return(trend.score, expected_return_scale, expected_return_cap_pct)
        # 避免遇到 <= 0 的極端情況，至少給予微小權重
        weight = max(0.0001, er)
        weights[trend.code] = weight
        total_weight += weight

    # 1. 依預期報酬比例分配基礎張數
    for trend in selected:
        weight_ratio = weights[trend.code] / total_weight
        target_budget = budget * weight_ratio
        
        amount_1 = estimated_order_amount(trend, side, 1, price_buffer_pct)
        if amount_1 > 0:
            shares = max(1, math.floor(target_budget / amount_1))
        else:
            shares = 1
        shares_map[trend.code] = shares

    def _total() -> float:
        return sum(_impact(t, shares_map[t.code]) for t in selected)

    # 2. 削減超額（從低分開始）
    sorted_asc = sorted(selected, key=lambda t: t.score)
    while _total() > budget:
        reduced_any = False
        for trend in sorted_asc:
            if shares_map[trend.code] > 1:
                shares_map[trend.code] -= 1
                reduced_any = True
                if _total() <= budget:
                    break
        if not reduced_any:
            break

    # 3. 貪婪加買（從高分開始）
    sorted_desc = sorted(selected, key=lambda t: t.score, reverse=True)
    while True:
        added_any = False
        for trend in sorted_desc:
            old_total = _total()
            shares_map[trend.code] += 1
            new_total = _total()

            if new_total > budget:
                if (new_total - budget) <= (budget - old_total):
                    return shares_map
                else:
                    shares_map[trend.code] -= 1
            else:
                added_any = True

        if not added_any:
            break

    return shares_map


def build_order_plans(
    selected: list[TrendRecord],
    side: str,
    stock_shares: int,
    price_buffer_pct: float,
    expected_return_scale: float,
    expected_return_cap_pct: float,
    shares_map: dict[str, int] | None = None,
) -> list[OrderPlan]:
    """將選股結果轉成下單計畫。"""
    plans: list[OrderPlan] = []
    for rank, trend in enumerate(selected, start=1):
        shares = shares_map.get(trend.code, stock_shares) if shares_map else stock_shares
        limit_price = plan_limit_price(trend, side, price_buffer_pct)
        estimated_amount = limit_price * LOT_SIZE * shares
        expected_return = estimate_expected_return(
            trend.score,
            expected_return_scale,
            expected_return_cap_pct,
        )
        plans.append(
            OrderPlan(
                rank=rank,
                side=side,
                code=trend.code,
                name=trend.name,
                market=trend.market,
                yahoo_symbol=trend.yahoo_symbol,
                latest_date=trend.latest_date,
                latest_price=trend.latest_price,
                limit_price=limit_price,
                stock_shares=shares,
                estimated_amount=estimated_amount,
                ret_5d=trend.ret_5d,
                ret_20d=trend.ret_20d,
                ret_60d=trend.ret_60d,
                vol_ratio_20d=trend.vol_ratio_20d,
                score=trend.score,
                expected_return=expected_return,
                expected_profit=estimated_amount * expected_return,
            )
        )
    return plans


def load_credentials() -> tuple[str, str]:
    """從 .env 載入平台帳密。"""
    load_dotenv(ROOT_DIR / ".env")
    account = os.getenv("STOCK_API_ACCOUNT", "")
    password = os.getenv("STOCK_API_PASSWORD", "")
    if not account or not password:
        raise RuntimeError("請先在 .env 設定 STOCK_API_ACCOUNT / STOCK_API_PASSWORD")
    return account, password


def format_currency(value: float) -> str:
    return f"${value:,.0f}"


def format_optional_currency(value: float | None) -> str:
    return "N/A" if value is None else format_currency(value)


def format_percent(value: float) -> str:
    return "nan" if math.isnan(value) else f"{value:.2%}"


def format_bool(value: bool) -> str:
    return "是" if value else "否"


def format_account_summary_error(exc: BaseException) -> str:
    """Build a concise, CLI-safe message for account summary failures."""

    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        response = exc.response
        status = response.status_code
        reason = response.reason or "HTTP error"
        url = response.url or "unknown URL"
        return (
            f"HTTP {status} {reason} from {url}. "
            "The trading platform may be temporarily unavailable."
        )
    if isinstance(exc, requests.RequestException):
        return f"Network/API request failed: {exc}"
    return str(exc)


def default_candidate_output(order_output: Path) -> Path:
    return order_output.with_name(f"{order_output.stem}_candidates.csv")


def default_analysis_output(order_output: Path) -> Path:
    return order_output.with_name(f"{order_output.stem}_analysis.json")


def symbol_support_counts(
    codes: list[str],
    symbol_map: dict[str, dict[str, str]],
) -> Counter[str]:
    """統計股票池與代號表的對應狀態。"""
    counts: Counter[str] = Counter()
    for code in codes:
        info = symbol_map.get(code, {})
        if not info:
            counts["missing_symbol_map"] += 1
            continue
        if yahoo_symbol_for(code, info.get("type", "")) is None:
            counts["unsupported_market"] += 1
            continue
        counts["supported"] += 1
    return counts


def print_shortfall_reason(
    selection: SelectionResult,
    fetch_issues: list[FetchIssue],
) -> None:
    """說明 selected_count 小於 requested_limit 的最可能直接原因。"""
    diagnostics = selection.diagnostics
    if diagnostics.selected_count >= diagnostics.requested_limit:
        return

    if diagnostics.trend_count < diagnostics.requested_limit:
        print(
            "未滿目標檔數原因："
            f"成功取得 Yahoo 趨勢資料的股票只有 {diagnostics.trend_count} 檔。"
        )
        if fetch_issues:
            issue_counts = Counter(issue.stage for issue in fetch_issues)
            issue_text = ", ".join(
                f"{stage}={count}" for stage, count in sorted(issue_counts.items())
            )
            print(f"資料未納入分布：{issue_text}")
        return

    if diagnostics.affordable_count < diagnostics.requested_limit:
        print(
            "未滿目標檔數原因："
            f"單筆金額上限後只剩 {diagnostics.affordable_count} 檔可下單。"
        )
        return

    if diagnostics.score_passed_count < diagnostics.requested_limit:
        print(
            "未滿目標檔數原因："
            f"最低分數閾值後只剩 {diagnostics.score_passed_count} 檔。"
        )
        return

    print(
        "未滿目標檔數原因："
        f"可排序候選只有 {diagnostics.selected_count} 檔，請查看候選診斷 CSV。"
    )


def print_analysis_summary(
    args: argparse.Namespace,
    codes: list[str],
    symbol_map: dict[str, dict[str, str]],
    trends: list[TrendRecord],
    fetch_issues: list[FetchIssue],
    selection: SelectionResult,
    plans: list[OrderPlan],
    total_amount: float,
    starting_cash: float | None,
    cash_dropped_plans: list[OrderPlan] | None = None,
) -> None:
    """印出交易設計與篩選漏斗。"""
    support_counts = symbol_support_counts(codes, symbol_map)
    issue_counts = Counter(issue.stage for issue in fetch_issues)
    diagnostics = selection.diagnostics
    effective_order_budget = resolve_effective_order_budget(
        args.max_order_value,
        starting_cash,
        args.side,
        args.allow_cash_overrun,
    )
    per_order_limit = (
        "不限制" if effective_order_budget <= 0
        else format_currency(effective_order_budget)
    )

    print("\n=== 交易設計與篩選流程 ===")
    print(f"目標檔數 --limit：{args.limit}（最多選出，不保證湊滿）")
    print(
        f"交易方向：{args.side}；每檔張數：{args.stock_shares} 張；"
        f"一張以 {LOT_SIZE} 股估算"
    )
    print(
        f"單筆金額上限：{per_order_limit}；"
        f"限價緩衝：{args.price_buffer_pct:.2f}%"
    )
    print(
        f"最低分數閾值：{args.min_score:.4f}；"
        f"低於此分數不會為了湊滿 {args.limit} 檔而補進來"
    )
    print(
        "分數設計：20日報酬 55% + 5日報酬 25% + "
        "60日報酬 15% + 成交量相對20日均量 2%，站上20日均線再加 0.03"
    )
    print(
        "預期報酬估計：score * "
        f"{args.expected_return_scale:.2f}，"
        f"單檔上限 {args.expected_return_cap_pct:.2f}%；"
        "這是排序後的風險控管估算，不是保證獲利"
    )
    print(
        "主篩選：分數達標、5日報酬 > 0、20日報酬 > 0、"
        "最新價站上20日均線；不足 --limit 時，會用其他分數達標且可負擔股票補位"
    )
    print(
        f"股票池解析：{len(codes)} 檔；"
        f"代號可轉 Yahoo：{support_counts['supported']} 檔；"
        f"代號缺漏/不支援："
        f"{support_counts['missing_symbol_map'] + support_counts['unsupported_market']} 檔"
    )
    print(
        f"Yahoo 成功取得：{len(trends)} 檔；"
        f"未納入：{len(fetch_issues)} 檔"
    )
    if issue_counts:
        issue_text = ", ".join(
            f"{stage}={count}" for stage, count in sorted(issue_counts.items())
        )
        print(f"未納入原因統計：{issue_text}")
    print(
        f"金額篩選：可負擔 {diagnostics.affordable_count} 檔，"
        f"超過單筆上限 {diagnostics.over_budget_count} 檔"
    )
    print(
        f"分數閾值：通過 {diagnostics.score_passed_count} 檔，"
        f"低於閾值 {diagnostics.below_score_count} 檔"
    )
    print(
        f"動能主篩選通過：{diagnostics.primary_count} 檔；"
        f"實際選出：{diagnostics.selected_count} 檔 "
        f"(主篩選 {diagnostics.selected_from_primary}，"
        f"補位 {diagnostics.selected_from_fallback})"
    )
    print(f"預估總金額：{format_currency(total_amount)}")
    print(f"預期總獲利：{format_currency(sum(plan.expected_profit for plan in plans))}")
    print(f"起始/可用現金：{format_optional_currency(starting_cash)}")
    if plans:
        print(f"下單後預估剩餘現金：{format_optional_currency(plans[-1].cash_after_order)}")
    if cash_dropped_plans:
        print(
            "Cash cap filtered after allocation: "
            f"{len(cash_dropped_plans)} dropped, {len(plans)} final order(s)."
        )
    print_shortfall_reason(selection, fetch_issues)


def print_candidate_snapshot(
    trends: list[TrendRecord],
    selection: SelectionResult,
    side: str,
    stock_shares: int,
    price_buffer_pct: float,
    max_order_value: float,
    min_score: float,
    limit: int,
    cash_dropped_plans: list[OrderPlan] | None = None,
) -> None:
    """印出分數最高候選的診斷快照。"""
    if limit <= 0 or not trends:
        return

    selected_codes = {trend.code for trend in selection.selected}
    cash_dropped_codes = {plan.code for plan in (cash_dropped_plans or [])}
    over_budget_codes = {trend.code for trend in selection.over_budget}
    below_score_codes = {trend.code for trend in selection.below_score}
    rows = []
    for rank, trend in enumerate(
        sorted(trends, key=lambda item: item.score, reverse=True)[:limit],
        start=1,
    ):
        amount = estimated_order_amount(
            trend,
            side,
            stock_shares,
            price_buffer_pct,
        )
        momentum_reasons = primary_filter_reasons(trend)
        block_reasons = selection_block_reasons(
            trend,
            over_budget_codes,
            below_score_codes,
        )
        if trend.code in cash_dropped_codes:
            block_reasons.append("cash_limited")
        rows.append({
            "rank": rank,
            "code": trend.code,
            "name": trend.name,
            "selected": format_bool(
                trend.code in selected_codes and trend.code not in cash_dropped_codes
            ),
            "cash_status": (
                "cash_limited" if trend.code in cash_dropped_codes else "ok"
            ),
            "budget": (
                "超額" if max_order_value > 0 and trend.code in over_budget_codes
                else "可"
            ),
            "score_ok": format_bool(trend.score >= min_score),
            "momentum": format_bool(not momentum_reasons),
            "reason": "通過" if not block_reasons else "|".join(block_reasons),
            "est_amount": format_currency(amount),
            "5d": format_percent(trend.ret_5d),
            "20d": format_percent(trend.ret_20d),
            "60d": format_percent(trend.ret_60d),
            "score": f"{trend.score:.4f}",
        })

    print(f"\n=== 候選快照：分數前 {len(rows)} 檔 ===")
    print_table(
        rows,
        [
            ("rank", "rank"),
            ("code", "code"),
            ("name", "name"),
            ("selected", "selected"),
            ("cash_status", "cash_status"),
            ("budget", "budget"),
            ("score_ok", "score_ok"),
            ("momentum", "momentum"),
            ("reason", "reason"),
            ("est_amount", "est_amount"),
            ("5d", "5d"),
            ("20d", "20d"),
            ("60d", "60d"),
            ("score", "score"),
        ],
        right_align={"rank", "est_amount", "5d", "20d", "60d", "score"},
    )


def print_fetch_issue_snapshot(
    fetch_issues: list[FetchIssue],
    limit: int,
) -> None:
    """印出資料未納入明細快照。"""
    if limit <= 0 or not fetch_issues:
        return

    rows = [
        {
            "code": issue.code,
            "name": issue.name,
            "market": issue.market,
            "yahoo": issue.yahoo_symbol or "",
            "stage": issue.stage,
            "reason": issue.reason,
        }
        for issue in sorted(fetch_issues, key=lambda item: item.code)[:limit]
    ]
    print(f"\n=== 資料未納入明細：前 {len(rows)} 筆 ===")
    print_table(
        rows,
        [
            ("code", "code"),
            ("name", "name"),
            ("market", "market"),
            ("yahoo", "yahoo"),
            ("stage", "stage"),
            ("reason", "reason"),
        ],
    )


def print_order_table(plans: list[OrderPlan]) -> None:
    """印出人工檢查用表格。"""
    rows = [
        {
            "rank": plan.rank,
            "code": plan.code,
            "name": plan.name,
            "price": f"{plan.latest_price:.2f}",
            "limit": f"{plan.limit_price:.2f}",
            "shares": plan.stock_shares,
            "amount": format_currency(plan.estimated_amount),
            "cash_after": format_optional_currency(plan.cash_after_order),
            "exp_ret": format_percent(plan.expected_return),
            "exp_profit": format_currency(plan.expected_profit),
            "5d": format_percent(plan.ret_5d),
            "20d": format_percent(plan.ret_20d),
            "60d": format_percent(plan.ret_60d),
            "score": f"{plan.score:.4f}",
        }
        for plan in plans
    ]
    print_table(
        rows,
        [
            ("rank", "rank"),
            ("code", "code"),
            ("name", "name"),
            ("price", "price"),
            ("limit", "limit"),
            ("shares", "shares"),
            ("amount", "amount"),
            ("cash_after", "cash_after"),
            ("exp_ret", "exp_ret"),
            ("exp_profit", "exp_profit"),
            ("5d", "5d"),
            ("20d", "20d"),
            ("60d", "60d"),
            ("score", "score"),
        ],
        right_align={
            "rank",
            "price",
            "limit",
            "shares",
            "amount",
            "cash_after",
            "exp_ret",
            "exp_profit",
            "5d",
            "20d",
            "60d",
            "score",
        },
    )


def write_report(plans: list[OrderPlan], output: Path) -> None:
    """寫出下單計畫 CSV。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([asdict(plan) for plan in plans])
    df.to_csv(output, index=False, encoding="utf-8-sig")


def write_candidate_report(
    trends: list[TrendRecord],
    selection: SelectionResult,
    side: str,
    stock_shares: int,
    price_buffer_pct: float,
    max_order_value: float,
    min_score: float,
    expected_return_scale: float,
    expected_return_cap_pct: float,
    output: Path,
    final_plans: list[OrderPlan] | None = None,
    cash_dropped_plans: list[OrderPlan] | None = None,
) -> None:
    """寫出所有成功取價股票的候選診斷 CSV。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    selected_rank = {
        trend.code: rank
        for rank, trend in enumerate(selection.selected, start=1)
    }
    selected_primary = {trend.code for trend in selection.selected_from_primary}
    selected_fallback = {trend.code for trend in selection.selected_from_fallback}
    final_order_rank = {
        plan.code: rank
        for rank, plan in enumerate(final_plans or [], start=1)
    }
    cash_dropped_codes = {plan.code for plan in (cash_dropped_plans or [])}
    primary_codes = {trend.code for trend in selection.primary}
    over_budget_codes = {trend.code for trend in selection.over_budget}
    below_score_codes = {trend.code for trend in selection.below_score}

    rows = []
    for rank, trend in enumerate(
        sorted(trends, key=lambda item: item.score, reverse=True),
        start=1,
    ):
        amount = estimated_order_amount(
            trend,
            side,
            stock_shares,
            price_buffer_pct,
        )
        if trend.code in selected_primary:
            source = "primary"
        elif trend.code in selected_fallback:
            source = "fallback"
        else:
            source = ""

        fail_reasons = primary_filter_reasons(trend)
        block_reasons = selection_block_reasons(
            trend,
            over_budget_codes,
            below_score_codes,
        )
        expected_return = estimate_expected_return(
            trend.score,
            expected_return_scale,
            expected_return_cap_pct,
        )
        rows.append({
            "score_rank": rank,
            "selected_rank": selected_rank.get(trend.code, ""),
            "final_order_rank": final_order_rank.get(trend.code, ""),
            "final_selected": trend.code in final_order_rank,
            "selection_source": source,
            "code": trend.code,
            "name": trend.name,
            "market": trend.market,
            "yahoo_symbol": trend.yahoo_symbol,
            "latest_date": trend.latest_date,
            "latest_price": trend.latest_price,
            "limit_price": plan_limit_price(
                trend,
                side,
                price_buffer_pct,
            ),
            "stock_shares": stock_shares,
            "estimated_amount": amount,
            "budget_status": (
                "cash_limited"
                if trend.code in cash_dropped_codes
                else (
                    "over_budget"
                    if max_order_value > 0 and trend.code in over_budget_codes
                    else "ok"
                )
            ),
            "score_threshold": min_score,
            "score_pass": trend.code not in below_score_codes,
            "primary_pass": trend.code in primary_codes,
            "primary_fail_reasons": (
                "pass" if not block_reasons else "|".join(block_reasons)
            ),
            "momentum_pass": not fail_reasons,
            "momentum_fail_reasons": (
                "pass" if not fail_reasons else "|".join(fail_reasons)
            ),
            "ret_5d": trend.ret_5d,
            "ret_20d": trend.ret_20d,
            "ret_60d": trend.ret_60d,
            "vol_ratio_20d": trend.vol_ratio_20d,
            "above_ma20": trend.above_ma20,
            "day_range_position": trend.day_range_position,
            "data_source": trend.data_source,
            "score": trend.score,
            "expected_return": expected_return,
            "expected_profit": amount * expected_return,
        })

    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")


def write_analysis_report(
    args: argparse.Namespace,
    codes: list[str],
    symbol_map: dict[str, dict[str, str]],
    trends: list[TrendRecord],
    fetch_issues: list[FetchIssue],
    selection: SelectionResult,
    plans: list[OrderPlan],
    total_amount: float,
    candidate_output: Path,
    output: Path,
    starting_cash: float | None,
    cash_dropped_plans: list[OrderPlan] | None = None,
) -> None:
    """寫出篩選流程 JSON 摘要。"""
    output.parent.mkdir(parents=True, exist_ok=True)
    support_counts = symbol_support_counts(codes, symbol_map)
    issue_counts = Counter(issue.stage for issue in fetch_issues)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "stock_file": str(args.stock_file),
            "symbol_map": str(args.symbol_map),
            "limit": args.limit,
            "side": args.side,
            "stock_shares": args.stock_shares,
            "lot_size": LOT_SIZE,
            "max_order_value": args.max_order_value,
            "effective_order_budget": resolve_effective_order_budget(
                args.max_order_value,
                starting_cash,
                args.side,
                args.allow_cash_overrun,
            ),
            "allow_cash_overrun": args.allow_cash_overrun,
            "min_score": args.min_score,
            "intraday": args.intraday,
            "range_position_weight": args.range_position_weight,
            "price_buffer_pct": args.price_buffer_pct,
            "expected_return_scale": args.expected_return_scale,
            "expected_return_cap_pct": args.expected_return_cap_pct,
            "starting_cash": args.starting_cash,
            "range": args.range_value,
            "workers": args.workers,
            "retries": args.retries,
            "execute": args.execute,
        },
        "stock_pool": {
            "parsed_count": len(codes),
            "symbol_support": dict(support_counts),
        },
        "fetch": {
            "success_count": len(trends),
            "issue_count": len(fetch_issues),
            "issue_stages": dict(issue_counts),
            "issues": [
                asdict(issue)
                for issue in sorted(fetch_issues, key=lambda item: item.code)
            ],
        },
        "selection": asdict(selection.diagnostics),
        "selection_selected_codes": [trend.code for trend in selection.selected],
        "selected_codes": [plan.code for plan in plans],
        "selected_orders": [asdict(plan) for plan in plans],
        "cash_dropped_codes": [
            plan.code for plan in (cash_dropped_plans or [])
        ],
        "total_amount": total_amount,
        "starting_or_available_cash": starting_cash,
        "cash_after_all_orders": (
            plans[-1].cash_after_order if plans else starting_cash
        ),
        "total_expected_profit": sum(plan.expected_profit for plan in plans),
        "output_files": {
            "orders": str(args.output),
            "candidates": str(candidate_output),
            "analysis": str(output),
        },
    }
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def execute_orders(
    plans: list[OrderPlan],
    account: str,
    password: str,
) -> None:
    """逐筆送出交易 API。"""
    for plan in plans:
        if plan.side == "buy":
            success = Buy_Stock(
                account,
                password,
                plan.code,
                plan.stock_shares,
                plan.limit_price,
            )
        else:
            success = Sell_Stock(
                account,
                password,
                plan.code,
                plan.stock_shares,
                plan.limit_price,
            )
        plan.executed = True
        plan.success = success


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="手動選股與虛擬平台下單")
    parser.add_argument("--stock-file", type=Path, default=DEFAULT_STOCK_FILE)
    parser.add_argument("--symbol-map", type=Path, default=DEFAULT_SYMBOL_MAP)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--side", choices=["buy", "sell"], default="buy")
    parser.add_argument("--stock-shares", type=int, default=1, help="下單張數")
    parser.add_argument(
        "--max-order-value",
        type=float,
        default=10_000_000,
        help="預估總金額上限，選股時會累加金額直到達到此上限，0 表示不限制",
    )
    parser.add_argument(
        "--auto-allocate",
        action="store_true",
        help="啟用自動資金分配，將總預算盡可能均等分配給選出的股票",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="最低動能分數閾值；低於此值即使未滿 --limit 也不補入",
    )
    parser.add_argument(
        "--intraday",
        action="store_true",
        help="Use Yahoo 1-minute bars for today's high/low and latest price.",
    )
    parser.add_argument(
        "--range-position-weight",
        type=float,
        default=0.0,
        help=(
            "Add high/low range position to selection score. For buy, stocks "
            "near today's low get more score; for sell, stocks near today's "
            "high get more score."
        ),
    )
    parser.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="限價緩衝百分比，預設 0.0 代表買在絕對低點、賣在絕對高點",
    )
    parser.add_argument(
        "--starting-cash",
        type=float,
        default=10_000_000.0,
        help="未查帳戶時用來估算剩餘現金；預設為 10,000,000 (與回測相同)，設為 0 則不顯示",
    )
    parser.add_argument(
        "--expected-return-scale",
        type=float,
        default=DEFAULT_EXPECTED_RETURN_SCALE,
        help="將 score 轉成預期報酬率的保守比例",
    )
    parser.add_argument(
        "--expected-return-cap-pct",
        type=float,
        default=DEFAULT_EXPECTED_RETURN_CAP_PCT,
        help="單檔預期報酬率上限百分比",
    )
    parser.add_argument("--range", dest="range_value", default="6mo")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument(
        "--diagnostic-limit",
        type=int,
        default=10,
        help="畫面上最多顯示幾筆候選/錯誤診斷，完整資料會寫入檔案",
    )
    parser.add_argument("--no-cash-check", action="store_true")
    parser.add_argument(
        "--allow-cash-overrun",
        action="store_true",
        help=(
            "Allow buy dry-runs to exceed available/starting cash. "
            "Never recommended with --execute."
        ),
    )
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR
        / f"manual_orders_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )
    parser.add_argument(
        "--candidate-output",
        type=Path,
        default=None,
        help="完整候選診斷 CSV；未指定時會和 --output 同名加上 _candidates",
    )
    parser.add_argument(
        "--analysis-output",
        type=Path,
        default=None,
        help="篩選流程 JSON 摘要；未指定時會和 --output 同名加上 _analysis",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.limit <= 0:
        raise ValueError("--limit 必須大於 0")
    if args.stock_shares <= 0:
        raise ValueError("--stock-shares 必須大於 0")
    if args.workers <= 0:
        raise ValueError("--workers 必須大於 0")
    if args.price_buffer_pct < 0:
        raise ValueError("--price-buffer-pct 不可為負")
    if args.min_score < 0:
        raise ValueError("--min-score 不可為負")
    if args.range_position_weight < 0:
        raise ValueError("--range-position-weight must be non-negative")
    if args.starting_cash < 0:
        raise ValueError("--starting-cash 不可為負")
    if args.expected_return_scale < 0:
        raise ValueError("--expected-return-scale 不可為負")
    if args.expected_return_cap_pct < 0:
        raise ValueError("--expected-return-cap-pct 不可為負")
    if args.diagnostic_limit < 0:
        raise ValueError("--diagnostic-limit 不可為負")
    if args.execute and args.allow_cash_overrun:
        raise ValueError("--allow-cash-overrun cannot be used with --execute")

    price_buffer_ratio = args.price_buffer_pct / 100
    candidate_output = args.candidate_output or default_candidate_output(args.output)
    analysis_output = args.analysis_output or default_analysis_output(args.output)
    codes = parse_stock_codes(args.stock_file)
    symbol_map = load_symbol_map(args.symbol_map)
    trends, fetch_issues = fetch_all_trends(
        codes,
        symbol_map,
        args.range_value,
        args.retries,
        args.workers,
        args.side,
        args.intraday,
        args.range_position_weight,
    )
    if not trends:
        raise RuntimeError("沒有取得任何股票趨勢資料")

    account = ""
    password = ""
    summary: dict[str, Any] = {}
    if args.execute or not args.no_cash_check:
        account, password = load_credentials()
        try:
            summary = Get_User_Account_Summary(account, password)
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            message = format_account_summary_error(exc)
            if args.execute:
                raise SystemExit(
                    "ERROR: Cannot execute orders because account summary check failed. "
                    f"{message}"
                ) from exc
            print(
                "Warning: account summary check failed; "
                f"using --starting-cash fallback ({format_currency(args.starting_cash)}). "
                f"{message}"
            )
            summary = {
                "available_balance": args.starting_cash,
                "total_assets": args.starting_cash,
            }
        print(
            "帳戶："
            f"可用餘額 {format_currency(summary.get('available_balance', 0))}，"
            f"資產總額 {format_currency(summary.get('total_assets', 0))}"
        )

    starting_cash: float | None = None
    if summary:
        starting_cash = float(summary.get("available_balance", 0))
    elif args.starting_cash > 0:
        starting_cash = args.starting_cash

    effective_order_budget = resolve_effective_order_budget(
        args.max_order_value,
        starting_cash,
        args.side,
        args.allow_cash_overrun,
    )
    if (
        args.side == "buy"
        and starting_cash is not None
        and not args.allow_cash_overrun
        and args.max_order_value > 0
        and effective_order_budget < args.max_order_value
    ):
        print(
            "Cash cap applied: "
            f"selection budget reduced from {format_currency(args.max_order_value)} "
            f"to {format_currency(effective_order_budget)}."
        )

    selection_shares = 1 if args.auto_allocate else args.stock_shares

    selection = analyze_selection(
        trends,
        args.limit,
        selection_shares,
        effective_order_budget,
        args.side,
        price_buffer_ratio,
        args.min_score,
        allow_budget_overshoot=False,
    )

    if args.auto_allocate and effective_order_budget > 0:
        shares_map = allocate_shares(
            selection.selected,
            effective_order_budget,
            args.side,
            price_buffer_ratio,
            args.expected_return_scale,
            args.expected_return_cap_pct,
        )
    else:
        shares_map = None

    plans = build_order_plans(
        selection.selected,
        args.side,
        args.stock_shares,
        price_buffer_ratio,
        args.expected_return_scale,
        args.expected_return_cap_pct,
        shares_map,
    )
    update_cash_after_orders(plans, starting_cash)
    plans, cash_dropped_plans = enforce_buy_cash_limit(
        plans,
        starting_cash,
        allow_cash_overrun=args.allow_cash_overrun,
    )
    total_amount = sum(plan.estimated_amount for plan in plans)
    if cash_dropped_plans:
        dropped_codes = ", ".join(plan.code for plan in cash_dropped_plans)
        print(
            "Cash cap dropped unaffordable buy plan(s): "
            f"{dropped_codes}. Use --allow-cash-overrun for research dry-runs only."
        )
    if args.side == "buy" and starting_cash is not None:
        if total_amount > starting_cash:
            message = (
                f"預估買進金額 {format_currency(total_amount)} "
                f"超過可用/起始現金 {format_currency(starting_cash)}"
            )
            if args.execute:
                raise RuntimeError(message)
            print(f"警告：{message}")

    print_analysis_summary(
        args,
        codes,
        symbol_map,
        trends,
        fetch_issues,
        selection,
        plans,
        total_amount,
        starting_cash,
        cash_dropped_plans,
    )
    print_fetch_issue_snapshot(fetch_issues, args.diagnostic_limit)
    print_candidate_snapshot(
        trends,
        selection,
        args.side,
        args.stock_shares,
        price_buffer_ratio,
        effective_order_budget,
        args.min_score,
        args.diagnostic_limit,
        cash_dropped_plans,
    )

    print("\n=== 下單計畫 ===")
    print_order_table(plans)

    if args.execute:
        execute_orders(plans, account, password)
        print("已送出交易 API。")
    else:
        print("Dry-run：尚未送單。確認後加上 --execute 才會下單。")

    write_report(plans, args.output)
    write_candidate_report(
        trends,
        selection,
        args.side,
        args.stock_shares,
        price_buffer_ratio,
        effective_order_budget,
        args.min_score,
        args.expected_return_scale,
        args.expected_return_cap_pct,
        candidate_output,
        plans,
        cash_dropped_plans,
    )
    write_analysis_report(
        args,
        codes,
        symbol_map,
        trends,
        fetch_issues,
        selection,
        plans,
        total_amount,
        candidate_output,
        analysis_output,
        starting_cash,
        cash_dropped_plans,
    )
    print(f"已輸出下單計畫：{args.output}")
    print(f"已輸出候選診斷：{candidate_output}")
    print(f"已輸出篩選摘要：{analysis_output}")


if __name__ == "__main__":
    main()
