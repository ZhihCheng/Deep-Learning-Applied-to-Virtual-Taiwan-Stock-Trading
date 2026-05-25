from __future__ import annotations

import argparse
import json
import os
import sys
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
    Sell_Stock,
    UserHolding,
    get_taiwan_stock_data,
    get_stock_market,
)
from order_utils import (  # noqa: E402
    LOT_SIZE,
    estimate_fee,
    estimate_tax,
    round_to_tick,
    tick_size,
)
YAHOO_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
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
            cells.append(pad_cell(label if header else row.get(key, ""), widths[key], align=align))
        return " | ".join(cells)

    print(render_row({}, header=True))
    print("-+-".join("-" * widths[key] for key, _ in columns))
    for row in rows:
        print(render_row(row))


@dataclass(frozen=True)
class HoldingOrderPlan:
    """A dry-run or executable order plan based on current holdings/market data."""

    side: str
    stock_code: str
    stock_name: str
    held_shares: int | None
    order_shares: int
    latest_date: str
    latest_low: float
    latest_high: float
    latest_close: float
    data_source: str
    limit_price: float
    estimated_amount: float
    estimated_fee: float = 0.0
    estimated_tax: float = 0.0
    estimated_cash_change: float = 0.0
    executed: bool = False
    success: bool | None = None


def load_credentials() -> tuple[str, str]:
    """Load API credentials from .env or environment variables."""

    load_dotenv()
    account = os.getenv("STOCK_API_ACCOUNT")
    password = os.getenv("STOCK_API_PASSWORD")
    if not account or not password:
        raise RuntimeError("Missing STOCK_API_ACCOUNT or STOCK_API_PASSWORD")
    return account, password


# tick_size, round_to_tick 已移至 order_utils.py


def get_latest_market_row(stock_code: str, lookback_days: int) -> dict[str, Any]:
    """Fetch the latest available OHLC row for a stock."""

    end = date.today()
    start = end - timedelta(days=lookback_days)
    df = get_taiwan_stock_data(
        stock_code,
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
    )
    if df.empty:
        raise RuntimeError(f"No market data found for {stock_code}")
    row = df.sort_values("date").iloc[-1]
    raw_date = row["date"]
    return {
        "date": str(raw_date.date() if hasattr(raw_date, "date") else raw_date),
        "low": float(row["low"]),
        "high": float(row["high"]),
        "close": float(row["close"]),
        "source": "official_daily",
    }


def yahoo_symbol_for(stock_code: str) -> str:
    """Convert a Taiwan stock code to a Yahoo Finance ticker."""

    market = get_stock_market(stock_code)
    if market == "TPEX":
        return f"{stock_code}.TWO"
    if market in {"TWSE", "ETF"}:
        return f"{stock_code}.TW"
    raise ValueError(f"{stock_code} market {market} is not supported for intraday quotes")


def get_intraday_market_row(stock_code: str) -> dict[str, Any]:
    """Fetch intraday bars and calculate high/low up to the latest bar.

    Yahoo Finance can be delayed. Treat this as the high/low up to the latest
    returned 1-minute bar, not a licensed real-time quote.
    """

    yahoo_symbol = yahoo_symbol_for(stock_code)
    response = requests.get(
        YAHOO_CHART_URL.format(symbol=yahoo_symbol),
        params={"range": "1d", "interval": "1m"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=20,
    )
    response.raise_for_status()
    raw = response.json()
    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        raise RuntimeError(f"No intraday result returned for {stock_code}")

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    timestamps = result.get("timestamp") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []

    rows = []
    for timestamp, high, low, close in zip(timestamps, highs, lows, closes):
        if high is None or low is None:
            continue
        rows.append(
            {
                "timestamp": int(timestamp),
                "high": float(high),
                "low": float(low),
                "close": float(close if close is not None else high),
            }
        )
    if not rows:
        raise RuntimeError(f"No usable intraday bars returned for {stock_code}")

    latest = rows[-1]
    latest_time = datetime.fromtimestamp(
        latest["timestamp"],
        tz=timezone.utc,
    ).astimezone(TAIPEI_TZ)
    return {
        "date": latest_time.isoformat(timespec="minutes"),
        "low": min(row["low"] for row in rows),
        "high": max(row["high"] for row in rows),
        "close": latest["close"],
        "source": f"yahoo_intraday_1m:{yahoo_symbol}",
    }


def get_market_row(
    stock_code: str,
    lookback_days: int,
    intraday: bool,
) -> dict[str, Any]:
    """Fetch either intraday high/low or latest official daily high/low."""

    if intraday:
        return get_intraday_market_row(stock_code)
    return get_latest_market_row(stock_code, lookback_days)


def choose_holdings(
    holdings: list[UserHolding],
    stock_code: str | None,
) -> list[UserHolding]:
    """Filter holdings by optional stock code."""

    if stock_code is None:
        return holdings
    selected = [holding for holding in holdings if holding.stock_code == stock_code]
    if not selected:
        raise RuntimeError(f"{stock_code} is not in current holdings")
    return selected


def build_sell_high_plans(
    holdings: list[UserHolding],
    order_shares: int,
    lookback_days: int,
    price_buffer_pct: float,
    sell_all: bool = False,
    intraday: bool = False,
) -> list[HoldingOrderPlan]:
    """Build sell plans using the latest available daily high as limit price."""

    validate_plan_args(order_shares, lookback_days, price_buffer_pct)
    plans: list[HoldingOrderPlan] = []
    for holding in holdings:
        shares = holding.shares if sell_all else min(order_shares, holding.shares)
        market = get_market_row(holding.stock_code, lookback_days, intraday)
        target_price = market["high"] * (1 + price_buffer_pct / 100)
        limit_price = round_to_tick(target_price, "sell")
        plans.append(
            HoldingOrderPlan(
                side="sell",
                stock_code=holding.stock_code,
                stock_name=holding.stock_name,
                held_shares=holding.shares,
                order_shares=shares,
                latest_date=market["date"],
                latest_low=market["low"],
                latest_high=market["high"],
                latest_close=market["close"],
                data_source=market["source"],
                limit_price=limit_price,
                estimated_amount=limit_price * shares * LOT_SIZE,
                estimated_fee=estimate_fee(limit_price * shares * LOT_SIZE),
                estimated_tax=estimate_tax(limit_price * shares * LOT_SIZE, "sell"),
                estimated_cash_change=(
                    limit_price * shares * LOT_SIZE
                    - estimate_fee(limit_price * shares * LOT_SIZE)
                    - estimate_tax(limit_price * shares * LOT_SIZE, "sell")
                ),
            )
        )
    return plans


def build_buy_low_plan(
    stock_code: str,
    order_shares: int,
    lookback_days: int,
    price_buffer_pct: float,
    intraday: bool = False,
) -> HoldingOrderPlan:
    """Build one buy plan using the latest available daily low as limit price."""

    validate_plan_args(order_shares, lookback_days, price_buffer_pct)
    market = get_market_row(stock_code, lookback_days, intraday)
    target_price = market["low"] * (1 - price_buffer_pct / 100)
    limit_price = round_to_tick(target_price, "buy")
    return HoldingOrderPlan(
        side="buy",
        stock_code=stock_code,
        stock_name="",
        held_shares=None,
        order_shares=order_shares,
        latest_date=market["date"],
        latest_low=market["low"],
        latest_high=market["high"],
        latest_close=market["close"],
        data_source=market["source"],
        limit_price=limit_price,
        estimated_amount=limit_price * order_shares * LOT_SIZE,
        estimated_fee=estimate_fee(limit_price * order_shares * LOT_SIZE),
        estimated_tax=0.0,
        estimated_cash_change=-(limit_price * order_shares * LOT_SIZE + estimate_fee(limit_price * order_shares * LOT_SIZE)),
    )


def validate_plan_args(
    order_shares: int,
    lookback_days: int,
    price_buffer_pct: float,
) -> None:
    """Validate shared order-planning arguments."""

    if order_shares <= 0:
        raise ValueError("order shares must be positive")
    if lookback_days <= 0:
        raise ValueError("lookback days must be positive")
    if price_buffer_pct < 0:
        raise ValueError("price buffer cannot be negative")


def execute_plans(
    plans: list[HoldingOrderPlan],
    account: str,
    password: str,
) -> list[HoldingOrderPlan]:
    """Submit buy/sell plans to the virtual platform."""

    executed: list[HoldingOrderPlan] = []
    for plan in plans:
        if plan.side == "buy":
            success = Buy_Stock(
                account,
                password,
                plan.stock_code,
                plan.order_shares,
                plan.limit_price,
            )
        else:
            success = Sell_Stock(
                account,
                password,
                plan.stock_code,
                plan.order_shares,
                plan.limit_price,
            )
        executed.append(
            HoldingOrderPlan(
                **{
                    **asdict(plan),
                    "executed": True,
                    "success": success,
                }
            )
        )
    return executed


def print_holdings(holdings: list[UserHolding], as_json: bool) -> None:
    """Print holdings for human or machine use."""

    rows = [asdict(holding) for holding in holdings]
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not holdings:
        print("No holdings.")
        return

    table_rows = [
        {
            "stock_code": holding.stock_code,
            "stock_name": holding.stock_name,
            "shares": f"{holding.shares:,}",
            "average_price": "" if holding.average_price is None else f"{holding.average_price:.2f}",
        }
        for holding in holdings
    ]
    print_table(
        table_rows,
        [
            ("stock_code", "stock_code"),
            ("stock_name", "stock_name"),
            ("shares", "shares"),
            ("average_price", "average_price"),
        ],
        right_align={"shares", "average_price"},
    )


def print_plans(plans: list[HoldingOrderPlan], as_json: bool) -> None:
    """Print order plans for human or machine use."""

    rows = [asdict(plan) for plan in plans]
    if as_json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if not plans:
        print("No order plans.")
        return

    table_rows = []
    for plan in plans:
        table_rows.append(
            {
                "side": plan.side,
                "stock_code": plan.stock_code,
                "stock_name": plan.stock_name,
                "held": "" if plan.held_shares is None else f"{plan.held_shares:,}",
                "order": f"{plan.order_shares:,}",
                "date": plan.latest_date,
                "low": f"{plan.latest_low:.2f}",
                "high": f"{plan.latest_high:.2f}",
                "close": f"{plan.latest_close:.2f}",
                "limit": f"{plan.limit_price:.2f}",
                "amount": f"{plan.estimated_amount:,.0f}",
                "fee": f"{plan.estimated_fee:,.0f}",
                "tax": f"{plan.estimated_tax:,.0f}",
                "net": f"{abs(plan.estimated_cash_change):,.0f}",
                "source": plan.data_source,
                "executed": str(plan.executed),
                "success": "" if plan.success is None else str(plan.success),
            }
        )
    print_table(
        table_rows,
        [
            ("side", "side"),
            ("stock_code", "stock_code"),
            ("stock_name", "stock_name"),
            ("held", "held"),
            ("order", "order"),
            ("date", "date"),
            ("low", "low"),
            ("high", "high"),
            ("close", "close"),
            ("limit", "limit"),
            ("amount", "amount"),
            ("fee", "fee"),
            ("tax", "tax"),
            ("net", "net_cash"),
            ("source", "source"),
            ("executed", "executed"),
            ("success", "success"),
        ],
        right_align={"held", "order", "low", "high", "close", "limit", "amount", "fee", "tax", "net"},
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="Inspect holdings, sell current holdings at latest high, or buy at latest low."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    holdings = subparsers.add_parser("holdings")
    holdings.add_argument("--json", action="store_true")

    sell_high = subparsers.add_parser("sell-high")
    sell_high.add_argument("--stock", default=None, help="Only sell one held stock code")
    sell_high.add_argument(
        "--order-shares",
        type=int,
        default=1,
        help="Lots to sell per selected holding. One lot is 1000 shares.",
    )
    sell_high.add_argument(
        "--all",
        action="store_true",
        help="Sell all lots currently held for the selected holding(s).",
    )
    sell_high.add_argument("--lookback-days", type=int, default=14)
    sell_high.add_argument(
        "--intraday",
        action="store_true",
        help="Use Yahoo 1-minute bars to calculate high/low up to the latest returned bar.",
    )
    sell_high.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="Raise the high-price sell limit by this percent.",
    )
    sell_high.add_argument("--execute", action="store_true")
    sell_high.add_argument("--json", action="store_true")

    buy_low = subparsers.add_parser("buy-low")
    buy_low.add_argument("--stock", required=True)
    buy_low.add_argument(
        "--order-shares",
        type=int,
        default=1,
        help="Lots to buy. One lot is 1000 shares.",
    )
    buy_low.add_argument("--lookback-days", type=int, default=14)
    buy_low.add_argument(
        "--intraday",
        action="store_true",
        help="Use Yahoo 1-minute bars to calculate high/low up to the latest returned bar.",
    )
    buy_low.add_argument(
        "--price-buffer-pct",
        type=float,
        default=0.0,
        help="Lower the low-price buy limit by this percent.",
    )
    buy_low.add_argument("--execute", action="store_true")
    buy_low.add_argument("--json", action="store_true")

    return parser


def main() -> None:
    """Run the portfolio trade CLI."""

    args = build_parser().parse_args()
    account, password = load_credentials()

    if args.command == "holdings":
        holdings = Get_Normalized_User_Stocks(account, password)
        print_holdings(holdings, args.json)
        return

    if args.command == "sell-high":
        holdings = Get_Normalized_User_Stocks(account, password)
        selected = choose_holdings(holdings, args.stock)
        plans = build_sell_high_plans(
            selected,
            args.order_shares,
            args.lookback_days,
            args.price_buffer_pct,
            args.all,
            args.intraday,
        )
    else:
        plans = [
            build_buy_low_plan(
                args.stock,
                args.order_shares,
                args.lookback_days,
                args.price_buffer_pct,
                args.intraday,
            )
        ]

    if args.execute:
        plans = execute_plans(plans, account, password)
    print_plans(plans, args.json)
    if not args.execute:
        print("Dry-run only. Add --execute to submit orders.")


if __name__ == "__main__":
    main()
