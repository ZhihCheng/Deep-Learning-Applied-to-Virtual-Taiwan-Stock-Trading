from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from stock_api import (  # noqa: E402
    Buy_Stock,
    Get_Normalized_User_Stocks,
    Sell_Stock,
    get_stock_info,
)

LOT_SIZE = 1000
DEFAULT_LOG_DIR = ROOT_DIR / "reports"


@dataclass(frozen=True)
class ManualOrder:
    side: str
    stock_code: str
    stock_name: str
    lots: int
    limit_price: float
    estimated_principal: float
    estimated_fee: float
    estimated_tax: float
    estimated_cash_change: float


def load_credentials() -> tuple[str, str]:
    load_dotenv(ROOT_DIR / ".env")
    account = os.getenv("STOCK_API_ACCOUNT", "").strip()
    password = os.getenv("STOCK_API_PASSWORD", "").strip()
    if not account or not password:
        raise RuntimeError(
            "Missing STOCK_API_ACCOUNT or STOCK_API_PASSWORD. "
            "Please set them in local .env."
        )
    return account, password


def normalize_side(value: str) -> str:
    side = value.strip().lower()
    mapping = {
        "b": "buy",
        "buy": "buy",
        "1": "buy",
        "s": "sell",
        "sell": "sell",
        "2": "sell",
    }
    if side not in mapping:
        raise ValueError("side must be buy or sell")
    return mapping[side]


def read_stock_name(stock_code: str) -> str:
    try:
        info = get_stock_info(stock_code)
    except Exception as exc:
        raise ValueError(
            f"{stock_code} is not found in stock_api/stock_symbol_map.json"
        ) from exc
    return str(info.get("name") or "")


def estimate_fee(principal: float) -> float:
    return max(20.0, principal * 0.001425)


def estimate_tax(principal: float, side: str) -> float:
    return principal * 0.003 if side == "sell" else 0.0


def tick_size(price: float) -> float:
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


def is_valid_tick(price: float) -> bool:
    step = tick_size(price)
    units = price / step
    return math.isclose(units, round(units), abs_tol=1e-8)


def build_order(side: str, stock_code: str, lots: int, limit_price: float) -> ManualOrder:
    if lots <= 0:
        raise ValueError("lots must be greater than 0")
    if limit_price <= 0:
        raise ValueError("limit price must be greater than 0")
    if not is_valid_tick(limit_price):
        raise ValueError(
            f"limit price {limit_price} does not match the tick size "
            f"{tick_size(limit_price)}"
        )

    stock_name = read_stock_name(stock_code)
    shares = lots * LOT_SIZE
    principal = limit_price * shares
    fee = estimate_fee(principal)
    tax = estimate_tax(principal, side)
    cash_change = -(principal + fee) if side == "buy" else principal - fee - tax
    return ManualOrder(
        side=side,
        stock_code=stock_code,
        stock_name=stock_name,
        lots=lots,
        limit_price=limit_price,
        estimated_principal=principal,
        estimated_fee=fee,
        estimated_tax=tax,
        estimated_cash_change=cash_change,
    )


def check_sell_holding(account: str, password: str, order: ManualOrder) -> None:
    if order.side != "sell":
        return
    holdings = Get_Normalized_User_Stocks(account, password)
    matched = [h for h in holdings if h.stock_code == order.stock_code]
    held_lots = matched[0].shares if matched else 0
    if held_lots < order.lots:
        raise RuntimeError(
            f"Insufficient holding for {order.stock_code}: "
            f"held {held_lots} lots, trying to sell {order.lots} lots."
        )


def submit_order(account: str, password: str, order: ManualOrder) -> bool:
    if order.side == "buy":
        return Buy_Stock(
            account,
            password,
            order.stock_code,
            order.lots,
            order.limit_price,
        )
    return Sell_Stock(
        account,
        password,
        order.stock_code,
        order.lots,
        order.limit_price,
    )


def format_money(value: float) -> str:
    return f"{value:,.0f}"


def print_order(order: ManualOrder, execute: bool) -> None:
    action = "EXECUTE" if execute else "DRY-RUN"
    cash_label = "estimated cost" if order.side == "buy" else "estimated proceeds"
    print()
    print("=== Manual Order Preview ===")
    print(f"mode: {action}")
    print(f"side: {order.side.upper()}")
    print(f"stock: {order.stock_code} {order.stock_name}".rstrip())
    print(f"lots: {order.lots} ({order.lots * LOT_SIZE:,} shares)")
    print(f"limit price: {order.limit_price:.2f}")
    print(f"principal: {format_money(order.estimated_principal)}")
    print(f"fee estimate: {format_money(order.estimated_fee)}")
    print(f"tax estimate: {format_money(order.estimated_tax)}")
    print(f"{cash_label}: {format_money(abs(order.estimated_cash_change))}")
    print()


def write_log(
    order: ManualOrder,
    execute: bool,
    success: bool | None,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "execute": execute,
        "success": success,
        "order": asdict(order),
    }
    with output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def prompt_text(label: str, default: str | None = None) -> str:
    suffix = f" [{default}]" if default not in (None, "") else ""
    while True:
        value = input(f"{label}{suffix}: ").strip()
        if value:
            return value
        if default not in (None, ""):
            return default


def prompt_int(label: str, default: int | None = None) -> int:
    while True:
        try:
            return int(prompt_text(label, None if default is None else str(default)))
        except ValueError:
            print("Please enter an integer.")


def prompt_float(label: str, default: float | None = None) -> float:
    while True:
        try:
            value = prompt_text(label, None if default is None else str(default))
            return float(value)
        except ValueError:
            print("Please enter a number.")


def confirm(prompt: str) -> bool:
    answer = input(f"{prompt} [y/N]: ").strip().lower()
    return answer in {"y", "yes"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Submit one manual buy/sell limit order to the virtual stock platform.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--side", choices=["buy", "sell"], default=None)
    parser.add_argument("--stock-code", default=None)
    parser.add_argument("--lots", type=int, default=None, help="Order size in lots.")
    parser.add_argument("--price", type=float, default=None, help="Limit price.")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually submit the order. Without this flag the script only previews.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the final confirmation prompt when --execute is used.",
    )
    parser.add_argument(
        "--skip-sell-holding-check",
        action="store_true",
        help="Do not check current holdings before a sell order.",
    )
    parser.add_argument(
        "--log-output",
        type=Path,
        default=None,
        help="JSON log path. Defaults to reports/manual_order_TIMESTAMP.json.",
    )
    return parser


def resolve_args(args: argparse.Namespace) -> tuple[str, str, int, float]:
    side = normalize_side(args.side or prompt_text("Side (buy/sell)"))
    stock_code = (args.stock_code or prompt_text("Stock code")).strip()
    lots = args.lots if args.lots is not None else prompt_int("Lots", 1)
    price = args.price if args.price is not None else prompt_float("Limit price")
    return side, stock_code, lots, price


def main() -> None:
    args = build_parser().parse_args()
    side, stock_code, lots, price = resolve_args(args)
    order = build_order(side, stock_code, lots, price)
    print_order(order, args.execute)

    account = ""
    password = ""
    success: bool | None = None
    if args.execute:
        account, password = load_credentials()
        if not args.skip_sell_holding_check:
            check_sell_holding(account, password, order)
        if not args.yes and not confirm("Submit this order"):
            print("Canceled. No order was submitted.")
        else:
            success = submit_order(account, password, order)
            print(f"Submitted. success={success}")
    else:
        print("Dry-run only. Add --execute to submit the order.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_output = args.log_output or DEFAULT_LOG_DIR / f"manual_order_{timestamp}.json"
    write_log(order, args.execute, success, log_output)
    print(f"Log written: {log_output}")


if __name__ == "__main__":
    main()
