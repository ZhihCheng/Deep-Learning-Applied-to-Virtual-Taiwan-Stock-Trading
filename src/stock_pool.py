from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_STOCK_FILE = ROOT_DIR / "Taiwan_Stock_Universe_1000.md"
DEFAULT_SYMBOL_MAP = ROOT_DIR / "stock_api" / "stock_symbol_map.json"


@dataclass(frozen=True)
class StockPoolEntry:
    """One target stock with project-wide metadata."""

    code: str
    name: str
    market: str
    yahoo_symbol: str | None


def parse_stock_codes(stock_file: Path = DEFAULT_STOCK_FILE) -> list[str]:
    """Parse stock codes from the project target stock markdown file."""

    text = stock_file.read_text(encoding="utf-8")
    codes = re.findall(
        r"^\s*\d+\.\s+([0-9A-Z]{4,6})\b",
        text,
        flags=re.MULTILINE,
    )
    return list(dict.fromkeys(codes))


def load_symbol_map(
    path: Path = DEFAULT_SYMBOL_MAP,
) -> dict[str, dict[str, str]]:
    """Load the stock symbol map used by data and trading scripts."""

    with path.open("r", encoding="utf-8") as f:
        data: Any = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"股票代號對照表格式錯誤：{path}")
    return data


def yahoo_symbol_for(code: str, market: str) -> str | None:
    """Convert a Taiwan stock code and raw market type into a Yahoo ticker."""

    if market == "OTC":
        return f"{code}.TWO"
    if market in {"TWSE", "ETF"}:
        return f"{code}.TW"
    return None


def load_target_stock_pool(
    stock_file: Path = DEFAULT_STOCK_FILE,
    symbol_map_path: Path = DEFAULT_SYMBOL_MAP,
    *,
    require_yahoo: bool = False,
) -> list[StockPoolEntry]:
    """Load the canonical target stock pool from the current 1000-stock list.

    Args:
        stock_file: Markdown file containing the target stock list.
        symbol_map_path: JSON symbol map with market and name metadata.
        require_yahoo: Drop entries that cannot be converted to Yahoo tickers.

    Returns:
        Project-wide target stock entries in markdown order.
    """

    codes = parse_stock_codes(stock_file)
    symbol_map = load_symbol_map(symbol_map_path)
    entries: list[StockPoolEntry] = []
    missing_codes: list[str] = []

    for code in codes:
        info = symbol_map.get(code)
        if not info:
            missing_codes.append(code)
            if require_yahoo:
                continue
            entries.append(
                StockPoolEntry(
                    code=code,
                    name=code,
                    market="",
                    yahoo_symbol=None,
                )
            )
            continue

        market = str(info.get("type", ""))
        yahoo_symbol = yahoo_symbol_for(code, market)
        if require_yahoo and yahoo_symbol is None:
            continue
        entries.append(
            StockPoolEntry(
                code=code,
                name=str(info.get("name", code)),
                market=market,
                yahoo_symbol=yahoo_symbol,
            )
        )

    if missing_codes:
        missing = ", ".join(missing_codes)
        raise ValueError(f"股票代號不在 symbol map 中：{missing}")

    return entries


def load_target_stock_list(
    stock_file: Path = DEFAULT_STOCK_FILE,
    symbol_map_path: Path = DEFAULT_SYMBOL_MAP,
    *,
    require_yahoo: bool = False,
) -> list[tuple[str, str]]:
    """Return the target stock pool as ``(code, name)`` tuples."""

    return [
        (entry.code, entry.name)
        for entry in load_target_stock_pool(
            stock_file,
            symbol_map_path,
            require_yahoo=require_yahoo,
        )
    ]
