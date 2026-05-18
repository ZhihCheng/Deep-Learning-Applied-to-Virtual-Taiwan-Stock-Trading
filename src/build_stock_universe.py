"""
Build an expanded stock universe aligned with the virtual Taiwan stock platform.

The generated markdown follows the numbered stock-pool format consumed by the
current data collection and training scripts.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from stock_pool import (  # noqa: E402
    DEFAULT_SYMBOL_MAP,
    load_symbol_map,
    parse_stock_codes,
    yahoo_symbol_for,
)

DEFAULT_SEED_FILE = None
DEFAULT_OUTPUT = ROOT_DIR / "Taiwan_Stock_Universe_1000.md"
DEFAULT_CSV_OUTPUT = ROOT_DIR / "reports" / "stock_universe_1000.csv"
DEFAULT_SUMMARY_OUTPUT = ROOT_DIR / "reports" / "stock_universe_1000_summary.json"


@dataclass(frozen=True)
class UniverseEntry:
    """One stock selected for the expanded universe."""

    rank: int
    code: str
    name: str
    market: str
    yahoo_symbol: str
    source: str


def normalize_code(code: str) -> str:
    """Normalize local Taiwan stock codes from mixed external formats."""

    return (
        str(code)
        .strip()
        .upper()
        .removesuffix(".TW")
        .removesuffix(".TWO")
    )


def load_seed_codes(seed_file: Path | None) -> list[str]:
    """Load seed stock codes from an optional markdown stock file."""

    if seed_file is None:
        return []
    return [normalize_code(code) for code in parse_stock_codes(seed_file)]


def iter_platform_candidates(
    symbol_map: dict[str, dict[str, str]],
    fill_markets: set[str],
    *,
    require_yahoo: bool,
) -> list[tuple[str, dict[str, str], str]]:
    """Return platform candidates sorted by code after market filtering."""

    candidates: list[tuple[str, dict[str, str], str]] = []
    for code, info in symbol_map.items():
        normalized_code = normalize_code(code)
        market = str(info.get("type", "")).strip().upper()
        if market not in fill_markets:
            continue
        yahoo_symbol = yahoo_symbol_for(normalized_code, market)
        if require_yahoo and yahoo_symbol is None:
            continue
        candidates.append((normalized_code, info, yahoo_symbol or ""))

    return sorted(candidates, key=lambda item: (item[0], item[1].get("name", "")))


def build_universe(
    symbol_map: dict[str, dict[str, str]],
    *,
    size: int,
    seed_codes: list[str],
    fill_markets: set[str],
    require_yahoo: bool,
    strict_seed_markets: bool,
) -> tuple[list[UniverseEntry], dict[str, Any]]:
    """Build a deterministic expanded universe from the platform symbol map."""

    selected: list[UniverseEntry] = []
    selected_codes: set[str] = set()
    seed_missing: list[str] = []
    seed_yahoo_unsupported: list[str] = []

    def append_entry(code: str, info: dict[str, str], yahoo_symbol: str, source: str) -> None:
        selected.append(
            UniverseEntry(
                rank=len(selected) + 1,
                code=code,
                name=str(info.get("name", code)),
                market=str(info.get("type", "")),
                yahoo_symbol=yahoo_symbol,
                source=source,
            )
        )
        selected_codes.add(code)

    for code in seed_codes:
        info = symbol_map.get(code)
        if info is None:
            seed_missing.append(code)
            continue
        market = str(info.get("type", "")).strip().upper()
        if strict_seed_markets and market not in fill_markets:
            continue
        yahoo_symbol = yahoo_symbol_for(code, market)
        if require_yahoo and yahoo_symbol is None:
            seed_yahoo_unsupported.append(code)
            continue
        if code not in selected_codes:
            append_entry(code, info, yahoo_symbol or "", "seed")
        if len(selected) >= size:
            break

    for code, info, yahoo_symbol in iter_platform_candidates(
        symbol_map,
        fill_markets,
        require_yahoo=require_yahoo,
    ):
        if len(selected) >= size:
            break
        if code in selected_codes:
            continue
        append_entry(code, info, yahoo_symbol, "platform_symbol_map")

    summary: dict[str, Any] = {
        "requested_size": size,
        "selected_count": len(selected),
        "seed_count": len(seed_codes),
        "seed_selected_count": sum(1 for entry in selected if entry.source == "seed"),
        "fill_markets_requested": sorted(fill_markets),
        "require_yahoo": require_yahoo,
        "strict_seed_markets": strict_seed_markets,
        "market_counts": dict(Counter(entry.market for entry in selected)),
        "source_counts": dict(Counter(entry.source for entry in selected)),
        "seed_missing_symbol_map": seed_missing,
        "seed_yahoo_unsupported": seed_yahoo_unsupported,
    }
    return selected, summary


def write_markdown(entries: list[UniverseEntry], output: Path) -> None:
    """Write the expanded universe as a numbered markdown stock list."""

    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 虛擬台股平台對齊 1000 檔股票池",
        "",
        f"> 產生時間：{datetime.now().isoformat(timespec='seconds')}",
        "> 來源：stock_api/stock_symbol_map.json；目前為 V5 1000 檔平台對齊股票池。",
        "> 篩選：平台代號表中可對應 Yahoo ticker；種子股票完整保留，補足來源預設為 TWSE / OTC。",
        "",
    ]
    lines.extend(
        f"{entry.rank}. {entry.code} {entry.name}"
        for entry in entries
    )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(entries: list[UniverseEntry], output: Path) -> None:
    """Write a detailed CSV for audit and filtering."""

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["rank", "code", "name", "market", "yahoo_symbol", "source"],
        )
        writer.writeheader()
        writer.writerows(asdict(entry) for entry in entries)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="產生與虛擬台股平台代號表對齊的擴展股票池",
    )
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--seed-file", type=Path, default=DEFAULT_SEED_FILE)
    parser.add_argument("--symbol-map", type=Path, default=DEFAULT_SYMBOL_MAP)
    parser.add_argument(
        "--markets",
        nargs="+",
        default=["TWSE", "OTC"],
        help="補足股票池時納入的 stock_symbol_map type，例如 TWSE OTC",
    )
    parser.add_argument(
        "--strict-seed-markets",
        action="store_true",
        help="種子股票也套用 --markets 過濾；預設完整保留種子股票",
    )
    parser.add_argument(
        "--allow-yahoo-unsupported",
        action="store_true",
        help="允許無法轉 Yahoo ticker 的標的進入股票池",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.size <= 0:
        raise ValueError("--size 必須大於 0")

    symbol_map = load_symbol_map(args.symbol_map)
    fill_markets = {str(market).strip().upper() for market in args.markets}
    seed_codes = load_seed_codes(args.seed_file)
    entries, summary = build_universe(
        symbol_map,
        size=args.size,
        seed_codes=seed_codes,
        fill_markets=fill_markets,
        require_yahoo=not args.allow_yahoo_unsupported,
        strict_seed_markets=args.strict_seed_markets,
    )
    if len(entries) < args.size:
        raise RuntimeError(
            f"可用股票數只有 {len(entries)}，少於要求的 {args.size}；"
            "請放寬 markets 或允許無 Yahoo ticker 標的。"
        )

    summary.update(
        {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "output": str(args.output),
            "csv_output": str(args.csv_output),
            "summary_output": str(args.summary_output),
        }
    )
    write_markdown(entries, args.output)
    write_csv(entries, args.csv_output)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== 擴展股票池產生完成 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
