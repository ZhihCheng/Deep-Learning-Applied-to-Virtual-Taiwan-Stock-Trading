"""
Collect Yahoo Finance daily OHLCV data for the canonical target stock pool.

The output schema matches data/raw/*.parquet closely enough for the existing
feature pipeline: date, open, high, low, close, capacity, turnover, change,
transaction_volume, stock_code_id, split.

Usage:
    python src/yahoo_history_collector.py
    python src/yahoo_history_collector.py --start-date 2024-11-01
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from data_collector import label_splits  # noqa: E402
from stock_pool import (  # noqa: E402
    DEFAULT_STOCK_FILE,
    DEFAULT_SYMBOL_MAP,
    StockPoolEntry,
    load_target_stock_pool,
)

YAHOO_CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}"
TAIPEI_TZ = ZoneInfo("Asia/Taipei")
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "raw_yahoo"
DEFAULT_SUMMARY_OUTPUT = ROOT_DIR / "reports" / "yahoo_history_collection_summary.json"
DEFAULT_START_DATE = "2024-11-01"


@dataclass(frozen=True)
class CollectionIssue:
    """A stock that could not be collected from Yahoo."""

    code: str
    name: str
    yahoo_symbol: str | None
    reason: str


def today_taipei() -> str:
    """Return today's date in Taipei as YYYY-MM-DD."""

    return datetime.now(TAIPEI_TZ).date().isoformat()


def timestamp_for_date(date_text: str) -> int:
    """Convert a local Taipei date string into a Unix timestamp."""

    return int(pd.Timestamp(date_text, tz=TAIPEI_TZ).timestamp())


def fetch_yahoo_daily(
    entry: StockPoolEntry,
    start_date: str,
    end_date: str,
    retries: int,
) -> pd.DataFrame:
    """Fetch daily Yahoo OHLCV data and convert it to the project schema."""

    if entry.yahoo_symbol is None:
        raise ValueError("missing Yahoo symbol")

    params = {
        "period1": timestamp_for_date(start_date),
        "period2": timestamp_for_date(
            (pd.Timestamp(end_date) + pd.Timedelta(days=1)).date().isoformat()
        ),
        "interval": "1d",
        "events": "history",
    }
    headers = {"User-Agent": "Mozilla/5.0"}
    raw: dict[str, Any] | None = None
    for attempt in range(retries):
        response = requests.get(
            YAHOO_CHART_URL.format(symbol=entry.yahoo_symbol),
            params=params,
            headers=headers,
            timeout=20,
        )
        if response.status_code == 429:
            time.sleep(1.5 * (attempt + 1))
            continue
        response.raise_for_status()
        raw = response.json()
        break

    if raw is None:
        raise RuntimeError("Yahoo rate limited all attempts")

    result = (raw.get("chart", {}).get("result") or [None])[0]
    if not result:
        raise RuntimeError("Yahoo returned no chart result")

    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    rows: list[dict[str, Any]] = []
    for timestamp, open_, high, low, close, volume in zip(
        result.get("timestamp") or [],
        quote.get("open") or [],
        quote.get("high") or [],
        quote.get("low") or [],
        quote.get("close") or [],
        quote.get("volume") or [],
    ):
        if close is None:
            continue
        close_value = float(close)
        volume_value = int(volume or 0)
        rows.append(
            {
                "date": pd.to_datetime(timestamp, unit="s", utc=True)
                .tz_convert(TAIPEI_TZ)
                .tz_localize(None)
                .normalize(),
                "capacity": volume_value,
                "turnover": int(round(close_value * volume_value)),
                "high": float(high if high is not None else close_value),
                "low": float(low if low is not None else close_value),
                "close": close_value,
                "change": 0.0,
                "transaction_volume": 0,
                "stock_code_id": entry.code,
                "open": float(open_ if open_ is not None else close_value),
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("Yahoo returned no usable daily rows")

    df = df.sort_values("date").drop_duplicates("date").reset_index(drop=True)
    df["change"] = df["close"].diff().fillna(0.0)
    df = label_splits(df)
    return df[
        [
            "date",
            "capacity",
            "turnover",
            "high",
            "low",
            "close",
            "change",
            "transaction_volume",
            "stock_code_id",
            "open",
            "split",
        ]
    ]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="用 Yahoo Finance 抓取統一 100 檔股票池的日線資料",
    )
    parser.add_argument("--stock-file", type=Path, default=DEFAULT_STOCK_FILE)
    parser.add_argument("--symbol-map", type=Path, default=DEFAULT_SYMBOL_MAP)
    parser.add_argument("--start-date", default=DEFAULT_START_DATE)
    parser.add_argument("--end-date", default=today_taipei())
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="除錯用，只抓前 N 檔")
    return parser


def main() -> None:
    """Collect Yahoo daily data for the target stock pool."""

    args = build_parser().parse_args()
    if args.retries <= 0:
        raise ValueError("--retries 必須大於 0")
    if pd.Timestamp(args.end_date) < pd.Timestamp(args.start_date):
        raise ValueError("--end-date 不可早於 --start-date")

    entries = load_target_stock_pool(
        args.stock_file,
        args.symbol_map,
        require_yahoo=True,
    )
    if args.limit > 0:
        entries = entries[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)

    issues: list[CollectionIssue] = []
    summaries: list[dict[str, Any]] = []
    for entry in tqdm(entries, desc="Yahoo 日線", unit="檔", ncols=80):
        try:
            df = fetch_yahoo_daily(
                entry,
                args.start_date,
                args.end_date,
                args.retries,
            )
            output_path = args.output_dir / f"{entry.code}.parquet"
            df.to_parquet(output_path, index=False, engine="pyarrow")
            summaries.append(
                {
                    "code": entry.code,
                    "name": entry.name,
                    "yahoo_symbol": entry.yahoo_symbol,
                    "rows": int(len(df)),
                    "start": str(df["date"].min().date()),
                    "end": str(df["date"].max().date()),
                    "output": str(output_path),
                }
            )
        except Exception as exc:
            issues.append(
                CollectionIssue(
                    code=entry.code,
                    name=entry.name,
                    yahoo_symbol=entry.yahoo_symbol,
                    reason=f"{type(exc).__name__}: {exc}",
                )
            )

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stock_count": len(entries),
        "success_count": len(summaries),
        "issue_count": len(issues),
        "start_date": args.start_date,
        "end_date_requested": args.end_date,
        "latest_data_min": min((row["end"] for row in summaries), default=None),
        "latest_data_max": max((row["end"] for row in summaries), default=None),
        "output_dir": str(args.output_dir),
        "stocks": summaries,
        "issues": [asdict(issue) for issue in issues],
    }
    args.summary_output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== Yahoo 歷史日線收集摘要 ===")
    print(json.dumps({k: v for k, v in payload.items() if k not in {"stocks", "issues"}}, ensure_ascii=False, indent=2))
    print(f"摘要：{args.summary_output}")


if __name__ == "__main__":
    main()
