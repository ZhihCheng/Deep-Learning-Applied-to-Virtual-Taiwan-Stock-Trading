"""
Fetch recent Yahoo Finance snapshots for the canonical 100-stock target pool.

This script intentionally uses the same stock pool and Yahoo ticker mapping as
manual_trade.py. It is meant for quick freshness checks and model-input
diagnostics, not for sending orders.

Usage:
    python src/recent_stock_snapshot.py
    python src/recent_stock_snapshot.py --intraday
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from manual_trade import fetch_all_trends  # noqa: E402
from stock_pool import (  # noqa: E402
    DEFAULT_STOCK_FILE,
    DEFAULT_SYMBOL_MAP,
    load_symbol_map,
    parse_stock_codes,
)

REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_OUTPUT = REPORT_DIR / "target_stock_pool_latest.csv"
DEFAULT_ISSUES_OUTPUT = REPORT_DIR / "target_stock_pool_latest_issues.json"
DEFAULT_SUMMARY_OUTPUT = REPORT_DIR / "target_stock_pool_latest_summary.json"


def trends_to_frame(trends: list[Any]) -> pd.DataFrame:
    """Convert trend dataclasses to a ranked DataFrame."""

    ranked = sorted(trends, key=lambda item: item.score, reverse=True)
    rows = []
    for rank, trend in enumerate(ranked, start=1):
        row = asdict(trend)
        row["score_rank"] = rank
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(
    output: Path,
    issues_output: Path,
    trends: list[Any],
    issues: list[Any],
    stock_count: int,
    range_value: str,
    intraday: bool,
) -> dict[str, Any]:
    """Write and return a compact JSON summary for the snapshot run."""

    latest_dates = [str(trend.latest_date) for trend in trends]
    source_kinds = Counter(
        str(trend.data_source).split(":", maxsplit=1)[0]
        for trend in trends
    )
    issue_stages = Counter(issue.stage for issue in issues)
    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "stock_count": stock_count,
        "success_count": len(trends),
        "issue_count": len(issues),
        "range": range_value,
        "intraday": intraday,
        "latest_date_min": min(latest_dates) if latest_dates else None,
        "latest_date_max": max(latest_dates) if latest_dates else None,
        "data_source_kinds": dict(source_kinds),
        "issue_stages": dict(issue_stages),
        "output": str(output),
        "issues_output": str(issues_output),
    }
    return payload


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="抓取統一 100 檔目標股票池的近期行情摘要",
    )
    parser.add_argument("--stock-file", type=Path, default=DEFAULT_STOCK_FILE)
    parser.add_argument("--symbol-map", type=Path, default=DEFAULT_SYMBOL_MAP)
    parser.add_argument("--range", dest="range_value", default="6mo")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument(
        "--intraday",
        action="store_true",
        help="使用 Yahoo 1 分鐘資料覆蓋最新價、當日 high/low",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--issues-output", type=Path, default=DEFAULT_ISSUES_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_OUTPUT)
    return parser


def main() -> None:
    """Fetch and write recent snapshots for the target stock pool."""

    args = build_parser().parse_args()
    if args.workers <= 0:
        raise ValueError("--workers 必須大於 0")
    if args.retries <= 0:
        raise ValueError("--retries 必須大於 0")

    codes = parse_stock_codes(args.stock_file)
    symbol_map = load_symbol_map(args.symbol_map)
    trends, issues = fetch_all_trends(
        codes=codes,
        symbol_map=symbol_map,
        range_value=args.range_value,
        retries=args.retries,
        workers=args.workers,
        side="buy",
        intraday=args.intraday,
        range_position_weight=0.0,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.issues_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)

    trends_to_frame(trends).to_csv(args.output, index=False, encoding="utf-8-sig")
    args.issues_output.write_text(
        json.dumps(
            [asdict(issue) for issue in sorted(issues, key=lambda item: item.code)],
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    summary = write_summary(
        args.output,
        args.issues_output,
        trends,
        issues,
        len(codes),
        args.range_value,
        args.intraday,
    )
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== 近期行情快照 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"CSV：{args.output}")
    print(f"問題清單：{args.issues_output}")
    print(f"摘要：{args.summary_output}")


if __name__ == "__main__":
    main()
