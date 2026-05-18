"""
Run the V5 two-stage latest inference pipeline.

Stage 1: use the current V5 1000-stock ranker to select Top-K stocks.
Stage 2: use the V5 price-range regressor to predict next-day low/high for
the selected stocks, producing buy/sell limit price references.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from predict_price_range import latest_price_range_rows  # noqa: E402
from rank_latest import latest_rank_rows  # noqa: E402

DEFAULT_RAW_DIR = ROOT_DIR / "data" / "raw_yahoo_1000"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4_1000"
DEFAULT_RANKER_MODEL = ROOT_DIR / "models" / "v5_stage1_ranker_1000_current.pt"
DEFAULT_PRICE_MODEL = ROOT_DIR / "models" / "v5_price_range.pt"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "v5_two_stage_1000_latest.csv"
DEFAULT_SUMMARY = ROOT_DIR / "reports" / "v5_two_stage_1000_latest_summary.json"

TICK_TABLE = [
    (10, 0.01),
    (50, 0.05),
    (100, 0.10),
    (500, 0.50),
    (1000, 1.00),
    (float("inf"), 5.00),
]


def tick_size(price: float) -> float:
    """Return Taiwan legal tick size for a price."""

    for limit, tick in TICK_TABLE:
        if price < limit:
            return tick
    return 5.0


def floor_price(price: float) -> float:
    """Round down to a legal buy limit price."""

    tick = tick_size(price)
    return math.floor(price / tick) * tick


def ceil_price(price: float) -> float:
    """Round up to a legal sell limit price."""

    tick = tick_size(price)
    return math.ceil(price / tick) * tick


def filter_stage1_candidates(
    rows: list[dict[str, Any]],
    top_k: int,
    min_score: float | None,
    max_stale_days: int | None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Apply score and freshness filters to Stage 1 ranker rows."""

    latest_date_max = max((row["latest_date"] for row in rows), default=None)
    min_allowed_date = None
    if latest_date_max is not None and max_stale_days is not None:
        min_allowed_date = (
            pd.Timestamp(latest_date_max) - pd.Timedelta(days=max_stale_days)
        ).date().isoformat()

    candidates: list[dict[str, Any]] = []
    for row in rows:
        passes_score = min_score is None or row["predicted_return_score"] >= min_score
        passes_fresh = min_allowed_date is None or row["latest_date"] >= min_allowed_date
        if passes_score and passes_fresh:
            candidates.append(row)
        if len(candidates) >= top_k:
            break
    return candidates, min_allowed_date


def run_two_stage(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 1 ranking and Stage 2 range prediction."""

    rank_rows, rank_issues, rank_checkpoint = latest_rank_rows(
        args.raw_dir,
        args.processed_dir,
        args.ranker_model_path,
    )
    candidates, min_allowed_date = filter_stage1_candidates(
        rank_rows,
        args.top_k,
        args.min_score,
        args.max_stale_days,
    )
    candidate_codes = {str(row["stock_code"]) for row in candidates}
    price_rows, price_issues, price_checkpoint = latest_price_range_rows(
        raw_dir=args.raw_dir,
        processed_dir=args.price_processed_dir,
        model_path=args.price_model_path,
        stock_codes=candidate_codes,
    )
    price_by_code = {str(row["stock_code"]): row for row in price_rows}

    merged: list[dict[str, Any]] = []
    for row in candidates:
        code = str(row["stock_code"])
        price = price_by_code.get(code, {})
        pred_low = price.get("pred_next_low")
        pred_high = price.get("pred_next_high")
        merged_row = {
            **row,
            "stage2_pred_next_low": pred_low,
            "stage2_pred_next_high": pred_high,
            "stage2_pred_next_low_return": price.get("pred_next_low_return"),
            "stage2_pred_next_high_return": price.get("pred_next_high_return"),
            "suggested_buy_limit": (
                floor_price(float(pred_low)) if pred_low is not None else None
            ),
            "suggested_sell_limit": (
                ceil_price(float(pred_high)) if pred_high is not None else None
            ),
            "stage2_latest_date": price.get("latest_date"),
        }
        merged.append(merged_row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(merged).to_csv(args.output, index=False, encoding="utf-8-sig")

    summary = {
        "pipeline": "v5_two_stage",
        "stage1": {
            "model_path": str(args.ranker_model_path),
            "feature_version": rank_checkpoint.get("feature_version"),
            "target_mode": rank_checkpoint.get("target_mode"),
            "success_count": len(rank_rows),
            "issue_count": len(rank_issues),
            "top_k": args.top_k,
            "min_score": args.min_score,
            "max_stale_days": args.max_stale_days,
            "min_allowed_date": min_allowed_date,
            "candidate_count": len(candidates),
        },
        "stage2": {
            "model_path": str(args.price_model_path),
            "feature_version": price_checkpoint.get("feature_version"),
            "target": price_checkpoint.get("target"),
            "success_count": len(price_rows),
            "issue_count": len(price_issues),
        },
        "raw_dir": str(args.raw_dir),
        "processed_dir": str(args.processed_dir),
        "price_processed_dir": str(args.price_processed_dir),
        "output": str(args.output),
        "top_candidates": merged,
        "rank_issues": rank_issues,
        "price_issues": price_issues,
    }
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="V5 two-stage latest stock selection + next-day high/low prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--price-processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--ranker-model-path", type=Path, default=DEFAULT_RANKER_MODEL)
    parser.add_argument("--price-model-path", type=Path, default=DEFAULT_PRICE_MODEL)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=1.8)
    parser.add_argument("--max-stale-days", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k 必須大於 0")
    if args.max_stale_days is not None and args.max_stale_days < 0:
        raise ValueError("--max-stale-days 必須大於或等於 0")
    summary = run_two_stage(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
