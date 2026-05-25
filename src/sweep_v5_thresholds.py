"""
Sweep V5 Stage 1 min-score thresholds on a two-stage signal set.

The ranker score scale changes when Stage 1 target labels change. This utility
reuses one merged V5 signal frame and runs the limit-fill backtest across
candidate min-score thresholds, so threshold selection is based on PnL and
trade count rather than a hard-coded score from an older checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from backtest_v5_two_stage import (  # noqa: E402
    DEFAULT_PRICE_MODEL,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RANKER_MODEL,
    ENTRY_PRICE_MODES,
    EXIT_PRICE_MODES,
    PRICE_PROCESSED_DIR,
    V5BacktestConfig,
    build_price_prediction_frame,
    merge_stage_predictions,
    run_v5_backtest,
)
from backtest_ranker import build_ranker_prediction_frame  # noqa: E402

REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_THRESHOLDS = "-999,1.2,1.4,1.6,1.8,2.0,2.2,2.4,2.6,2.8,3.0"


def parse_thresholds(value: str) -> list[float]:
    """Parse comma-separated threshold values."""

    thresholds: list[float] = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        thresholds.append(float(item))
    if not thresholds:
        raise ValueError("--thresholds must contain at least one numeric value")
    return thresholds


def load_or_build_signal_frame(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load a precomputed signal CSV or build one from V5 checkpoints."""

    metadata: dict[str, Any] = {}
    if args.signals_csv is not None:
        signal_df = pd.read_csv(args.signals_csv, low_memory=False)
        metadata["signals_csv"] = str(args.signals_csv)
    else:
        rank_df, rank_checkpoint = build_ranker_prediction_frame(
            args.ranker_model_path,
            args.processed_dir,
            args.split,
        )
        price_df, price_checkpoint = build_price_prediction_frame(
            args.price_model_path,
            args.price_processed_dir,
            args.split,
            args.batch_size,
            args.target_clip,
            args.limit_stocks,
            calibration_split=args.stage2_calibration_split,
            manual_low_bias_pct=args.stage2_low_bias_pct,
            manual_high_bias_pct=args.stage2_high_bias_pct,
            calibration_strength=args.stage2_calibration_strength,
        )
        signal_df = merge_stage_predictions(rank_df, price_df)
        metadata["model_paths"] = {
            "ranker": str(args.ranker_model_path),
            "price_range": str(args.price_model_path),
        }
        metadata["checkpoints"] = {
            "ranker": {
                "target_mode": rank_checkpoint.get("target_mode"),
                "window_mode": rank_checkpoint.get("window_mode"),
                "target_config": rank_checkpoint.get("target_config"),
                "epoch": rank_checkpoint.get("epoch"),
            },
            "price_range": {
                "target": price_checkpoint.get("target"),
                "epoch": price_checkpoint.get("epoch"),
                "stage2_calibration": price_checkpoint.get("stage2_calibration"),
            },
        }

    for col in ("date", "next_date"):
        if col in signal_df.columns:
            signal_df[col] = pd.to_datetime(signal_df[col])
    signal_df["stock_code"] = signal_df["stock_code"].astype(str)
    return signal_df.sort_values(["date", "rank"]).reset_index(drop=True), metadata


def average_candidates_per_day(signal_df: pd.DataFrame, threshold: float) -> float:
    """Return the average number of rows passing the threshold per signal day."""

    if threshold <= -999:
        return float(signal_df.groupby("date").size().mean())
    filtered = signal_df[signal_df["score"].astype(float) >= threshold]
    if filtered.empty:
        return 0.0
    return float(filtered.groupby("date").size().mean())


def run_sweep(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the threshold sweep and return row-level plus aggregate outputs."""

    signal_df, metadata = load_or_build_signal_frame(args)
    thresholds = parse_thresholds(args.thresholds)
    rows: list[dict[str, Any]] = []

    for threshold in thresholds:
        config = V5BacktestConfig(
            split=args.split,
            initial_cash=args.initial_cash,
            top_k=args.top_k,
            candidate_pool_size=None,
            max_positions=args.max_positions,
            rebalance_every=args.rebalance_every,
            max_position_pct=args.max_position_pct,
            min_score=threshold,
            buy_limit_offset_pct=args.buy_limit_offset_pct,
            sell_limit_offset_pct=args.sell_limit_offset_pct,
            entry_price_mode=args.entry_price_mode,
            exit_price_mode=args.exit_price_mode,
            exit_market_on_drop=args.exit_market_on_drop,
            hybrid_entry_max_rank=args.hybrid_entry_max_rank,
            hybrid_entry_min_score=args.hybrid_entry_min_score,
            hybrid_entry_min_market_breadth5=args.hybrid_entry_min_market_breadth5,
            hybrid_entry_min_market_ret20=args.hybrid_entry_min_market_ret20,
            min_expected_edge_pct=args.min_expected_edge_pct,
            min_predicted_range_pct=args.min_predicted_range_pct,
            min_vol_ma20=args.min_vol_ma20,
            min_volume_percentile=args.min_volume_percentile,
            max_entry_vol20=args.max_entry_vol20,
            min_market_breadth5=args.min_market_breadth5,
            min_market_ret20=args.min_market_ret20,
            exclude_zero_volume=args.exclude_zero_volume,
            exclude_stale_close=args.exclude_stale_close,
        )
        _, orders, _, summary = run_v5_backtest(signal_df, config)
        row = {
            "min_score": threshold,
            "total_return": summary["strategy"]["total_return"],
            "max_drawdown": summary["strategy"]["max_drawdown"],
            "trade_count": summary["strategy"]["trade_count"],
            "win_rate": summary["strategy"]["win_rate"],
            "buy_orders": summary["limit_order_summary"]["buy_orders"],
            "buy_fill_rate": summary["limit_order_summary"]["buy_fill_rate"],
            "sell_orders": summary["limit_order_summary"]["sell_orders"],
            "sell_fill_rate": summary["limit_order_summary"]["sell_fill_rate"],
            "gate_passed_rows": summary["trade_gate_summary"]["passed_rows"],
            "gate_rejected_rows": summary["trade_gate_summary"]["rejected_rows"],
            "avg_candidates_per_day": round(average_candidates_per_day(signal_df, threshold), 3),
            "order_count": int(len(orders)),
        }
        rows.append(row)

    sweep_df = pd.DataFrame(rows).sort_values("min_score").reset_index(drop=True)
    tradeable = sweep_df[sweep_df["trade_count"] >= args.min_trades_for_best]
    best_tradeable = (
        tradeable.sort_values(["total_return", "max_drawdown"], ascending=[False, False])
        .head(1)
        .to_dict(orient="records")
    )
    best_any = (
        sweep_df.sort_values(["total_return", "max_drawdown"], ascending=[False, False])
        .head(1)
        .to_dict(orient="records")
    )
    report = {
        "report": "v5_min_score_sweep",
        "metadata": metadata,
        "thresholds": thresholds,
        "min_trades_for_best": args.min_trades_for_best,
        "trade_gate_config": {
            "min_expected_edge_pct": args.min_expected_edge_pct,
            "min_predicted_range_pct": args.min_predicted_range_pct,
            "entry_price_mode": args.entry_price_mode,
            "exit_price_mode": args.exit_price_mode,
            "exit_market_on_drop": args.exit_market_on_drop,
            "hybrid_entry_max_rank": args.hybrid_entry_max_rank,
            "hybrid_entry_min_score": args.hybrid_entry_min_score,
            "hybrid_entry_min_market_breadth5": args.hybrid_entry_min_market_breadth5,
            "hybrid_entry_min_market_ret20": args.hybrid_entry_min_market_ret20,
            "min_vol_ma20": args.min_vol_ma20,
            "min_volume_percentile": args.min_volume_percentile,
            "max_entry_vol20": args.max_entry_vol20,
            "min_market_breadth5": args.min_market_breadth5,
            "min_market_ret20": args.min_market_ret20,
            "exclude_zero_volume": args.exclude_zero_volume,
            "exclude_stale_close": args.exclude_stale_close,
        },
        "best_with_min_trades": best_tradeable[0] if best_tradeable else None,
        "best_any": best_any[0] if best_any else None,
        "note": "best_any may be a no-trade result; use best_with_min_trades for model comparison.",
        "rows": sweep_df.replace({np.nan: None}).to_dict(orient="records"),
    }
    return sweep_df, report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="Sweep V5 min-score thresholds using two-stage limit-fill backtest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--signals-csv", type=Path, default=None)
    parser.add_argument("--ranker-model-path", type=Path, default=DEFAULT_RANKER_MODEL)
    parser.add_argument("--price-model-path", type=Path, default=DEFAULT_PRICE_MODEL)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--price-processed-dir", type=Path, default=PRICE_PROCESSED_DIR)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--thresholds", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--min-trades-for-best", type=int, default=10)
    parser.add_argument("--initial-cash", type=float, default=10_000_000)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument("--buy-limit-offset-pct", type=float, default=0.0)
    parser.add_argument("--sell-limit-offset-pct", type=float, default=0.0)
    parser.add_argument("--entry-price-mode", choices=ENTRY_PRICE_MODES, default="predicted_low")
    parser.add_argument("--exit-price-mode", choices=EXIT_PRICE_MODES, default="predicted_high")
    parser.add_argument("--exit-market-on-drop", action="store_true")
    parser.add_argument("--hybrid-entry-max-rank", type=int, default=2)
    parser.add_argument("--hybrid-entry-min-score", type=float, default=None)
    parser.add_argument("--hybrid-entry-min-market-breadth5", type=float, default=None)
    parser.add_argument("--hybrid-entry-min-market-ret20", type=float, default=None)
    parser.add_argument("--min-expected-edge-pct", type=float, default=0.0)
    parser.add_argument("--min-predicted-range-pct", type=float, default=0.0)
    parser.add_argument("--min-vol-ma20", type=float, default=0.0)
    parser.add_argument("--min-volume-percentile", type=float, default=0.0)
    parser.add_argument("--max-entry-vol20", type=float, default=None)
    parser.add_argument("--min-market-breadth5", type=float, default=None)
    parser.add_argument("--min-market-ret20", type=float, default=None)
    parser.add_argument("--exclude-zero-volume", action="store_true")
    parser.add_argument("--exclude-stale-close", action="store_true")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--target-clip", type=float, default=None)
    parser.add_argument("--limit-stocks", type=int, default=0)
    parser.add_argument(
        "--stage2-calibration-split",
        choices=["train", "val", "test"],
        default=None,
        help="Estimate Stage 2 low/high return bias from this split and subtract it.",
    )
    parser.add_argument(
        "--stage2-low-bias-pct",
        type=float,
        default=None,
        help="Manual Stage 2 low-return bias to subtract; requires high bias too.",
    )
    parser.add_argument(
        "--stage2-high-bias-pct",
        type=float,
        default=None,
        help="Manual Stage 2 high-return bias to subtract; requires low bias too.",
    )
    parser.add_argument(
        "--stage2-calibration-strength",
        type=float,
        default=1.0,
        help="Multiplier for Stage 2 bias subtraction.",
    )
    parser.add_argument("--output-prefix", default="v5_min_score_sweep")
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.initial_cash <= 0:
        raise ValueError("--initial-cash must be greater than 0")
    if args.top_k <= 0 or args.max_positions <= 0:
        raise ValueError("--top-k and --max-positions must be greater than 0")
    if args.rebalance_every <= 0:
        raise ValueError("--rebalance-every must be greater than 0")
    if args.min_trades_for_best < 0:
        raise ValueError("--min-trades-for-best must be non-negative")
    if args.stage2_calibration_strength < 0:
        raise ValueError("--stage2-calibration-strength must be non-negative")
    if args.min_expected_edge_pct < 0:
        raise ValueError("--min-expected-edge-pct must be non-negative")
    if args.min_predicted_range_pct < 0:
        raise ValueError("--min-predicted-range-pct must be non-negative")
    if args.min_vol_ma20 < 0:
        raise ValueError("--min-vol-ma20 must be non-negative")
    if not 0 <= args.min_volume_percentile <= 1:
        raise ValueError("--min-volume-percentile must be between 0 and 1")
    if args.max_entry_vol20 is not None and args.max_entry_vol20 <= 0:
        raise ValueError("--max-entry-vol20 must be greater than 0")
    if args.min_market_breadth5 is not None and not 0 <= args.min_market_breadth5 <= 1:
        raise ValueError("--min-market-breadth5 must be between 0 and 1")
    if args.hybrid_entry_max_rank < 0:
        raise ValueError("--hybrid-entry-max-rank must be non-negative")
    if (
        args.hybrid_entry_min_market_breadth5 is not None
        and not 0 <= args.hybrid_entry_min_market_breadth5 <= 1
    ):
        raise ValueError("--hybrid-entry-min-market-breadth5 must be between 0 and 1")

    sweep_df, report = run_sweep(args)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / f"{args.output_prefix}.csv"
    summary_path = REPORT_DIR / f"{args.output_prefix}_summary.json"
    sweep_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(sweep_df.to_string(index=False))
    print(f"Outputs written: {csv_path} / {summary_path}")


if __name__ == "__main__":
    main()
