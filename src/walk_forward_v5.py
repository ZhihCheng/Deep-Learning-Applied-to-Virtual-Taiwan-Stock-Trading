"""
Walk-forward style validation for the V5 two-stage strategy.

This first V5.1 implementation uses the current fixed checkpoints and slices a
historical split into consecutive signal-date windows. Each window is backtested
independently so we can see when the V5 signal works or fails before changing
labels, calibration, or model features.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from backtest_ranker import build_ranker_prediction_frame  # noqa: E402
from backtest_v5_two_stage import (  # noqa: E402
    DEFAULT_PRICE_MODEL,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RANKER_MODEL,
    ENTRY_PRICE_MODES,
    EXECUTE_PROFILES,
    EXIT_PRICE_MODES,
    PRICE_PROCESSED_DIR,
    REPORT_DIR,
    V5BacktestConfig,
    apply_execute_profile,
    build_price_prediction_frame,
    merge_stage_predictions,
    run_v5_backtest,
)


DEFAULT_OUTPUT_PREFIX = "v5_walk_forward_test_w20_s20"


def load_or_build_signal_frame(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Load a merged signal CSV or build one from the V5 checkpoints."""

    if args.signals_csv is not None:
        signal_df = pd.read_csv(args.signals_csv, low_memory=False)
        rank_checkpoint: dict[str, Any] = {}
        price_checkpoint: dict[str, Any] = {}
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

    for col in ("date", "next_date"):
        if col in signal_df.columns:
            signal_df[col] = pd.to_datetime(signal_df[col])
    if "stock_code" in signal_df.columns:
        signal_df["stock_code"] = signal_df["stock_code"].astype(str)
    return signal_df.sort_values(["date", "rank"]).reset_index(drop=True), rank_checkpoint, price_checkpoint


def iter_date_windows(
    dates: list[pd.Timestamp],
    *,
    window_size: int,
    step_size: int,
    min_window_size: int,
) -> list[tuple[int, pd.Timestamp, pd.Timestamp, list[pd.Timestamp]]]:
    """Build rolling windows from sorted unique signal dates."""

    if window_size <= 0:
        raise ValueError("--window-size must be greater than 0")
    if step_size <= 0:
        raise ValueError("--step-size must be greater than 0")
    if min_window_size <= 0:
        raise ValueError("--min-window-size must be greater than 0")

    windows: list[tuple[int, pd.Timestamp, pd.Timestamp, list[pd.Timestamp]]] = []
    start = 0
    window_index = 1
    while start < len(dates):
        window_dates = dates[start : start + window_size]
        if len(window_dates) < min_window_size:
            break
        windows.append((window_index, window_dates[0], window_dates[-1], window_dates))
        start += step_size
        window_index += 1
    return windows


def _nested_get(data: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Read a nested dict value without noisy KeyError handling."""

    current: Any = data
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def summarize_window(
    *,
    window_index: int,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
    signal_df: pd.DataFrame,
    summary: dict[str, Any],
) -> dict[str, Any]:
    """Flatten one V5 backtest summary into a CSV-friendly row."""

    return {
        "window": window_index,
        "start_date": start_date.date().isoformat(),
        "end_date": end_date.date().isoformat(),
        "signal_days": int(signal_df["date"].nunique()),
        "signal_rows": int(len(signal_df)),
        "stock_count": int(signal_df["stock_code"].nunique()),
        "total_return": _nested_get(summary, "strategy", "total_return", default=0.0),
        "annual_return": _nested_get(summary, "strategy", "annual_return", default=0.0),
        "max_drawdown": _nested_get(summary, "strategy", "max_drawdown", default=0.0),
        "sharpe_ratio": _nested_get(summary, "strategy", "sharpe_ratio", default=0.0),
        "final_equity": _nested_get(summary, "strategy", "final_equity", default=0.0),
        "trade_count": _nested_get(summary, "strategy", "trade_count", default=0),
        "closed_trade_count": _nested_get(summary, "strategy", "closed_trade_count", default=0),
        "win_rate": _nested_get(summary, "strategy", "win_rate", default=0.0),
        "buy_orders": _nested_get(summary, "limit_order_summary", "buy_orders", default=0),
        "buy_fill_rate": _nested_get(summary, "limit_order_summary", "buy_fill_rate", default=0.0),
        "sell_orders": _nested_get(summary, "limit_order_summary", "sell_orders", default=0),
        "sell_fill_rate": _nested_get(summary, "limit_order_summary", "sell_fill_rate", default=0.0),
        "gate_passed_rows": _nested_get(summary, "trade_gate_summary", "passed_rows", default=0),
        "gate_rejected_rows": _nested_get(summary, "trade_gate_summary", "rejected_rows", default=0),
        "stage2_coverage_rate": _nested_get(summary, "stage2_coverage", "coverage_rate", default=0.0),
        "daily_topk_future_return": _nested_get(
            summary,
            "signal_summary",
            "daily_topk_future_return",
            default=0.0,
        ),
        "daily_universe_future_return": _nested_get(
            summary,
            "signal_summary",
            "daily_universe_future_return",
            default=0.0,
        ),
        "daily_topk_excess_future_return": _nested_get(
            summary,
            "signal_summary",
            "daily_topk_excess_future_return",
            default=0.0,
        ),
        "daily_topk_excess_win_rate": _nested_get(
            summary,
            "signal_summary",
            "daily_topk_excess_win_rate",
            default=0.0,
        ),
        "daily_long_short_spread": _nested_get(
            summary,
            "signal_summary",
            "daily_long_short_spread",
            default=0.0,
        ),
        "topk_hit_rate": _nested_get(summary, "signal_summary", "topk_hit_rate", default=0.0),
    }


def aggregate_windows(window_df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate all window rows into a compact summary."""

    if window_df.empty:
        return {
            "window_count": 0,
            "positive_return_rate": 0.0,
            "positive_excess_rate": 0.0,
        }

    return {
        "window_count": int(len(window_df)),
        "positive_return_windows": int((window_df["total_return"] > 0).sum()),
        "positive_return_rate": round(float((window_df["total_return"] > 0).mean()), 6),
        "positive_excess_windows": int(
            (window_df["daily_topk_excess_future_return"] > 0).sum()
        ),
        "positive_excess_rate": round(
            float((window_df["daily_topk_excess_future_return"] > 0).mean()),
            6,
        ),
        "mean_total_return": round(float(window_df["total_return"].mean()), 6),
        "median_total_return": round(float(window_df["total_return"].median()), 6),
        "mean_max_drawdown": round(float(window_df["max_drawdown"].mean()), 6),
        "mean_topk_excess": round(
            float(window_df["daily_topk_excess_future_return"].mean()),
            6,
        ),
        "mean_topk_excess_win_rate": round(
            float(window_df["daily_topk_excess_win_rate"].mean()),
            6,
        ),
        "mean_long_short_spread": round(
            float(window_df["daily_long_short_spread"].mean()),
            6,
        ),
        "mean_buy_fill_rate": round(float(window_df["buy_fill_rate"].mean()), 6),
        "mean_sell_fill_rate": round(float(window_df["sell_fill_rate"].mean()), 6),
        "total_gate_passed_rows": int(window_df["gate_passed_rows"].sum()),
        "total_gate_rejected_rows": int(window_df["gate_rejected_rows"].sum()),
        "best_window": window_df.loc[window_df["total_return"].idxmax()].to_dict(),
        "worst_window": window_df.loc[window_df["total_return"].idxmin()].to_dict(),
    }


def run_walk_forward(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build V5 historical signals and run windowed backtests."""

    signal_df, rank_checkpoint, price_checkpoint = load_or_build_signal_frame(args)

    unique_dates = [pd.Timestamp(value) for value in signal_df["date"].drop_duplicates()]
    windows = iter_date_windows(
        unique_dates,
        window_size=args.window_size,
        step_size=args.step_size,
        min_window_size=args.min_window_size,
    )
    if not windows:
        raise ValueError("No walk-forward windows were produced; adjust window settings.")

    rows: list[dict[str, Any]] = []
    window_summaries: list[dict[str, Any]] = []
    for window_index, start_date, end_date, window_dates in windows:
        date_set = set(window_dates)
        window_signal = signal_df[signal_df["date"].isin(date_set)].copy()
        config = V5BacktestConfig(
            split=args.split,
            initial_cash=args.initial_cash,
            top_k=args.top_k,
            candidate_pool_size=args.candidate_pool_size,
            hold_pool_size=args.hold_pool_size,
            max_positions=args.max_positions,
            rebalance_every=args.rebalance_every,
            max_rebalance_sells=args.max_rebalance_sells,
            max_rebalance_buys=args.max_rebalance_buys,
            max_position_pct=args.max_position_pct,
            min_score=args.min_score,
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
            execute_profile=args.execute_profile,
        )
        _, _, _, summary = run_v5_backtest(window_signal, config)
        rows.append(
            summarize_window(
                window_index=window_index,
                start_date=start_date,
                end_date=end_date,
                signal_df=window_signal,
                summary=summary,
            )
        )
        if args.include_window_summaries:
            window_summaries.append(
                {
                    "window": window_index,
                    "start_date": start_date.date().isoformat(),
                    "end_date": end_date.date().isoformat(),
                    "summary": summary,
                }
            )

    window_df = pd.DataFrame(rows)
    aggregate = aggregate_windows(window_df)
    report = {
        "report": "v5_walk_forward",
        "split": args.split,
        "model_paths": {
            "ranker": str(args.ranker_model_path),
            "price_range": str(args.price_model_path),
        },
        "processed_dirs": {
            "ranker": str(args.processed_dir),
            "price_range": str(args.price_processed_dir),
        },
        "source_signals_csv": None if args.signals_csv is None else str(args.signals_csv),
        "window_config": {
            "window_size": args.window_size,
            "step_size": args.step_size,
            "min_window_size": args.min_window_size,
        },
        "strategy_config": {
            "initial_cash": args.initial_cash,
            "execute_profile": args.execute_profile,
            "top_k": args.top_k,
            "candidate_pool_size": args.candidate_pool_size,
            "hold_pool_size": args.hold_pool_size,
            "max_positions": args.max_positions,
            "rebalance_every": args.rebalance_every,
            "max_rebalance_sells": args.max_rebalance_sells,
            "max_rebalance_buys": args.max_rebalance_buys,
            "max_position_pct": args.max_position_pct,
            "min_score": args.min_score,
            "buy_limit_offset_pct": args.buy_limit_offset_pct,
            "sell_limit_offset_pct": args.sell_limit_offset_pct,
            "entry_price_mode": args.entry_price_mode,
            "exit_price_mode": args.exit_price_mode,
            "exit_market_on_drop": args.exit_market_on_drop,
            "hybrid_entry_max_rank": args.hybrid_entry_max_rank,
            "hybrid_entry_min_score": args.hybrid_entry_min_score,
            "hybrid_entry_min_market_breadth5": args.hybrid_entry_min_market_breadth5,
            "hybrid_entry_min_market_ret20": args.hybrid_entry_min_market_ret20,
            "min_expected_edge_pct": args.min_expected_edge_pct,
            "min_predicted_range_pct": args.min_predicted_range_pct,
            "min_vol_ma20": args.min_vol_ma20,
            "min_volume_percentile": args.min_volume_percentile,
            "max_entry_vol20": args.max_entry_vol20,
            "min_market_breadth5": args.min_market_breadth5,
            "min_market_ret20": args.min_market_ret20,
            "exclude_zero_volume": args.exclude_zero_volume,
            "exclude_stale_close": args.exclude_stale_close,
        },
        "checkpoints": {
            "ranker": {
                "model_name": rank_checkpoint.get("model_name"),
                "epoch": rank_checkpoint.get("epoch"),
                "target_mode": rank_checkpoint.get("target_mode"),
                "window_mode": rank_checkpoint.get("window_mode"),
                "sample_filters": rank_checkpoint.get("sample_filters"),
                "target_config": rank_checkpoint.get("target_config"),
                "feature_version": rank_checkpoint.get("feature_version"),
                "train_splits": rank_checkpoint.get("train_splits"),
            },
            "price_range": {
                "model_name": price_checkpoint.get("model_name"),
                "epoch": price_checkpoint.get("epoch"),
                "target": price_checkpoint.get("target"),
                "feature_version": price_checkpoint.get("feature_version"),
                "train_splits": price_checkpoint.get("train_splits"),
                "stage2_calibration": price_checkpoint.get("stage2_calibration"),
            },
        },
        "aggregate": aggregate,
        "windows": rows,
    }
    if args.include_window_summaries:
        report["window_summaries"] = window_summaries
    return window_df, report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="V5 walk-forward window validation",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ranker-model-path", type=Path, default=DEFAULT_RANKER_MODEL)
    parser.add_argument("--price-model-path", type=Path, default=DEFAULT_PRICE_MODEL)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--price-processed-dir", type=Path, default=PRICE_PROCESSED_DIR)
    parser.add_argument(
        "--signals-csv",
        type=Path,
        default=None,
        help="Use an existing merged V5 signals CSV instead of running model inference.",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--step-size", type=int, default=20)
    parser.add_argument("--min-window-size", type=int, default=5)
    parser.add_argument("--initial-cash", type=float, default=10_000_000)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=None,
        help="Optional pre-gate candidate pool size; defaults to --top-k.",
    )
    parser.add_argument(
        "--hold-pool-size",
        type=int,
        default=None,
        help="Optional post-gate keep pool for existing positions; defaults to --top-k.",
    )
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--max-rebalance-sells", type=int, default=None)
    parser.add_argument("--max-rebalance-buys", type=int, default=None)
    parser.add_argument(
        "--execute-profile",
        choices=EXECUTE_PROFILES,
        default="baseline",
        help="Named validation profile; conservative enables low-turnover guards.",
    )
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument("--min-score", type=float, default=1.8)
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
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    parser.add_argument("--include-window-summaries", action="store_true")
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    apply_execute_profile(args)
    if args.initial_cash <= 0:
        raise ValueError("--initial-cash must be greater than 0")
    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than 0")
    if args.candidate_pool_size is not None and args.candidate_pool_size <= 0:
        raise ValueError("--candidate-pool-size must be greater than 0")
    if args.hold_pool_size is not None and args.hold_pool_size <= 0:
        raise ValueError("--hold-pool-size must be greater than 0")
    if args.max_positions <= 0:
        raise ValueError("--max-positions must be greater than 0")
    if args.rebalance_every <= 0:
        raise ValueError("--rebalance-every must be greater than 0")
    if args.max_rebalance_sells is not None and args.max_rebalance_sells < 0:
        raise ValueError("--max-rebalance-sells must be non-negative")
    if args.max_rebalance_buys is not None and args.max_rebalance_buys < 0:
        raise ValueError("--max-rebalance-buys must be non-negative")
    if not 0 < args.max_position_pct <= 1:
        raise ValueError("--max-position-pct must be between 0 and 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than 0")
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

    window_df, report = run_walk_forward(args)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    windows_path = REPORT_DIR / f"{args.output_prefix}_windows.csv"
    summary_path = REPORT_DIR / f"{args.output_prefix}_summary.json"
    window_df.to_csv(windows_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    print(json.dumps(report["aggregate"], ensure_ascii=False, indent=2, default=str))
    print(f"Outputs written: {windows_path} / {summary_path}")


if __name__ == "__main__":
    main()
