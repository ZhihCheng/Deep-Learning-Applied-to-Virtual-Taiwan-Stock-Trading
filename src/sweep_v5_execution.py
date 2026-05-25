"""
Sweep V5.6.1 execution policies on a fixed two-stage signal frame.

This utility keeps the ranker and Stage 2 predictions fixed, then tests entry
and exit price policies. It is meant to identify whether execution rules can
preserve the V5.6 Stage 1 alpha before changing model architecture.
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
    ENTRY_PRICE_MODES,
    EXIT_PRICE_MODES,
    REPORT_DIR,
    V5BacktestConfig,
    run_v5_backtest,
)
from sweep_v5_thresholds import load_or_build_signal_frame  # noqa: E402


def parse_floats(value: str) -> list[float]:
    """Parse comma-separated floats."""

    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one numeric value")
    return values


def parse_ints(value: str) -> list[int]:
    """Parse comma-separated integers."""

    values = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one integer value")
    return values


def parse_optional_floats(value: str) -> list[float | None]:
    """Parse comma-separated floats with none/null support."""

    values: list[float | None] = []
    for item in value.split(","):
        normalized = item.strip().lower()
        if not normalized:
            continue
        if normalized in {"none", "null", "off"}:
            values.append(None)
        else:
            values.append(float(normalized))
    if not values:
        raise ValueError("Expected at least one numeric or none value")
    return values


def parse_optional_ints(value: str) -> list[int | None]:
    """Parse comma-separated integers with none/null support."""

    values: list[int | None] = []
    for item in value.split(","):
        normalized = item.strip().lower()
        if not normalized:
            continue
        if normalized in {"none", "null", "off"}:
            values.append(None)
        else:
            values.append(int(normalized))
    if not values:
        raise ValueError("Expected at least one integer or none value")
    return values


def parse_modes(value: str, allowed: tuple[str, ...], label: str) -> list[str]:
    """Parse and validate comma-separated mode values."""

    modes = [item.strip() for item in value.split(",") if item.strip()]
    if not modes:
        raise ValueError(f"--{label} must contain at least one mode")
    invalid = [mode for mode in modes if mode not in allowed]
    if invalid:
        raise ValueError(f"Invalid {label}: {invalid}; allowed={allowed}")
    return modes


def parse_bools(value: str) -> list[bool]:
    """Parse comma-separated booleans."""

    result: list[bool] = []
    for item in value.split(","):
        normalized = item.strip().lower()
        if not normalized:
            continue
        if normalized in {"1", "true", "yes", "y"}:
            result.append(True)
        elif normalized in {"0", "false", "no", "n"}:
            result.append(False)
        else:
            raise ValueError(f"Invalid boolean value: {item}")
    if not result:
        raise ValueError("Expected at least one boolean value")
    return result


def rounded_optional(value: float | None) -> float | None:
    """Round optional floats for stable sweep de-duplication."""

    return None if value is None else round(value, 8)


def parse_optional_date(value: str | None, arg_name: str) -> pd.Timestamp | None:
    """Parse an optional CLI date argument."""

    if value is None:
        return None
    try:
        return pd.Timestamp(value)
    except ValueError as exc:
        raise ValueError(f"{arg_name} must be a valid date, got {value!r}") from exc


def json_safe(value: Any) -> Any:
    """Convert pandas/numpy scalar values into strict JSON-compatible values."""

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    if value is None:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float):
        return None if np.isnan(value) else value
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    return value


def filter_signal_dates(
    signal_df: pd.DataFrame,
    *,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> pd.DataFrame:
    """Filter signal rows by inclusive signal date."""

    filtered = signal_df.copy()
    filtered["date"] = pd.to_datetime(filtered["date"])
    if start_date is not None:
        filtered = filtered[filtered["date"] >= start_date]
    if end_date is not None:
        filtered = filtered[filtered["date"] <= end_date]
    return filtered.reset_index(drop=True)


def iter_policy_grid(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Build execution policy combinations without duplicate market exits."""

    buy_offsets = parse_floats(args.buy_offsets)
    sell_offsets = parse_floats(args.sell_offsets)
    entry_modes = parse_modes(args.entry_price_modes, ENTRY_PRICE_MODES, "entry-price-modes")
    exit_modes = parse_modes(args.exit_price_modes, EXIT_PRICE_MODES, "exit-price-modes")
    exit_market_on_drop_values = parse_bools(args.exit_market_on_drop_values)
    min_volume_percentile_values = (
        parse_floats(args.min_volume_percentile_values)
        if args.min_volume_percentile_values is not None
        else [args.min_volume_percentile]
    )
    max_entry_vol20_values = (
        parse_optional_floats(args.max_entry_vol20_values)
        if args.max_entry_vol20_values is not None
        else [args.max_entry_vol20]
    )
    stop_loss_pcts = parse_optional_floats(args.stop_loss_pcts)
    take_profit_pcts = parse_optional_floats(args.take_profit_pcts)
    max_holding_days_values = parse_optional_ints(args.max_holding_days_values)
    marketable_entry_offsets = parse_optional_floats(args.marketable_entry_offset_pcts)
    marketable_entry_max_rank_values = parse_ints(args.marketable_entry_max_rank_values)
    marketable_entry_min_scores = parse_optional_floats(args.marketable_entry_min_scores)

    marketable_policies: list[dict[str, Any]] = []
    marketable_seen: set[tuple[Any, ...]] = set()
    for marketable_entry_offset_pct in marketable_entry_offsets:
        for marketable_entry_max_rank in marketable_entry_max_rank_values:
            for marketable_entry_min_score in marketable_entry_min_scores:
                if marketable_entry_offset_pct is None:
                    marketable_entry_max_rank = 0
                    marketable_entry_min_score = None
                elif (
                    marketable_entry_max_rank <= 0
                    and marketable_entry_min_score is None
                ):
                    continue
                key = (
                    rounded_optional(marketable_entry_offset_pct),
                    marketable_entry_max_rank,
                    rounded_optional(marketable_entry_min_score),
                )
                if key in marketable_seen:
                    continue
                marketable_seen.add(key)
                marketable_policies.append(
                    {
                        "marketable_entry_offset_pct": marketable_entry_offset_pct,
                        "marketable_entry_max_rank": marketable_entry_max_rank,
                        "marketable_entry_min_score": marketable_entry_min_score,
                        "marketable_entry_max_vol20": args.marketable_entry_max_vol20,
                        "marketable_entry_max_range_pct": (
                            args.marketable_entry_max_range_pct
                        ),
                        "marketable_entry_min_volume_percentile": (
                            args.marketable_entry_min_volume_percentile
                        ),
                        "marketable_entry_min_market_breadth5": (
                            args.marketable_entry_min_market_breadth5
                        ),
                        "marketable_entry_min_market_ret20": (
                            args.marketable_entry_min_market_ret20
                        ),
                    }
                )
    if not marketable_policies:
        raise ValueError(
            "No valid marketable-entry policies remain; enabled offsets require "
            "a max rank or min score condition"
        )

    rows: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for entry_mode in entry_modes:
        for exit_mode in exit_modes:
            effective_sell_offsets = [0.0] if exit_mode == "market_on_exit" else sell_offsets
            effective_drop_values = [False] if exit_mode == "market_on_exit" else exit_market_on_drop_values
            for buy_offset in buy_offsets:
                for sell_offset in effective_sell_offsets:
                    for exit_market_on_drop in effective_drop_values:
                        for min_volume_percentile in min_volume_percentile_values:
                            for max_entry_vol20 in max_entry_vol20_values:
                                for stop_loss_pct in stop_loss_pcts:
                                    for take_profit_pct in take_profit_pcts:
                                        for max_holding_days in max_holding_days_values:
                                            for marketable_policy in marketable_policies:
                                                marketable_entry_offset_pct = (
                                                    marketable_policy[
                                                        "marketable_entry_offset_pct"
                                                    ]
                                                )
                                                if (
                                                    marketable_entry_offset_pct is not None
                                                    and marketable_entry_offset_pct < buy_offset
                                                ):
                                                    continue
                                                key = (
                                                    entry_mode,
                                                    exit_mode,
                                                    round(buy_offset, 8),
                                                    round(sell_offset, 8),
                                                    exit_market_on_drop,
                                                    round(min_volume_percentile, 8),
                                                    rounded_optional(max_entry_vol20),
                                                    rounded_optional(stop_loss_pct),
                                                    rounded_optional(take_profit_pct),
                                                    max_holding_days,
                                                    rounded_optional(
                                                        marketable_entry_offset_pct
                                                    ),
                                                    marketable_policy[
                                                        "marketable_entry_max_rank"
                                                    ],
                                                    rounded_optional(
                                                        marketable_policy[
                                                            "marketable_entry_min_score"
                                                        ]
                                                    ),
                                                )
                                                if key in seen:
                                                    continue
                                                seen.add(key)
                                                rows.append(
                                                    {
                                                        "entry_price_mode": entry_mode,
                                                        "exit_price_mode": exit_mode,
                                                        "buy_limit_offset_pct": buy_offset,
                                                        "sell_limit_offset_pct": sell_offset,
                                                        "exit_market_on_drop": exit_market_on_drop,
                                                        "min_volume_percentile": min_volume_percentile,
                                                        "max_entry_vol20": max_entry_vol20,
                                                        "stop_loss_pct": stop_loss_pct,
                                                        "take_profit_pct": take_profit_pct,
                                                        "max_holding_days": max_holding_days,
                                                        **marketable_policy,
                                                    }
                                                )
    return rows


def run_sweep(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the execution sweep."""

    start_date = parse_optional_date(args.start_date, "--start-date")
    end_date = parse_optional_date(args.end_date, "--end-date")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("--start-date must be on or before --end-date")

    signal_df, metadata = load_or_build_signal_frame(args)
    raw_signal_rows = int(len(signal_df))
    raw_signal_days = int(signal_df["date"].nunique())
    signal_df = filter_signal_dates(
        signal_df,
        start_date=start_date,
        end_date=end_date,
    )
    if signal_df.empty:
        raise ValueError("No signal rows remain after applying the date filter")
    policies = iter_policy_grid(args)
    rows: list[dict[str, Any]] = []

    for policy in policies:
        config = V5BacktestConfig(
            split=args.split,
            initial_cash=args.initial_cash,
            top_k=args.top_k,
            candidate_pool_size=args.candidate_pool_size,
            max_positions=args.max_positions,
            rebalance_every=args.rebalance_every,
            max_position_pct=args.max_position_pct,
            min_score=args.min_score,
            buy_limit_offset_pct=policy["buy_limit_offset_pct"],
            sell_limit_offset_pct=policy["sell_limit_offset_pct"],
            entry_price_mode=policy["entry_price_mode"],
            exit_price_mode=policy["exit_price_mode"],
            exit_market_on_drop=policy["exit_market_on_drop"],
            hybrid_entry_max_rank=args.hybrid_entry_max_rank,
            hybrid_entry_min_score=args.hybrid_entry_min_score,
            hybrid_entry_min_market_breadth5=args.hybrid_entry_min_market_breadth5,
            hybrid_entry_min_market_ret20=args.hybrid_entry_min_market_ret20,
            marketable_entry_offset_pct=policy["marketable_entry_offset_pct"],
            marketable_entry_max_rank=policy["marketable_entry_max_rank"],
            marketable_entry_min_score=policy["marketable_entry_min_score"],
            marketable_entry_max_vol20=policy["marketable_entry_max_vol20"],
            marketable_entry_max_range_pct=policy["marketable_entry_max_range_pct"],
            marketable_entry_min_volume_percentile=(
                policy["marketable_entry_min_volume_percentile"]
            ),
            marketable_entry_min_market_breadth5=(
                policy["marketable_entry_min_market_breadth5"]
            ),
            marketable_entry_min_market_ret20=(
                policy["marketable_entry_min_market_ret20"]
            ),
            min_expected_edge_pct=args.min_expected_edge_pct,
            min_predicted_range_pct=args.min_predicted_range_pct,
            min_vol_ma20=args.min_vol_ma20,
            min_volume_percentile=policy["min_volume_percentile"],
            max_entry_vol20=policy["max_entry_vol20"],
            min_market_breadth5=args.min_market_breadth5,
            min_market_ret20=args.min_market_ret20,
            exclude_zero_volume=args.exclude_zero_volume,
            exclude_stale_close=args.exclude_stale_close,
            stop_loss_pct=policy["stop_loss_pct"],
            take_profit_pct=policy["take_profit_pct"],
            max_holding_days=policy["max_holding_days"],
        )
        _, orders, _, summary = run_v5_backtest(signal_df, config)
        rows.append(
            {
                **policy,
                "total_return": summary["strategy"]["total_return"],
                "annual_return": summary["strategy"]["annual_return"],
                "max_drawdown": summary["strategy"]["max_drawdown"],
                "sharpe_ratio": summary["strategy"]["sharpe_ratio"],
                "trade_count": summary["strategy"]["trade_count"],
                "closed_trade_count": summary["strategy"]["closed_trade_count"],
                "win_rate": summary["strategy"]["win_rate"],
                "buy_orders": summary["limit_order_summary"]["buy_orders"],
                "buy_fill_rate": summary["limit_order_summary"]["buy_fill_rate"],
                "sell_orders": summary["limit_order_summary"]["sell_orders"],
                "sell_fill_rate": summary["limit_order_summary"]["sell_fill_rate"],
                "market_sell_orders": summary["limit_order_summary"].get(
                    "market_sell_orders",
                    0,
                ),
                "gate_passed_rows": summary["trade_gate_summary"]["passed_rows"],
                "gate_rejected_rows": summary["trade_gate_summary"]["rejected_rows"],
                "order_count": int(len(orders)),
            }
        )

    sweep_df = pd.DataFrame(rows)
    tradeable = sweep_df[sweep_df["trade_count"] >= args.min_trades_for_best]
    sort_cols = ["total_return", "max_drawdown", "trade_count"]
    best_tradeable = (
        tradeable.sort_values(sort_cols, ascending=[False, False, False])
        .head(1)
        .to_dict(orient="records")
    )
    best_any = (
        sweep_df.sort_values(sort_cols, ascending=[False, False, False])
        .head(1)
        .to_dict(orient="records")
    )
    report = {
        "report": "v5_execution_sweep",
        "metadata": metadata,
        "date_filter": {
            "start_date": None if start_date is None else start_date.date().isoformat(),
            "end_date": None if end_date is None else end_date.date().isoformat(),
            "raw_signal_rows": raw_signal_rows,
            "raw_signal_days": raw_signal_days,
            "filtered_signal_rows": int(len(signal_df)),
            "filtered_signal_days": int(signal_df["date"].nunique()),
        },
        "policy_count": len(policies),
        "min_trades_for_best": args.min_trades_for_best,
        "base_strategy_config": {
            "split": args.split,
            "top_k": args.top_k,
            "candidate_pool_size": args.candidate_pool_size,
            "max_positions": args.max_positions,
            "rebalance_every": args.rebalance_every,
            "max_position_pct": args.max_position_pct,
            "min_score": args.min_score,
            "min_expected_edge_pct": args.min_expected_edge_pct,
            "min_predicted_range_pct": args.min_predicted_range_pct,
            "min_vol_ma20": args.min_vol_ma20,
            "min_volume_percentile": args.min_volume_percentile,
            "max_entry_vol20": args.max_entry_vol20,
            "min_volume_percentile_values": args.min_volume_percentile_values,
            "max_entry_vol20_values": args.max_entry_vol20_values,
            "min_market_breadth5": args.min_market_breadth5,
            "min_market_ret20": args.min_market_ret20,
            "exclude_zero_volume": args.exclude_zero_volume,
            "exclude_stale_close": args.exclude_stale_close,
            "hybrid_entry_max_rank": args.hybrid_entry_max_rank,
            "hybrid_entry_min_score": args.hybrid_entry_min_score,
            "hybrid_entry_min_market_breadth5": args.hybrid_entry_min_market_breadth5,
            "hybrid_entry_min_market_ret20": args.hybrid_entry_min_market_ret20,
            "marketable_entry_offset_pcts": args.marketable_entry_offset_pcts,
            "marketable_entry_max_rank_values": (
                args.marketable_entry_max_rank_values
            ),
            "marketable_entry_min_scores": args.marketable_entry_min_scores,
            "marketable_entry_max_vol20": args.marketable_entry_max_vol20,
            "marketable_entry_max_range_pct": args.marketable_entry_max_range_pct,
            "marketable_entry_min_volume_percentile": (
                args.marketable_entry_min_volume_percentile
            ),
            "marketable_entry_min_market_breadth5": (
                args.marketable_entry_min_market_breadth5
            ),
            "marketable_entry_min_market_ret20": args.marketable_entry_min_market_ret20,
            "stop_loss_pcts": args.stop_loss_pcts,
            "take_profit_pcts": args.take_profit_pcts,
            "max_holding_days_values": args.max_holding_days_values,
        },
        "best_with_min_trades": best_tradeable[0] if best_tradeable else None,
        "best_any": best_any[0] if best_any else None,
        "rows": sweep_df.replace({np.nan: None}).to_dict(orient="records"),
    }
    return sweep_df, report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="Sweep V5 execution price policies",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--signals-csv", type=Path, default=None)
    parser.add_argument("--ranker-model-path", type=Path)
    parser.add_argument("--price-model-path", type=Path)
    parser.add_argument("--processed-dir", type=Path)
    parser.add_argument("--price-processed-dir", type=Path)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--buy-offsets", default="0,0.01,0.02,0.03,0.05")
    parser.add_argument("--sell-offsets", default="0,-0.01,-0.02,-0.03")
    parser.add_argument("--entry-price-modes", default="predicted_low")
    parser.add_argument("--exit-price-modes", default="predicted_high,close_limit,market_on_exit")
    parser.add_argument("--exit-market-on-drop-values", default="false,true")
    parser.add_argument("--min-trades-for-best", type=int, default=10)
    parser.add_argument("--initial-cash", type=float, default=10_000_000)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-pool-size", type=int, default=None)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument("--min-score", type=float, default=-999.0)
    parser.add_argument("--hybrid-entry-max-rank", type=int, default=2)
    parser.add_argument("--hybrid-entry-min-score", type=float, default=None)
    parser.add_argument("--hybrid-entry-min-market-breadth5", type=float, default=None)
    parser.add_argument("--hybrid-entry-min-market-ret20", type=float, default=None)
    parser.add_argument(
        "--marketable-entry-offset-pcts",
        default="none",
        help="Comma-separated conditional BUY offsets; supports none.",
    )
    parser.add_argument(
        "--marketable-entry-max-rank-values",
        default="0",
        help="Comma-separated rank ceilings that enable conditional marketable entry.",
    )
    parser.add_argument(
        "--marketable-entry-min-scores",
        default="none",
        help="Comma-separated score floors that enable conditional marketable entry; supports none.",
    )
    parser.add_argument("--marketable-entry-max-vol20", type=float, default=None)
    parser.add_argument("--marketable-entry-max-range-pct", type=float, default=None)
    parser.add_argument(
        "--marketable-entry-min-volume-percentile",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--marketable-entry-min-market-breadth5",
        type=float,
        default=None,
    )
    parser.add_argument("--marketable-entry-min-market-ret20", type=float, default=None)
    parser.add_argument("--min-expected-edge-pct", type=float, default=0.0)
    parser.add_argument("--min-predicted-range-pct", type=float, default=0.0)
    parser.add_argument("--min-vol-ma20", type=float, default=0.0)
    parser.add_argument("--min-volume-percentile", type=float, default=0.0)
    parser.add_argument("--max-entry-vol20", type=float, default=None)
    parser.add_argument(
        "--min-volume-percentile-values",
        default=None,
        help="Optional comma-separated sweep values overriding --min-volume-percentile.",
    )
    parser.add_argument(
        "--max-entry-vol20-values",
        default=None,
        help="Optional comma-separated sweep values overriding --max-entry-vol20; supports none.",
    )
    parser.add_argument("--min-market-breadth5", type=float, default=None)
    parser.add_argument("--min-market-ret20", type=float, default=None)
    parser.add_argument("--exclude-zero-volume", action="store_true")
    parser.add_argument("--exclude-stale-close", action="store_true")
    parser.add_argument("--stop-loss-pcts", default="none")
    parser.add_argument("--take-profit-pcts", default="none")
    parser.add_argument("--max-holding-days-values", default="none")
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--target-clip", type=float, default=None)
    parser.add_argument("--limit-stocks", type=int, default=0)
    parser.add_argument("--stage2-calibration-split", choices=["train", "val", "test"], default=None)
    parser.add_argument("--stage2-low-bias-pct", type=float, default=None)
    parser.add_argument("--stage2-high-bias-pct", type=float, default=None)
    parser.add_argument("--stage2-calibration-strength", type=float, default=1.0)
    parser.add_argument("--output-prefix", default="v5_execution_sweep")
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.signals_csv is None:
        missing = [
            name
            for name in (
                "ranker_model_path",
                "price_model_path",
                "processed_dir",
                "price_processed_dir",
            )
            if getattr(args, name) is None
        ]
        if missing:
            raise ValueError(
                "When --signals-csv is not provided, model/data paths are required: "
                + ", ".join(missing)
            )
    if args.initial_cash <= 0:
        raise ValueError("--initial-cash must be greater than 0")
    if args.top_k <= 0 or args.max_positions <= 0:
        raise ValueError("--top-k and --max-positions must be greater than 0")
    if args.candidate_pool_size is not None and args.candidate_pool_size <= 0:
        raise ValueError("--candidate-pool-size must be greater than 0")
    if args.rebalance_every <= 0:
        raise ValueError("--rebalance-every must be greater than 0")
    if args.min_trades_for_best < 0:
        raise ValueError("--min-trades-for-best must be non-negative")
    if args.hybrid_entry_max_rank < 0:
        raise ValueError("--hybrid-entry-max-rank must be non-negative")
    for value in parse_optional_floats(args.marketable_entry_offset_pcts):
        if value is not None and value < 0:
            raise ValueError("--marketable-entry-offset-pcts must be non-negative")
    for value in parse_ints(args.marketable_entry_max_rank_values):
        if value < 0:
            raise ValueError("--marketable-entry-max-rank-values must be non-negative")
    if (
        args.marketable_entry_max_vol20 is not None
        and args.marketable_entry_max_vol20 <= 0
    ):
        raise ValueError("--marketable-entry-max-vol20 must be greater than 0")
    if (
        args.marketable_entry_max_range_pct is not None
        and not 0 <= args.marketable_entry_max_range_pct <= 1
    ):
        raise ValueError("--marketable-entry-max-range-pct must be between 0 and 1")
    if (
        args.marketable_entry_min_volume_percentile is not None
        and not 0 <= args.marketable_entry_min_volume_percentile <= 1
    ):
        raise ValueError(
            "--marketable-entry-min-volume-percentile must be between 0 and 1"
        )
    if (
        args.marketable_entry_min_market_breadth5 is not None
        and not 0 <= args.marketable_entry_min_market_breadth5 <= 1
    ):
        raise ValueError("--marketable-entry-min-market-breadth5 must be between 0 and 1")
    if not 0 <= args.min_volume_percentile <= 1:
        raise ValueError("--min-volume-percentile must be between 0 and 1")
    if args.max_entry_vol20 is not None and args.max_entry_vol20 <= 0:
        raise ValueError("--max-entry-vol20 must be greater than 0")
    if args.min_volume_percentile_values is not None:
        for value in parse_floats(args.min_volume_percentile_values):
            if not 0 <= value <= 1:
                raise ValueError(
                    "--min-volume-percentile-values must be between 0 and 1"
                )
    if args.max_entry_vol20_values is not None:
        for value in parse_optional_floats(args.max_entry_vol20_values):
            if value is not None and value <= 0:
                raise ValueError("--max-entry-vol20-values must be greater than 0")
    for stop_loss_pct in parse_optional_floats(args.stop_loss_pcts):
        if stop_loss_pct is not None and stop_loss_pct <= 0:
            raise ValueError("--stop-loss-pcts values must be greater than 0")
    for take_profit_pct in parse_optional_floats(args.take_profit_pcts):
        if take_profit_pct is not None and take_profit_pct <= 0:
            raise ValueError("--take-profit-pcts values must be greater than 0")
    for max_holding_days in parse_optional_ints(args.max_holding_days_values):
        if max_holding_days is not None and max_holding_days <= 0:
            raise ValueError("--max-holding-days-values must be greater than 0")

    sweep_df, report = run_sweep(args)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / f"{args.output_prefix}.csv"
    summary_path = REPORT_DIR / f"{args.output_prefix}_summary.json"
    sweep_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(
        json.dumps(json_safe(report), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(sweep_df.sort_values("total_return", ascending=False).head(20).to_string(index=False))
    print(f"Outputs written: {csv_path} / {summary_path}")


if __name__ == "__main__":
    main()
