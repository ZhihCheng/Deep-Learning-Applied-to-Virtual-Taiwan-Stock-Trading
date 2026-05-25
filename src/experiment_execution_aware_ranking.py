"""
Build execution-aware labels and test transparent reranking policies.

This script keeps the trained Stage 1/Stage 2 predictions fixed. It creates
decision-time execution labels, reranks each signal day with simple transparent
scores, and replays the V5.6.1 execution policy for each reranked signal frame.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from backtest_v5_two_stage import (  # noqa: E402
    BUY_FEE_RATE,
    REPORT_DIR,
    SELL_FEE_RATE,
    SELL_TAX_RATE,
    V5BacktestConfig,
    run_v5_backtest,
)


DECISION_FEATURES = [
    "score",
    "pred_next_low_return",
    "pred_next_high_return",
    "ret5",
    "ret20",
    "rel_ret20",
    "vol20",
    "range_pct",
    "vol_ratio_pct",
    "market_ret20",
    "market_breadth5",
]


@dataclass(frozen=True)
class ScorePolicy:
    """Transparent execution-aware reranking policy."""

    name: str
    weights: dict[str, float]
    description: str


POLICIES = [
    ScorePolicy(
        name="base_score",
        weights={"score": 1.0},
        description="Original ranker score rerank; should match the base ordering.",
    ),
    ScorePolicy(
        name="predicted_upside",
        weights={"score": 1.0, "pred_next_high_return": 0.6},
        description="Reward Stage 2 predicted upside while keeping ranker score dominant.",
    ),
    ScorePolicy(
        name="predicted_upside_tiny",
        weights={"score": 1.0, "pred_next_high_return": 0.15},
        description="Small Stage 2 upside tilt; a conservative score perturbation.",
    ),
    ScorePolicy(
        name="top5_probe",
        weights={
            "score": 1.0,
            "pred_next_high_return": 0.15,
            "ret5": -0.25,
            "ret20": -0.10,
            "vol20": -0.10,
            "range_pct": -0.15,
        },
        description="Feature-correlation probe based on original model Top-5 labels.",
    ),
    ScorePolicy(
        name="anti_overheat",
        weights={
            "score": 1.0,
            "pred_next_high_return": 0.10,
            "ret5": -0.35,
            "range_pct": -0.20,
            "vol20": -0.15,
        },
        description="Penalize short-term overheat and high-volatility fill risk.",
    ),
    ScorePolicy(
        name="low_range_tilt",
        weights={
            "score": 1.0,
            "range_pct": -0.25,
            "vol20": -0.20,
            "vol_ratio_pct": 0.10,
        },
        description="Keep ranker score but prefer lower range/volatility candidates.",
    ),
    ScorePolicy(
        name="continuation",
        weights={
            "score": 1.0,
            "pred_next_high_return": 0.45,
            "pred_next_low_return": 0.45,
            "rel_ret20": 0.25,
            "vol20": -0.15,
        },
        description="Favor candidates that may continue upward instead of pulling back.",
    ),
    ScorePolicy(
        name="momentum_quality",
        weights={
            "score": 1.0,
            "pred_next_high_return": 0.35,
            "ret20": 0.25,
            "rel_ret20": 0.35,
            "vol20": -0.25,
            "range_pct": -0.15,
        },
        description="Reward cross-sectional momentum and penalize volatile/rangy names.",
    ),
    ScorePolicy(
        name="low_adverse_fill",
        weights={
            "score": 1.0,
            "pred_next_low_return": 0.55,
            "vol20": -0.45,
            "range_pct": -0.25,
            "vol_ratio_pct": 0.15,
        },
        description="Penalize names likely to fill only after a deeper pullback.",
    ),
    ScorePolicy(
        name="balanced_exec",
        weights={
            "score": 1.0,
            "pred_next_high_return": 0.35,
            "pred_next_low_return": 0.35,
            "rel_ret20": 0.25,
            "vol20": -0.30,
            "range_pct": -0.20,
            "vol_ratio_pct": 0.15,
        },
        description="Balanced first-pass execution-aware score.",
    ),
]


def json_safe(value: Any) -> Any:
    """Convert pandas/numpy values into JSON-compatible values."""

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


def parse_policy_names(value: str) -> list[str]:
    """Parse a comma-separated policy list."""

    names = [item.strip() for item in value.split(",") if item.strip()]
    if not names:
        raise ValueError("--policies must contain at least one policy")
    available = {policy.name for policy in POLICIES}
    invalid = [name for name in names if name not in available]
    if invalid:
        raise ValueError(f"Invalid policy names: {invalid}; available={sorted(available)}")
    return names


def zscore_by_date(df: pd.DataFrame, column: str) -> pd.Series:
    """Return within-date z-scores, with degenerate groups mapped to zero."""

    values = pd.to_numeric(df[column], errors="coerce")
    grouped = values.groupby(df["date"])
    means = grouped.transform("mean")
    stds = grouped.transform("std").replace(0, np.nan)
    zscores = ((values - means) / stds).replace([np.inf, -np.inf], np.nan)
    return zscores.fillna(0.0).clip(-3.0, 3.0)


def ensure_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Validate that all required columns exist."""

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"signals CSV is missing required columns: {missing}")


def load_signal_frame(path: Path) -> pd.DataFrame:
    """Load and normalize the source signal frame."""

    df = pd.read_csv(path, low_memory=False)
    ensure_columns(
        df,
        [
            "date",
            "stock_code",
            "rank",
            "score",
            "close",
            "future_return",
            "true_next_low",
            "true_next_high",
            "true_next_close",
        ],
    )
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["stock_code"] = df["stock_code"].astype(str)
    df["model_rank"] = pd.to_numeric(df["rank"], errors="coerce")
    df["model_score"] = pd.to_numeric(df["score"], errors="coerce")
    return df.sort_values(["date", "model_rank"]).reset_index(drop=True)


def add_execution_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add execution-aware labels and diagnostics to every signal row."""

    result = df.copy()
    close = pd.to_numeric(result["close"], errors="coerce")
    true_low = pd.to_numeric(result["true_next_low"], errors="coerce")
    true_high = pd.to_numeric(result["true_next_high"], errors="coerce")
    true_close = pd.to_numeric(result["true_next_close"], errors="coerce")

    round_trip_cost = BUY_FEE_RATE + SELL_FEE_RATE + SELL_TAX_RATE
    result["close_limit_fillable"] = true_low <= close
    result["marketable_1pct_fillable"] = true_low <= close * 1.01
    result["marketable_2pct_fillable"] = true_low <= close * 1.02
    result["miss_gap_close_pct"] = (true_low - close) / close
    result["next_close_return_from_close_entry"] = true_close / close - 1.0
    result["next_high_return_from_close_entry"] = true_high / close - 1.0
    result["next_close_after_cost_if_filled"] = np.where(
        result["close_limit_fillable"],
        result["next_close_return_from_close_entry"] - round_trip_cost,
        np.nan,
    )
    result["close_limit_realizable_label"] = np.where(
        result["close_limit_fillable"],
        pd.to_numeric(result["future_return"], errors="coerce"),
        0.0,
    )
    result["marketable_1pct_realizable_label"] = np.where(
        result["marketable_1pct_fillable"],
        pd.to_numeric(result["future_return"], errors="coerce"),
        0.0,
    )
    result["missed_continuation_label"] = (
        ~result["marketable_1pct_fillable"]
    ) & (pd.to_numeric(result["future_return"], errors="coerce") > 0.02)
    result["adverse_fill_label"] = result["close_limit_fillable"] & (
        pd.to_numeric(result["future_return"], errors="coerce") < 0
    )
    return result


def add_score_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create normalized decision-time features used by transparent policies."""

    result = df.copy()
    for column in DECISION_FEATURES:
        if column not in result.columns:
            result[column] = 0.0
        result[f"z_{column}"] = zscore_by_date(result, column)
    return result


def apply_score_policy(df: pd.DataFrame, policy: ScorePolicy) -> pd.DataFrame:
    """Apply a transparent score policy and return a reranked signal frame."""

    result = df.copy()
    score = pd.Series(0.0, index=result.index)
    for feature, weight in policy.weights.items():
        column = f"z_{feature}"
        if column not in result.columns:
            raise ValueError(f"Missing normalized feature {column}")
        score = score + weight * pd.to_numeric(result[column], errors="coerce").fillna(0.0)
    result["execution_score_policy"] = policy.name
    result["execution_score"] = score
    result["execution_score_description"] = policy.description
    result = result.sort_values(
        ["date", "execution_score", "model_rank"],
        ascending=[True, False, True],
    )
    result["rank"] = result.groupby("date").cumcount() + 1
    return result.sort_values(["date", "rank"]).reset_index(drop=True)


def summarize_dataset(df: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Summarize labels by original model Top-K and fillability groups."""

    rows: list[dict[str, Any]] = []
    groups = {
        "all": pd.Series(True, index=df.index),
        f"model_top{top_k}": pd.to_numeric(df["model_rank"], errors="coerce") <= top_k,
        "close_limit_fillable": df["close_limit_fillable"].astype(bool),
        "marketable_1pct_fillable": df["marketable_1pct_fillable"].astype(bool),
        "missed_continuation": df["missed_continuation_label"].astype(bool),
        "adverse_fill": df["adverse_fill_label"].astype(bool),
    }
    numeric_cols = [
        "future_return",
        "close_limit_realizable_label",
        "marketable_1pct_realizable_label",
        "miss_gap_close_pct",
        "score",
        "pred_next_high_return",
        "pred_next_low_return",
        "ret20",
        "rel_ret20",
        "vol20",
        "range_pct",
        "vol_ratio_pct",
    ]
    for group_name, mask in groups.items():
        subset = df[mask].copy()
        row: dict[str, Any] = {"group": group_name, "rows": int(len(subset))}
        if subset.empty:
            rows.append(row)
            continue
        row["days"] = int(subset["date"].nunique())
        for column in numeric_cols:
            if column not in subset.columns:
                continue
            values = pd.to_numeric(subset[column], errors="coerce")
            if values.notna().any():
                row[f"mean_{column}"] = float(values.mean())
        row["future_return_win_rate"] = float(
            (pd.to_numeric(subset["future_return"], errors="coerce") > 0).mean()
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_config(args: argparse.Namespace) -> V5BacktestConfig:
    """Build the V5.6.1 candidate config used for all rerank policies."""

    return V5BacktestConfig(
        split=args.split,
        initial_cash=args.initial_cash,
        top_k=args.top_k,
        candidate_pool_size=args.candidate_pool_size,
        max_positions=args.max_positions,
        rebalance_every=args.rebalance_every,
        max_position_pct=args.max_position_pct,
        min_score=args.min_score,
        buy_limit_offset_pct=args.buy_limit_offset_pct,
        sell_limit_offset_pct=args.sell_limit_offset_pct,
        entry_price_mode=args.entry_price_mode,
        exit_price_mode=args.exit_price_mode,
        exit_market_on_drop=args.exit_market_on_drop,
        hybrid_entry_max_rank=args.hybrid_entry_max_rank,
        hybrid_entry_min_score=args.hybrid_entry_min_score,
        hybrid_entry_min_market_breadth5=None,
        hybrid_entry_min_market_ret20=None,
        marketable_entry_offset_pct=args.marketable_entry_offset_pct,
        marketable_entry_max_rank=args.marketable_entry_max_rank,
        marketable_entry_min_score=args.marketable_entry_min_score,
        marketable_entry_max_vol20=None,
        marketable_entry_max_range_pct=None,
        marketable_entry_min_volume_percentile=None,
        marketable_entry_min_market_breadth5=None,
        marketable_entry_min_market_ret20=args.marketable_entry_min_market_ret20,
        min_expected_edge_pct=args.min_expected_edge_pct,
        min_predicted_range_pct=args.min_predicted_range_pct,
        min_vol_ma20=args.min_vol_ma20,
        min_volume_percentile=args.min_volume_percentile,
        max_entry_vol20=args.max_entry_vol20,
        min_market_breadth5=args.min_market_breadth5,
        min_market_ret20=args.min_market_ret20,
        exclude_zero_volume=args.exclude_zero_volume,
        exclude_stale_close=args.exclude_stale_close,
        stop_loss_pct=args.stop_loss_pct,
        take_profit_pct=args.take_profit_pct,
        max_holding_days=args.max_holding_days,
    )


def write_backtest_outputs(
    prefix: Path,
    signals: pd.DataFrame,
    equity: pd.DataFrame,
    orders: pd.DataFrame,
    trades: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    """Write one policy's reranked signals and backtest outputs."""

    signals.to_csv(prefix.with_name(f"{prefix.name}_signals.csv"), index=False, encoding="utf-8-sig")
    equity.to_csv(prefix.with_name(f"{prefix.name}_equity_curve.csv"), index=False, encoding="utf-8-sig")
    orders.to_csv(prefix.with_name(f"{prefix.name}_orders.csv"), index=False, encoding="utf-8-sig")
    trades.to_csv(prefix.with_name(f"{prefix.name}_trades.csv"), index=False, encoding="utf-8-sig")
    prefix.with_name(f"{prefix.name}_summary.json").write_text(
        json.dumps(json_safe(summary), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_experiment(args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run dataset construction plus transparent reranking backtests."""

    signals = load_signal_frame(args.signals_csv)
    dataset = add_score_features(add_execution_labels(signals))
    dataset_summary = summarize_dataset(dataset, args.top_k)
    policy_names = parse_policy_names(args.policies)
    policies = [policy for policy in POLICIES if policy.name in set(policy_names)]
    config = build_config(args)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    dataset_path = args.output_prefix.with_name(f"{args.output_prefix.name}_dataset.csv")
    dataset_summary_path = args.output_prefix.with_name(
        f"{args.output_prefix.name}_dataset_summary.csv"
    )
    dataset.to_csv(dataset_path, index=False, encoding="utf-8-sig")
    dataset_summary.to_csv(dataset_summary_path, index=False, encoding="utf-8-sig")

    rows: list[dict[str, Any]] = []
    policy_reports: dict[str, Any] = {}
    for policy in policies:
        reranked = apply_score_policy(dataset, policy)
        equity, orders, trades, summary = run_v5_backtest(reranked, config)
        policy_prefix = args.output_prefix.with_name(
            f"{args.output_prefix.name}_{policy.name}"
        )
        write_backtest_outputs(policy_prefix, reranked, equity, orders, trades, summary)
        strategy = summary["strategy"]
        signal_summary = summary["signal_summary"]
        fill_summary = summary["limit_order_summary"]
        row = {
            "policy": policy.name,
            "description": policy.description,
            "weights": policy.weights,
            "total_return": strategy["total_return"],
            "annual_return": strategy["annual_return"],
            "max_drawdown": strategy["max_drawdown"],
            "sharpe_ratio": strategy["sharpe_ratio"],
            "trade_count": strategy["trade_count"],
            "closed_trade_count": strategy["closed_trade_count"],
            "win_rate": strategy["win_rate"],
            "buy_orders": fill_summary["buy_orders"],
            "buy_fill_rate": fill_summary["buy_fill_rate"],
            "sell_orders": fill_summary["sell_orders"],
            "sell_fill_rate": fill_summary["sell_fill_rate"],
            "market_sell_orders": fill_summary.get("market_sell_orders", 0),
            "daily_topk_future_return": signal_summary["daily_topk_future_return"],
            "daily_topk_excess_future_return": signal_summary[
                "daily_topk_excess_future_return"
            ],
            "daily_topk_excess_win_rate": signal_summary[
                "daily_topk_excess_win_rate"
            ],
        }
        rows.append(row)
        policy_reports[policy.name] = summary

    results = pd.DataFrame(rows).sort_values(
        ["total_return", "max_drawdown"],
        ascending=[False, False],
    )
    report = {
        "report": "execution_aware_ranking_experiment",
        "signals_csv": str(args.signals_csv),
        "dataset_path": str(dataset_path),
        "dataset_summary_path": str(dataset_summary_path),
        "config": json_safe(config.__dict__),
        "policies": [json_safe(policy.__dict__) for policy in policies],
        "results": json_safe(results.to_dict(orient="records")),
    }
    results.to_csv(
        args.output_prefix.with_name(f"{args.output_prefix.name}_policy_results.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    args.output_prefix.with_name(f"{args.output_prefix.name}_summary.json").write_text(
        json.dumps(json_safe(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return results, report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="Run transparent execution-aware reranking experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--signals-csv",
        type=Path,
        default=REPORT_DIR / "backtest_v5_two_stage_test_v56_rankrisk_nogate_signals.csv",
    )
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--initial-cash", type=float, default=10_000_000)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-pool-size", type=int, default=None)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument("--min-score", type=float, default=-999.0)
    parser.add_argument("--buy-limit-offset-pct", type=float, default=0.0)
    parser.add_argument("--sell-limit-offset-pct", type=float, default=0.0)
    parser.add_argument("--entry-price-mode", default="close_limit")
    parser.add_argument("--exit-price-mode", default="predicted_high")
    parser.add_argument("--exit-market-on-drop", action="store_true", default=True)
    parser.add_argument("--hybrid-entry-max-rank", type=int, default=2)
    parser.add_argument("--hybrid-entry-min-score", type=float, default=None)
    parser.add_argument("--marketable-entry-offset-pct", type=float, default=0.01)
    parser.add_argument("--marketable-entry-max-rank", type=int, default=0)
    parser.add_argument("--marketable-entry-min-score", type=float, default=0.8)
    parser.add_argument("--marketable-entry-min-market-ret20", type=float, default=0.0)
    parser.add_argument("--min-expected-edge-pct", type=float, default=0.0)
    parser.add_argument("--min-predicted-range-pct", type=float, default=0.0)
    parser.add_argument("--min-vol-ma20", type=float, default=0.0)
    parser.add_argument("--min-volume-percentile", type=float, default=0.3)
    parser.add_argument("--max-entry-vol20", type=float, default=0.035)
    parser.add_argument("--min-market-breadth5", type=float, default=None)
    parser.add_argument("--min-market-ret20", type=float, default=None)
    parser.add_argument("--exclude-zero-volume", action="store_true")
    parser.add_argument("--exclude-stale-close", action="store_true")
    parser.add_argument("--stop-loss-pct", type=float, default=None)
    parser.add_argument("--take-profit-pct", type=float, default=0.02)
    parser.add_argument("--max-holding-days", type=int, default=None)
    parser.add_argument(
        "--policies",
        default=",".join(policy.name for policy in POLICIES),
        help="Comma-separated transparent rerank policies.",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=REPORT_DIR / "v5_execution_aware_ranking_v561",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than 0")
    if args.candidate_pool_size is not None and args.candidate_pool_size <= 0:
        raise ValueError("--candidate-pool-size must be greater than 0")
    if args.max_positions <= 0:
        raise ValueError("--max-positions must be greater than 0")
    if args.rebalance_every <= 0:
        raise ValueError("--rebalance-every must be greater than 0")
    if not 0 < args.max_position_pct <= 1:
        raise ValueError("--max-position-pct must be between 0 and 1")
    if not 0 <= args.min_volume_percentile <= 1:
        raise ValueError("--min-volume-percentile must be between 0 and 1")
    if args.max_entry_vol20 is not None and args.max_entry_vol20 <= 0:
        raise ValueError("--max-entry-vol20 must be greater than 0")
    if args.take_profit_pct is not None and args.take_profit_pct <= 0:
        raise ValueError("--take-profit-pct must be greater than 0")
    results, _ = run_experiment(args)
    print(results.to_string(index=False))
    print("Execution-aware ranking experiment written.")


if __name__ == "__main__":
    main()
