"""
Diagnose V5 execution quality from two-stage backtest outputs.

This script focuses on the gap between a strong Stage 1 Top-K signal and weak
realized limit-order PnL. It compares filled and unfilled orders, Stage 2
prediction error, exit reasons, and simple buy/sell offset what-if surfaces.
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
    REPORT_DIR,
    V5BacktestConfig,
    _limit_from_prediction,
    _trade_gate_reasons,
)


DEFAULT_BUY_OFFSETS = "-0.01,0,0.005,0.01,0.015,0.02,0.03,0.05"
DEFAULT_SELL_OFFSETS = "-0.05,-0.03,-0.02,-0.01,0,0.01"


def _parse_floats(value: str) -> list[float]:
    """Parse comma-separated floats."""

    values = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("Expected at least one numeric value")
    return values


def _resolve_prefix(value: Path) -> Path:
    """Resolve an output prefix, defaulting bare names to reports/."""

    if value.is_absolute():
        return value
    if value.parent == Path("."):
        return REPORT_DIR / value
    return ROOT_DIR / value


def _to_bool(series: pd.Series) -> pd.Series:
    """Normalize common CSV boolean representations."""

    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Coerce selected columns to numeric when present."""

    for column in columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def _parse_optional_date(value: str | None, arg_name: str) -> pd.Timestamp | None:
    """Parse an optional CLI date argument."""

    if value is None:
        return None
    try:
        return pd.Timestamp(value)
    except ValueError as exc:
        raise ValueError(f"{arg_name} must be a valid date, got {value!r}") from exc


def _filter_by_date(
    df: pd.DataFrame,
    *,
    column: str,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> pd.DataFrame:
    """Filter a dataframe by an inclusive date range when requested."""

    if start_date is None and end_date is None:
        return df
    if column not in df.columns:
        return df

    filtered = df.copy()
    filtered[column] = pd.to_datetime(filtered[column], errors="coerce")
    if start_date is not None:
        filtered = filtered[filtered[column] >= start_date]
    if end_date is not None:
        filtered = filtered[filtered[column] <= end_date]
    return filtered.reset_index(drop=True)


def _mean_or_none(group: pd.DataFrame, column: str) -> float | None:
    """Return a numeric mean if a column exists."""

    if column not in group.columns:
        return None
    return float(group[column].mean())


def _select_existing(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Return a copy with only columns present in the dataframe."""

    existing = [column for column in columns if column in df.columns]
    return df.loc[:, existing].copy()


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a dataframe to JSON-safe records."""

    cleaned = df.replace({np.nan: None})
    return cleaned.to_dict(orient="records")


def _load_gate_config(summary_path: Path | None) -> V5BacktestConfig | None:
    """Load the backtest strategy config needed to reconstruct gate decisions."""

    if summary_path is None:
        return None

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    strategy_config = summary.get("strategy_config", {})
    strategy = summary.get("strategy", {})
    return V5BacktestConfig(
        split=str(strategy_config.get("split", "test")),
        initial_cash=float(strategy.get("initial_cash", 10_000_000)),
        top_k=int(strategy_config.get("top_k", 5)),
        candidate_pool_size=strategy_config.get("candidate_pool_size"),
        max_positions=int(strategy_config.get("max_positions", 5)),
        rebalance_every=int(strategy_config.get("rebalance_every", 5)),
        max_position_pct=float(strategy_config.get("max_position_pct", 0.2)),
        min_score=strategy_config.get("min_score"),
        buy_limit_offset_pct=float(strategy_config.get("buy_limit_offset_pct", 0.0)),
        sell_limit_offset_pct=float(strategy_config.get("sell_limit_offset_pct", 0.0)),
        entry_price_mode=strategy_config.get("entry_price_mode", "predicted_low"),
        exit_price_mode=strategy_config.get("exit_price_mode", "predicted_high"),
        exit_market_on_drop=bool(strategy_config.get("exit_market_on_drop", False)),
        hybrid_entry_max_rank=int(strategy_config.get("hybrid_entry_max_rank", 2)),
        hybrid_entry_min_score=strategy_config.get("hybrid_entry_min_score"),
        hybrid_entry_min_market_breadth5=strategy_config.get(
            "hybrid_entry_min_market_breadth5"
        ),
        hybrid_entry_min_market_ret20=strategy_config.get(
            "hybrid_entry_min_market_ret20"
        ),
        marketable_entry_offset_pct=strategy_config.get(
            "marketable_entry_offset_pct"
        ),
        marketable_entry_max_rank=int(
            strategy_config.get("marketable_entry_max_rank", 0)
        ),
        marketable_entry_min_score=strategy_config.get("marketable_entry_min_score"),
        marketable_entry_max_vol20=strategy_config.get("marketable_entry_max_vol20"),
        marketable_entry_max_range_pct=strategy_config.get(
            "marketable_entry_max_range_pct"
        ),
        marketable_entry_min_volume_percentile=strategy_config.get(
            "marketable_entry_min_volume_percentile"
        ),
        marketable_entry_min_market_breadth5=strategy_config.get(
            "marketable_entry_min_market_breadth5"
        ),
        marketable_entry_min_market_ret20=strategy_config.get(
            "marketable_entry_min_market_ret20"
        ),
        min_expected_edge_pct=float(strategy_config.get("min_expected_edge_pct", 0.0)),
        min_predicted_range_pct=float(
            strategy_config.get("min_predicted_range_pct", 0.0)
        ),
        min_vol_ma20=float(strategy_config.get("min_vol_ma20", 0.0)),
        min_volume_percentile=float(strategy_config.get("min_volume_percentile", 0.0)),
        max_entry_vol20=strategy_config.get("max_entry_vol20"),
        min_market_breadth5=strategy_config.get("min_market_breadth5"),
        min_market_ret20=strategy_config.get("min_market_ret20"),
        exclude_zero_volume=bool(strategy_config.get("exclude_zero_volume", False)),
        exclude_stale_close=bool(strategy_config.get("exclude_stale_close", False)),
        stop_loss_pct=strategy_config.get("stop_loss_pct"),
        take_profit_pct=strategy_config.get("take_profit_pct"),
        max_holding_days=strategy_config.get("max_holding_days"),
    )


def _aggregate_frame(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Summarize execution quality by one grouping column."""

    rows: list[dict[str, Any]] = []
    for group_value, group in df.groupby(group_col, dropna=False):
        row = {
            group_col: group_value,
            "rows": int(len(group)),
            "days": int(group["date"].nunique()) if "date" in group.columns else 0,
            "mean_future_return": float(group["future_return"].mean()),
            "median_future_return": float(group["future_return"].median()),
            "future_return_win_rate": float((group["future_return"] > 0).mean()),
            "mean_next_close_return": float(group["next_close_return"].mean()),
            "mean_limit_return_if_filled": float(
                group["limit_return_if_filled"].mean()
            ),
            "mean_predicted_edge": _mean_or_none(group, "predicted_edge"),
            "mean_score": float(group["score"].mean()),
            "mean_rank": float(group["rank"].mean()),
            "mean_vol20": _mean_or_none(group, "vol20"),
            "mean_range_pct": _mean_or_none(group, "range_pct"),
            "mean_vol_ratio_pct": _mean_or_none(group, "vol_ratio_pct"),
            "mean_market_ret20": _mean_or_none(group, "market_ret20"),
            "mean_market_vol20": _mean_or_none(group, "market_vol20"),
            "mean_market_breadth5": _mean_or_none(group, "market_breadth5"),
            "mean_pred_low_error": float(group["pred_low_error"].mean()),
            "mean_pred_high_error": float(group["pred_high_error"].mean()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def build_topk_frame(signals: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Prepare Top-K signal rows with execution diagnostics."""

    signals = _numeric(
        signals.copy(),
        [
            "rank",
            "score",
            "close",
            "future_return",
            "true_next_low",
            "true_next_high",
            "true_next_close",
            "pred_next_low",
            "pred_next_high",
            "pred_next_low_return",
            "pred_next_high_return",
            "vol20",
            "range_pct",
            "vol_ratio_pct",
            "market_ret5",
            "market_ret20",
            "market_vol20",
            "market_breadth5",
            "market_breadth20",
            "zero_volume_flag",
            "stale_close_flag",
        ],
    )
    for column in ("stage2_buy_fillable", "stage2_sell_fillable"):
        if column in signals.columns:
            signals[column] = _to_bool(signals[column])
    top = signals[signals["rank"] <= top_k].copy()
    top["next_close_return"] = top["true_next_close"] / top["close"] - 1.0
    top["next_low_return"] = top["true_next_low"] / top["close"] - 1.0
    top["next_high_return"] = top["true_next_high"] / top["close"] - 1.0
    top["pred_low_return_calc"] = top["pred_next_low"] / top["close"] - 1.0
    top["pred_high_return_calc"] = top["pred_next_high"] / top["close"] - 1.0
    top["pred_low_error"] = top["pred_low_return_calc"] - top["next_low_return"]
    top["pred_high_error"] = top["pred_high_return_calc"] - top["next_high_return"]
    top["limit_return_if_filled"] = np.where(
        top["stage2_buy_fillable"],
        top["true_next_close"] / top["pred_next_low"] - 1.0,
        np.nan,
    )
    top["predicted_edge"] = top["pred_next_high"] / top["pred_next_low"] - 1.0
    return top


def offset_diagnostics(
    top: pd.DataFrame,
    *,
    side: str,
    offsets: list[float],
) -> pd.DataFrame:
    """Run simple one-day fill what-if diagnostics for buy or sell offsets."""

    rows: list[dict[str, Any]] = []
    if side == "BUY":
        reference_col = "pred_next_low"
        true_col = "true_next_low"
        fill_op = lambda true, limit: true <= limit
    elif side == "SELL":
        reference_col = "pred_next_high"
        true_col = "true_next_high"
        fill_op = lambda true, limit: true >= limit
    else:
        raise ValueError("side must be BUY or SELL")

    for offset in offsets:
        limits = top[reference_col].map(
            lambda price: (
                _limit_from_prediction(float(price), side, offset)
                if pd.notna(price)
                else np.nan
            )
        )
        fillable = fill_op(top[true_col], limits) & limits.notna()
        if side == "BUY":
            one_day_return = top.loc[fillable, "true_next_close"] / limits[fillable] - 1.0
        else:
            one_day_return = top.loc[fillable, "true_next_close"] / limits[fillable] - 1.0
        rows.append(
            {
                f"{side.lower()}_offset": offset,
                "fill_rate": float(fillable.mean()),
                "filled_rows": int(fillable.sum()),
                "filled_future_return": float(top.loc[fillable, "future_return"].mean()),
                "unfilled_future_return": float(top.loc[~fillable, "future_return"].mean()),
                "filled_next_close_vs_limit": float(one_day_return.mean()),
                "mean_limit_vs_close": float((limits / top["close"] - 1.0).mean()),
            }
        )
    return pd.DataFrame(rows)


def build_topk_detail(top: pd.DataFrame) -> pd.DataFrame:
    """Select per-candidate diagnostic columns for focused review."""

    columns = [
        "date",
        "stock_code",
        "rank",
        "score",
        "close",
        "future_return",
        "next_close_return",
        "limit_return_if_filled",
        "stage2_buy_fillable",
        "stage2_sell_fillable",
        "pred_next_low",
        "pred_next_high",
        "pred_low_return_calc",
        "pred_high_return_calc",
        "pred_low_error",
        "pred_high_error",
        "predicted_edge",
        "vol20",
        "range_pct",
        "vol_ratio_pct",
        "market_ret5",
        "market_ret20",
        "market_vol20",
        "market_breadth5",
        "market_breadth20",
        "zero_volume_flag",
        "stale_close_flag",
    ]
    return _select_existing(top.sort_values(["date", "rank"]), columns)


def build_topk_gate_detail(
    top: pd.DataFrame,
    orders: pd.DataFrame,
    config: V5BacktestConfig,
) -> pd.DataFrame:
    """Reconstruct gate decisions and join actual BUY order outcomes."""

    detail = top.copy()
    detail["stock_code"] = detail["stock_code"].astype(str)
    detail["date"] = pd.to_datetime(detail["date"], errors="coerce")
    gate_reasons = detail.apply(lambda row: _trade_gate_reasons(row, config), axis=1)
    detail["gate_reasons"] = gate_reasons.map(lambda reasons: ";".join(reasons))
    detail["gate_passed"] = gate_reasons.map(lambda reasons: len(reasons) == 0)

    buy_orders = orders[orders["side"] == "BUY"].copy()
    if not buy_orders.empty:
        buy_orders["signal_date"] = pd.to_datetime(
            buy_orders["signal_date"],
            errors="coerce",
        )
        buy_orders["stock_code"] = buy_orders["stock_code"].astype(str)
        buy_orders["filled"] = _to_bool(buy_orders["filled"])
        order_flags = buy_orders.groupby(["signal_date", "stock_code"]).agg(
            buy_order_submitted=("stock_code", "size"),
            buy_order_filled=("filled", "max"),
            buy_order_limit_price=("limit_price", "first"),
        ).reset_index()
        order_flags["buy_order_submitted"] = order_flags["buy_order_submitted"] > 0
    else:
        order_flags = pd.DataFrame(
            columns=[
                "signal_date",
                "stock_code",
                "buy_order_submitted",
                "buy_order_filled",
                "buy_order_limit_price",
            ]
        )

    detail = detail.merge(
        order_flags,
        left_on=["date", "stock_code"],
        right_on=["signal_date", "stock_code"],
        how="left",
    )
    detail["buy_order_submitted"] = detail["buy_order_submitted"].fillna(False)
    detail["buy_order_filled"] = detail["buy_order_filled"].fillna(False)

    detail["decision_status"] = np.select(
        [
            ~detail["gate_passed"],
            detail["buy_order_submitted"] & detail["buy_order_filled"],
            detail["buy_order_submitted"] & ~detail["buy_order_filled"],
            detail["gate_passed"] & ~detail["buy_order_submitted"],
        ],
        [
            "gate_rejected",
            "ordered_filled",
            "ordered_unfilled",
            "passed_not_ordered",
        ],
        default="unknown",
    )

    columns = [
        "date",
        "stock_code",
        "rank",
        "score",
        "gate_passed",
        "gate_reasons",
        "decision_status",
        "buy_order_submitted",
        "buy_order_filled",
        "buy_order_limit_price",
        "future_return",
        "next_close_return",
        "limit_return_if_filled",
        "stage2_buy_fillable",
        "predicted_edge",
        "vol20",
        "range_pct",
        "vol_ratio_pct",
        "market_ret20",
        "market_breadth5",
        "pred_low_return_calc",
        "pred_high_return_calc",
    ]
    return _select_existing(detail.sort_values(["date", "rank"]), columns)


def summarize_gate_detail(
    gate_detail: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize reconstructed Top-K gate decisions."""

    if gate_detail.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    by_pass = gate_detail.groupby("gate_passed", dropna=False).agg(
        rows=("stock_code", "size"),
        days=("date", "nunique"),
        buy_order_rate=("buy_order_submitted", "mean"),
        buy_fill_rate=("buy_order_filled", "mean"),
        stage2_buy_fillable_rate=("stage2_buy_fillable", "mean"),
        mean_future_return=("future_return", "mean"),
        median_future_return=("future_return", "median"),
        future_return_win_rate=("future_return", lambda item: (item > 0).mean()),
        mean_next_close_return=("next_close_return", "mean"),
        mean_score=("score", "mean"),
        mean_rank=("rank", "mean"),
        mean_vol20=("vol20", "mean"),
        mean_range_pct=("range_pct", "mean"),
        mean_vol_ratio_pct=("vol_ratio_pct", "mean"),
        mean_market_ret20=("market_ret20", "mean"),
        mean_market_breadth5=("market_breadth5", "mean"),
    ).reset_index()

    by_status = gate_detail.groupby("decision_status", dropna=False).agg(
        rows=("stock_code", "size"),
        mean_future_return=("future_return", "mean"),
        median_future_return=("future_return", "median"),
        future_return_win_rate=("future_return", lambda item: (item > 0).mean()),
        mean_next_close_return=("next_close_return", "mean"),
        mean_score=("score", "mean"),
        mean_rank=("rank", "mean"),
        mean_vol20=("vol20", "mean"),
        mean_range_pct=("range_pct", "mean"),
        mean_vol_ratio_pct=("vol_ratio_pct", "mean"),
    ).reset_index()

    rejected = gate_detail[~gate_detail["gate_passed"]].copy()
    if rejected.empty:
        by_reason = pd.DataFrame()
    else:
        exploded = rejected.assign(
            gate_reason=rejected["gate_reasons"].str.split(";")
        ).explode("gate_reason")
        by_reason = exploded.groupby("gate_reason", dropna=False).agg(
            rows=("stock_code", "size"),
            mean_future_return=("future_return", "mean"),
            median_future_return=("future_return", "median"),
            future_return_win_rate=("future_return", lambda item: (item > 0).mean()),
            stage2_buy_fillable_rate=("stage2_buy_fillable", "mean"),
            mean_score=("score", "mean"),
            mean_rank=("rank", "mean"),
            mean_vol20=("vol20", "mean"),
            mean_range_pct=("range_pct", "mean"),
            mean_vol_ratio_pct=("vol_ratio_pct", "mean"),
        ).reset_index()

    return by_pass, by_status, by_reason


def enrich_orders(orders: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    """Attach signal diagnostics to backtest orders."""

    orders = _numeric(
        orders.copy(),
        [
            "rank",
            "score",
            "limit_price",
            "true_next_low",
            "true_next_high",
            "true_next_close",
            "shares",
        ],
    )
    orders["filled"] = _to_bool(orders["filled"])
    signal_cols = [
        "date",
        "stock_code",
        "future_return",
        "next_close_return",
        "limit_return_if_filled",
        "score",
        "rank",
        "stage2_buy_fillable",
        "stage2_sell_fillable",
        "pred_low_error",
        "pred_high_error",
        "predicted_edge",
        "vol20",
        "range_pct",
        "vol_ratio_pct",
        "market_ret5",
        "market_ret20",
        "market_vol20",
        "market_breadth5",
        "market_breadth20",
        "zero_volume_flag",
        "stale_close_flag",
    ]
    top_keys = _select_existing(top, signal_cols)
    joined = orders.merge(
        top_keys,
        left_on=["signal_date", "stock_code"],
        right_on=["date", "stock_code"],
        how="left",
        suffixes=("", "_signal"),
    )
    if "limit_price" in joined.columns and "true_next_close" in joined.columns:
        joined["next_close_vs_limit"] = (
            joined["true_next_close"] / joined["limit_price"] - 1.0
        )
    return joined


def summarize_orders(enriched_orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize BUY and SELL orders by fill outcome."""

    buy = enriched_orders[enriched_orders["side"] == "BUY"].copy()
    buy_by_fill = buy.groupby("filled", dropna=False).agg(
        rows=("stock_code", "size"),
        mean_future_return=("future_return", "mean"),
        median_future_return=("future_return", "median"),
        future_return_win_rate=("future_return", lambda item: (item > 0).mean()),
        mean_limit_return_if_filled=("limit_return_if_filled", "mean"),
        mean_next_close_vs_limit=("next_close_vs_limit", "mean"),
        mean_score=("score_signal", "mean"),
        mean_rank=("rank_signal", "mean"),
        mean_vol20=("vol20", "mean"),
        mean_range_pct=("range_pct", "mean"),
        mean_market_ret20=("market_ret20", "mean"),
        mean_market_breadth5=("market_breadth5", "mean"),
    ).reset_index()

    sell = enriched_orders[enriched_orders["side"] == "SELL"].copy()
    sell_by_fill = sell.groupby(
        ["filled", "reason", "price_mode"],
        dropna=False,
    ).agg(
        rows=("stock_code", "size"),
        mean_score=("score_signal", "mean"),
        mean_rank=("rank_signal", "mean"),
        mean_vol20=("vol20", "mean"),
        mean_range_pct=("range_pct", "mean"),
        mean_market_ret20=("market_ret20", "mean"),
        mean_market_breadth5=("market_breadth5", "mean"),
    ).reset_index()
    return buy_by_fill, sell_by_fill


def summarize_adverse_fills(enriched_orders: pd.DataFrame) -> pd.DataFrame:
    """Summarize symbols whose filled BUY orders had poor immediate outcomes."""

    buy = enriched_orders[
        (enriched_orders["side"] == "BUY") & (enriched_orders["filled"])
    ].copy()
    if buy.empty:
        return pd.DataFrame()
    return buy.groupby("stock_code").agg(
        filled_buy_orders=("stock_code", "size"),
        mean_future_return=("future_return", "mean"),
        mean_next_close_vs_limit=("next_close_vs_limit", "mean"),
        worst_next_close_vs_limit=("next_close_vs_limit", "min"),
        mean_score=("score_signal", "mean"),
        mean_rank=("rank_signal", "mean"),
        mean_vol20=("vol20", "mean"),
        mean_range_pct=("range_pct", "mean"),
        mean_market_ret20=("market_ret20", "mean"),
        mean_market_breadth5=("market_breadth5", "mean"),
    ).reset_index().sort_values(
        ["mean_next_close_vs_limit", "mean_future_return"],
        ascending=[True, True],
    )


def enrich_closed_trades(trades: pd.DataFrame) -> pd.DataFrame:
    """Add holding-period and numeric diagnostics to closed SELL trades."""

    trades = _numeric(
        trades.copy(),
        ["pnl", "entry_rank", "entry_score", "price", "amount", "shares"],
    )
    sell_rows = trades[trades["side"] == "SELL"].copy()
    for column in ("date", "entry_fill_date", "entry_signal_date"):
        if column in sell_rows.columns:
            sell_rows[column] = pd.to_datetime(sell_rows[column], errors="coerce")
    if {"date", "entry_fill_date"}.issubset(sell_rows.columns):
        sell_rows["holding_days"] = (
            sell_rows["date"] - sell_rows["entry_fill_date"]
        ).dt.days
    return sell_rows


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    """Build diagnostics and write report tables."""

    start_date = _parse_optional_date(args.start_date, "--start-date")
    end_date = _parse_optional_date(args.end_date, "--end-date")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("--start-date must be on or before --end-date")

    signals = pd.read_csv(args.signals, low_memory=False)
    orders = pd.read_csv(args.orders, low_memory=False)
    trades = pd.read_csv(args.trades, low_memory=False)
    gate_config = _load_gate_config(args.summary)
    signals = _filter_by_date(
        signals,
        column="date",
        start_date=start_date,
        end_date=end_date,
    )
    orders = _filter_by_date(
        orders,
        column="signal_date",
        start_date=start_date,
        end_date=end_date,
    )
    trades = _filter_by_date(
        trades,
        column="signal_date",
        start_date=start_date,
        end_date=end_date,
    )
    if signals.empty:
        raise ValueError("No signal rows remain after applying the date filter")
    top = build_topk_frame(signals, args.top_k)

    prefix = _resolve_prefix(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    topk_by_fill = _aggregate_frame(top, "stage2_buy_fillable")
    topk_by_rank = top.groupby("rank").agg(
        rows=("future_return", "size"),
        buy_fillable_rate=("stage2_buy_fillable", "mean"),
        mean_future_return=("future_return", "mean"),
        mean_limit_return_if_filled=("limit_return_if_filled", "mean"),
        mean_score=("score", "mean"),
        mean_vol20=("vol20", "mean"),
        mean_range_pct=("range_pct", "mean"),
        mean_market_ret20=("market_ret20", "mean"),
        mean_market_breadth5=("market_breadth5", "mean"),
    ).reset_index()

    topk_detail = build_topk_detail(top)
    if gate_config is not None:
        topk_gate_detail = build_topk_gate_detail(top, orders, gate_config)
        (
            topk_by_gate_passed,
            topk_by_decision_status,
            topk_by_gate_reason,
        ) = summarize_gate_detail(topk_gate_detail)
    else:
        topk_gate_detail = pd.DataFrame()
        topk_by_gate_passed = pd.DataFrame()
        topk_by_decision_status = pd.DataFrame()
        topk_by_gate_reason = pd.DataFrame()
    order_detail = enrich_orders(orders, top)
    buy_orders_by_fill, sell_orders_by_fill = summarize_orders(order_detail)
    adverse_filled_symbols = summarize_adverse_fills(order_detail)
    sell_rows = enrich_closed_trades(trades)
    closed_pnl_by_reason = sell_rows.groupby("reason").agg(
        rows=("pnl", "size"),
        total_pnl=("pnl", "sum"),
        mean_pnl=("pnl", "mean"),
        win_rate=("pnl", lambda item: (item > 0).mean()),
        mean_holding_days=("holding_days", "mean"),
        mean_entry_rank=("entry_rank", "mean"),
        mean_entry_score=("entry_score", "mean"),
    ).reset_index()
    worst_trades = sell_rows.sort_values("pnl").head(args.worst_trades)

    buy_offsets = offset_diagnostics(
        top,
        side="BUY",
        offsets=_parse_floats(args.buy_offsets),
    )
    sell_offsets = offset_diagnostics(
        top,
        side="SELL",
        offsets=_parse_floats(args.sell_offsets),
    )

    outputs = {
        "topk_by_buy_fillability": topk_by_fill,
        "topk_by_rank": topk_by_rank,
        "topk_detail": topk_detail,
        "topk_gate_detail": topk_gate_detail,
        "topk_by_gate_passed": topk_by_gate_passed,
        "topk_by_decision_status": topk_by_decision_status,
        "topk_by_gate_reason": topk_by_gate_reason,
        "buy_orders_by_fill": buy_orders_by_fill,
        "sell_orders_by_fill": sell_orders_by_fill,
        "adverse_filled_symbols": adverse_filled_symbols,
        "order_detail": order_detail,
        "closed_trade_detail": sell_rows,
        "closed_pnl_by_reason": closed_pnl_by_reason,
        "buy_offset_diagnostic": buy_offsets,
        "sell_offset_diagnostic": sell_offsets,
        "worst_trades": worst_trades,
    }
    for name, frame in outputs.items():
        frame.to_csv(prefix.parent / f"{prefix.name}_{name}.csv", index=False, encoding="utf-8-sig")

    report = {
        "report": "v5_execution_analysis",
        "signals": str(args.signals),
        "orders": str(args.orders),
        "trades": str(args.trades),
        "summary": None if args.summary is None else str(args.summary),
        "top_k": args.top_k,
        "date_filter": {
            "start_date": None if start_date is None else start_date.date().isoformat(),
            "end_date": None if end_date is None else end_date.date().isoformat(),
        },
        "row_counts": {
            "signals": int(len(signals)),
            "topk": int(len(top)),
            "orders": int(len(orders)),
            "trades": int(len(trades)),
            "closed_sell_trades": int(len(sell_rows)),
        },
        "tables": {name: _records(frame) for name, frame in outputs.items()},
    }
    summary_path = prefix.parent / f"{prefix.name}_summary.json"
    summary_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="Analyze V5 two-stage execution quality",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--orders", type=Path, required=True)
    parser.add_argument("--trades", type=Path, required=True)
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="Optional backtest summary JSON used to reconstruct Top-K gate reasons.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--start-date",
        default=None,
        help="Inclusive signal-date filter for focused diagnostics.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Inclusive signal-date filter for focused diagnostics.",
    )
    parser.add_argument("--buy-offsets", default=DEFAULT_BUY_OFFSETS)
    parser.add_argument("--sell-offsets", default=DEFAULT_SELL_OFFSETS)
    parser.add_argument("--worst-trades", type=int, default=10)
    parser.add_argument("--output-prefix", type=Path, default=Path("v5_execution_diag"))
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than 0")
    if args.worst_trades <= 0:
        raise ValueError("--worst-trades must be greater than 0")
    report = analyze(args)
    print(json.dumps(report["tables"]["topk_by_buy_fillability"], ensure_ascii=False, indent=2))
    print("Execution analysis written.")


if __name__ == "__main__":
    main()
