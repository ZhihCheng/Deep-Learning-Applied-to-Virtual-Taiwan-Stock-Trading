"""
Backtest the V5 two-stage strategy with predicted limit-order fills.

Stage 1 ranks the stock universe each signal day. Stage 2 predicts the next
trading day's low/high for each ranked stock. This backtest places buy limits
near the predicted low and sell limits near the predicted high, then checks
whether those limits would have filled against the realized next-day low/high.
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
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from backtest_ranker import (  # noqa: E402
    BUY_FEE_RATE,
    LOT_SIZE,
    SELL_FEE_RATE,
    SELL_TAX_RATE,
    TRADING_DAYS_PER_YEAR,
    build_ranker_prediction_frame,
    calculate_metrics,
    should_rebalance,
    topk_signal_summary,
)
from train_price_range import (  # noqa: E402
    DEFAULT_TARGET_CLIP,
    PROCESSED_DIR as PRICE_PROCESSED_DIR,
    load_price_checkpoint,
    load_price_range_data,
    predict_arrays,
)
from v5_two_stage import ceil_price, floor_price  # noqa: E402

REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_RANKER_MODEL = ROOT_DIR / "models" / "v5_stage1_ranker_1000_current.pt"
DEFAULT_PRICE_MODEL = ROOT_DIR / "models" / "v5_price_range.pt"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4_1000"
DEFAULT_OUTPUT_PREFIX = "backtest_v5_two_stage_test_current_min18"


@dataclass(frozen=True)
class V5BacktestConfig:
    """Config for the V5 two-stage limit-order backtest."""

    split: str
    initial_cash: float
    top_k: int
    max_positions: int
    rebalance_every: int
    max_position_pct: float
    min_score: float | None
    buy_limit_offset_pct: float
    sell_limit_offset_pct: float


@dataclass
class V5Position:
    """Open position state."""

    shares: int
    avg_cost: float
    entry_signal_date: pd.Timestamp
    entry_fill_date: pd.Timestamp
    entry_day_index: int
    entry_rank: int
    entry_score: float


def _round_or_none(value: Any, digits: int = 6) -> float | None:
    """Round finite numeric values and return None otherwise."""

    if value is None:
        return None
    value_float = float(value)
    if not math.isfinite(value_float):
        return None
    return round(value_float, digits)


def _as_timestamp(value: Any) -> pd.Timestamp:
    """Convert a value to a pandas Timestamp."""

    return pd.Timestamp(value)


def build_price_prediction_frame(
    model_path: Path,
    processed_dir: Path,
    split: str,
    batch_size: int,
    target_clip: float | None,
    limit_stocks: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the Stage 2 checkpoint and predict historical next-day ranges."""

    if split not in {"train", "val", "test"}:
        raise ValueError("--split must be train, val, or test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_price_checkpoint(model_path, device)
    feature_cols: list[str] = list(checkpoint.get("feature_cols", []))
    if not feature_cols:
        raise ValueError(f"{model_path} is missing feature_cols metadata")

    train_splits = tuple(checkpoint.get("train_splits", ("train",)))
    hyper = checkpoint.get("hyperparameters", {})
    effective_clip = (
        float(target_clip)
        if target_clip is not None
        else float(hyper.get("target_clip", DEFAULT_TARGET_CLIP))
    )
    data_by_split = load_price_range_data(
        processed_dir,
        train_splits,
        feature_cols,
        target_clip=effective_clip,
        limit_stocks=limit_stocks,
    )
    data = data_by_split[split]
    pred = predict_arrays(model, data, device, batch_size)

    meta = data.meta.copy()
    if meta.empty:
        return meta, checkpoint

    meta["date"] = pd.to_datetime(meta["date"])
    meta["next_date"] = pd.to_datetime(meta["next_date"])
    meta["stock_code"] = meta["stock_code"].astype(str)
    meta["pred_next_low_return"] = pred[:, 0]
    meta["pred_next_high_return"] = pred[:, 1]
    meta["pred_next_low"] = meta["close"].astype(float) * (1.0 + pred[:, 0])
    meta["pred_next_high"] = meta["close"].astype(float) * (1.0 + pred[:, 1])
    meta["stage2_buy_fillable"] = (
        meta["true_next_low"].astype(float) <= meta["pred_next_low"].astype(float)
    )
    meta["stage2_sell_fillable"] = (
        meta["true_next_high"].astype(float) >= meta["pred_next_high"].astype(float)
    )
    return meta.sort_values(["date", "stock_code"]).reset_index(drop=True), checkpoint


def merge_stage_predictions(rank_df: pd.DataFrame, price_df: pd.DataFrame) -> pd.DataFrame:
    """Merge Stage 1 ranker rows with Stage 2 historical range predictions."""

    rank = rank_df.copy()
    rank["date"] = pd.to_datetime(rank["date"])
    rank["stock_code"] = rank["stock_code"].astype(str)
    if price_df.empty:
        return rank

    price_cols = [
        "date",
        "next_date",
        "stock_code",
        "true_next_low",
        "true_next_high",
        "true_next_close",
        "pred_next_low_return",
        "pred_next_high_return",
        "pred_next_low",
        "pred_next_high",
        "stage2_buy_fillable",
        "stage2_sell_fillable",
    ]
    available_cols = [col for col in price_cols if col in price_df.columns]
    merged = rank.merge(
        price_df[available_cols],
        on=["date", "stock_code"],
        how="left",
    )
    return merged.sort_values(["date", "rank"]).reset_index(drop=True)


def _most_common_next_date(day_df: pd.DataFrame, fallback: pd.Timestamp) -> pd.Timestamp:
    """Return the most common next_date for a signal day."""

    if "next_date" not in day_df.columns:
        return fallback
    valid = day_df["next_date"].dropna()
    if valid.empty:
        return fallback
    return pd.Timestamp(valid.mode().iloc[0])


def _limit_from_prediction(price: float, side: str, offset_pct: float) -> float:
    """Convert a predicted price into a legal limit price."""

    adjusted = max(float(price) * (1.0 + offset_pct), 0.01)
    if side == "BUY":
        return float(floor_price(adjusted))
    if side == "SELL":
        return float(ceil_price(adjusted))
    raise ValueError(f"Unsupported side: {side}")


def _order_base(
    signal_date: pd.Timestamp,
    next_date: pd.Timestamp,
    stock_code: str,
    side: str,
    reason: str,
    row: Any | None,
) -> dict[str, Any]:
    """Create common order fields."""

    return {
        "signal_date": pd.Timestamp(signal_date),
        "next_date": pd.Timestamp(next_date),
        "stock_code": str(stock_code),
        "side": side,
        "reason": reason,
        "rank": int(getattr(row, "rank", 0)) if row is not None else None,
        "score": _round_or_none(getattr(row, "score", None)),
        "pred_next_low": _round_or_none(getattr(row, "pred_next_low", None), 4),
        "pred_next_high": _round_or_none(getattr(row, "pred_next_high", None), 4),
        "true_next_low": _round_or_none(getattr(row, "true_next_low", None), 4),
        "true_next_high": _round_or_none(getattr(row, "true_next_high", None), 4),
        "true_next_close": _round_or_none(getattr(row, "true_next_close", None), 4),
    }


def _sell_order(
    signal_date: pd.Timestamp,
    stock_code: str,
    position: V5Position,
    row: Any | None,
    reason: str,
    config: V5BacktestConfig,
) -> tuple[float, dict[str, Any], dict[str, Any] | None]:
    """Evaluate a predicted high-limit sell order."""

    next_date = _as_timestamp(getattr(row, "next_date", signal_date)) if row is not None else signal_date
    order = _order_base(signal_date, next_date, stock_code, "SELL", reason, row)
    pred_high = getattr(row, "pred_next_high", None) if row is not None else None
    true_high = getattr(row, "true_next_high", None) if row is not None else None

    if pred_high is None or not math.isfinite(float(pred_high)):
        order.update({"filled": False, "shares": position.shares, "limit_price": None})
        return 0.0, order, None

    limit_price = _limit_from_prediction(float(pred_high), "SELL", config.sell_limit_offset_pct)
    filled = (
        true_high is not None
        and math.isfinite(float(true_high))
        and float(true_high) >= limit_price
    )
    order.update(
        {
            "filled": bool(filled),
            "shares": position.shares,
            "limit_price": round(limit_price, 4),
        }
    )
    if not filled:
        return 0.0, order, None

    gross = position.shares * limit_price
    costs = gross * (SELL_FEE_RATE + SELL_TAX_RATE)
    proceeds = gross - costs
    pnl = proceeds - position.shares * position.avg_cost
    trade = {
        **order,
        "date": next_date,
        "price": round(limit_price, 4),
        "amount": round(proceeds, 2),
        "pnl": round(pnl, 2),
        "entry_signal_date": position.entry_signal_date,
        "entry_fill_date": position.entry_fill_date,
        "entry_rank": position.entry_rank,
        "entry_score": round(position.entry_score, 6),
    }
    return proceeds, order, trade


def _buy_order(
    signal_date: pd.Timestamp,
    row: Any,
    cash: float,
    equity_before_buy: float,
    config: V5BacktestConfig,
) -> tuple[float, V5Position | None, dict[str, Any], dict[str, Any] | None]:
    """Evaluate a predicted low-limit buy order."""

    next_date = _as_timestamp(getattr(row, "next_date", signal_date))
    stock_code = str(row.stock_code)
    order = _order_base(signal_date, next_date, stock_code, "BUY", "topk_rebalance", row)
    pred_low = getattr(row, "pred_next_low", None)
    true_low = getattr(row, "true_next_low", None)

    if pred_low is None or not math.isfinite(float(pred_low)):
        order.update({"filled": False, "shares": 0, "limit_price": None})
        return cash, None, order, None

    limit_price = _limit_from_prediction(float(pred_low), "BUY", config.buy_limit_offset_pct)
    if limit_price <= 0:
        order.update({"filled": False, "shares": 0, "limit_price": None})
        return cash, None, order, None

    target_value = min(
        equity_before_buy / config.max_positions,
        equity_before_buy * config.max_position_pct,
    )
    max_affordable_value = cash / (1.0 + BUY_FEE_RATE)
    invest_value = min(target_value, max_affordable_value)
    shares = int(invest_value // (limit_price * LOT_SIZE)) * LOT_SIZE
    filled = (
        shares > 0
        and true_low is not None
        and math.isfinite(float(true_low))
        and float(true_low) <= limit_price
    )
    order.update(
        {
            "filled": bool(filled),
            "shares": shares,
            "limit_price": round(limit_price, 4),
        }
    )
    if not filled:
        return cash, None, order, None

    gross = shares * limit_price
    fee = gross * BUY_FEE_RATE
    new_cash = cash - gross - fee
    position = V5Position(
        shares=shares,
        avg_cost=(gross + fee) / shares,
        entry_signal_date=signal_date,
        entry_fill_date=next_date,
        entry_day_index=0,
        entry_rank=int(row.rank),
        entry_score=float(row.score),
    )
    trade = {
        **order,
        "date": next_date,
        "price": round(limit_price, 4),
        "amount": round(gross + fee, 2),
        "pnl": 0.0,
    }
    return new_cash, position, order, trade


def _mark_prices(day_df: pd.DataFrame, last_prices: dict[str, float]) -> None:
    """Update last prices with realized next-close values."""

    if "true_next_close" not in day_df.columns:
        return
    for row in day_df.itertuples(index=False):
        next_close = getattr(row, "true_next_close", None)
        if next_close is None or not math.isfinite(float(next_close)):
            continue
        last_prices[str(row.stock_code)] = float(next_close)


def _holdings_value(
    positions: dict[str, V5Position],
    last_prices: dict[str, float],
) -> float:
    """Mark open holdings using the latest known close."""

    return sum(
        position.shares * last_prices.get(stock_code, position.avg_cost)
        for stock_code, position in positions.items()
    )


def run_v5_backtest(
    signal_df: pd.DataFrame,
    config: V5BacktestConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run the V5 two-stage limit-order backtest."""

    if signal_df.empty:
        raise ValueError("signal_df is empty")

    cash = float(config.initial_cash)
    positions: dict[str, V5Position] = {}
    last_prices: dict[str, float] = {}
    equity_rows: list[dict[str, Any]] = []
    order_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []

    for day_index, (signal_date, day_df) in enumerate(signal_df.groupby("date", sort=True)):
        signal_date = pd.Timestamp(signal_date)
        day_df = day_df.sort_values("rank")
        valuation_date = _most_common_next_date(day_df, signal_date)
        day_lookup = {str(row.stock_code): row for row in day_df.itertuples(index=False)}

        for row in day_df.itertuples(index=False):
            close = getattr(row, "close", None)
            if close is not None and math.isfinite(float(close)):
                last_prices[str(row.stock_code)] = float(close)

        do_rebalance = should_rebalance(day_index, config.rebalance_every)
        target_df = day_df.head(min(config.top_k, len(day_df)))
        if config.min_score is not None:
            target_df = target_df[target_df["score"] >= config.min_score]
        target_codes = set(target_df["stock_code"].astype(str).tolist())

        if do_rebalance:
            for stock_code, position in list(positions.items()):
                if stock_code in target_codes:
                    continue
                row = day_lookup.get(stock_code)
                proceeds, order, trade = _sell_order(
                    signal_date,
                    stock_code,
                    position,
                    row,
                    "dropped_from_topk",
                    config,
                )
                order_rows.append(order)
                if trade is not None:
                    cash += proceeds
                    trade_rows.append(trade)
                    positions.pop(stock_code)

        _mark_prices(day_df, last_prices)
        equity_before_buy = cash + _holdings_value(positions, last_prices)

        if do_rebalance:
            buy_candidates = target_df[
                ~target_df["stock_code"].astype(str).isin(positions.keys())
            ].sort_values("rank")
            for row in buy_candidates.itertuples(index=False):
                if len(positions) >= config.max_positions:
                    break
                cash, position, order, trade = _buy_order(
                    signal_date,
                    row,
                    cash,
                    equity_before_buy,
                    config,
                )
                order_rows.append(order)
                if position is None or trade is None:
                    continue
                position.entry_day_index = day_index
                positions[str(row.stock_code)] = position
                trade_rows.append(trade)

        holdings_value = _holdings_value(positions, last_prices)
        equity_rows.append(
            {
                "date": valuation_date,
                "signal_date": signal_date,
                "cash": round(cash, 2),
                "holdings_value": round(holdings_value, 2),
                "equity": round(cash + holdings_value, 2),
                "positions": len(positions),
                "target_count": len(target_codes),
                "rebalanced": do_rebalance,
            }
        )

    if equity_rows:
        final_date = pd.Timestamp(equity_rows[-1]["date"])
    else:
        final_date = pd.Timestamp(signal_df["date"].max())

    for stock_code, position in list(positions.items()):
        final_price = last_prices.get(stock_code, position.avg_cost)
        gross = position.shares * final_price
        costs = gross * (SELL_FEE_RATE + SELL_TAX_RATE)
        proceeds = gross - costs
        pnl = proceeds - position.shares * position.avg_cost
        cash += proceeds
        trade_rows.append(
            {
                "date": final_date,
                "signal_date": final_date,
                "next_date": final_date,
                "stock_code": stock_code,
                "side": "SELL",
                "reason": "final_liquidation",
                "filled": True,
                "shares": position.shares,
                "limit_price": None,
                "price": round(final_price, 4),
                "amount": round(proceeds, 2),
                "pnl": round(pnl, 2),
                "entry_signal_date": position.entry_signal_date,
                "entry_fill_date": position.entry_fill_date,
                "entry_rank": position.entry_rank,
                "entry_score": round(position.entry_score, 6),
            }
        )
        positions.pop(stock_code)

    if equity_rows:
        equity_rows[-1]["cash"] = round(cash, 2)
        equity_rows[-1]["holdings_value"] = 0.0
        equity_rows[-1]["equity"] = round(cash, 2)
        equity_rows[-1]["positions"] = 0

    equity_curve = pd.DataFrame(equity_rows)
    orders = pd.DataFrame(order_rows)
    trades = pd.DataFrame(trade_rows)
    summary = build_summary(signal_df, equity_curve, orders, trades, config)
    return equity_curve, orders, trades, summary


def _fill_metrics(orders: pd.DataFrame) -> dict[str, Any]:
    """Summarize predicted limit-order fill behavior."""

    if orders.empty:
        return {
            "buy_orders": 0,
            "buy_fills": 0,
            "buy_fill_rate": 0.0,
            "sell_orders": 0,
            "sell_fills": 0,
            "sell_fill_rate": 0.0,
            "missing_stage2_orders": 0,
        }

    limit_orders = orders[orders["limit_price"].notna()].copy()
    buy = limit_orders[limit_orders["side"] == "BUY"]
    sell = limit_orders[limit_orders["side"] == "SELL"]
    missing = orders[orders["limit_price"].isna()]
    return {
        "buy_orders": int(len(buy)),
        "buy_fills": int(buy["filled"].sum()) if not buy.empty else 0,
        "buy_fill_rate": (
            round(float(buy["filled"].mean()), 6) if not buy.empty else 0.0
        ),
        "sell_orders": int(len(sell)),
        "sell_fills": int(sell["filled"].sum()) if not sell.empty else 0,
        "sell_fill_rate": (
            round(float(sell["filled"].mean()), 6) if not sell.empty else 0.0
        ),
        "missing_stage2_orders": int(len(missing)),
    }


def _trade_metrics(trades: pd.DataFrame) -> dict[str, Any]:
    """Summarize filled trades."""

    if trades.empty:
        return {"trade_count": 0, "closed_trade_count": 0, "win_rate": 0.0}
    sells = trades[trades["side"] == "SELL"]
    closed = sells[sells["reason"] != "final_liquidation"]
    closed_for_win = sells if closed.empty else closed
    return {
        "trade_count": int(len(trades)),
        "closed_trade_count": int(len(sells)),
        "win_rate": (
            round(float((closed_for_win["pnl"] > 0).mean()), 6)
            if not closed_for_win.empty
            else 0.0
        ),
    }


def build_summary(
    signal_df: pd.DataFrame,
    equity_curve: pd.DataFrame,
    orders: pd.DataFrame,
    trades: pd.DataFrame,
    config: V5BacktestConfig,
) -> dict[str, Any]:
    """Build the JSON summary for a backtest run."""

    strategy_metrics = calculate_metrics(equity_curve, config.initial_cash)
    strategy_metrics.update(_trade_metrics(trades))
    strategy_metrics.update(
        {
            "initial_cash": round(float(config.initial_cash), 2),
            "final_equity": (
                round(float(equity_curve["equity"].iloc[-1]), 2)
                if not equity_curve.empty
                else round(float(config.initial_cash), 2)
            ),
        }
    )

    unique_dates = signal_df["date"].drop_duplicates().sort_values()
    if "pred_next_low" in signal_df.columns:
        stage2_rows = signal_df[signal_df["pred_next_low"].notna()]
    else:
        stage2_rows = pd.DataFrame()
    return {
        "strategy": strategy_metrics,
        "limit_order_summary": _fill_metrics(orders),
        "signal_summary": topk_signal_summary(signal_df, config.top_k),
        "stage2_coverage": {
            "signal_rows": int(len(signal_df)),
            "rows_with_stage2_prediction": int(len(stage2_rows)),
            "coverage_rate": (
                round(float(len(stage2_rows) / len(signal_df)), 6)
                if len(signal_df) > 0
                else 0.0
            ),
        },
        "period": {
            "start": str(unique_dates.iloc[0].date()) if not unique_dates.empty else None,
            "end": str(unique_dates.iloc[-1].date()) if not unique_dates.empty else None,
            "trading_days": int(len(unique_dates)),
            "stock_count": int(signal_df["stock_code"].nunique()),
            "trading_days_per_year": TRADING_DAYS_PER_YEAR,
        },
        "strategy_config": {
            "split": config.split,
            "top_k": config.top_k,
            "max_positions": config.max_positions,
            "rebalance_every": config.rebalance_every,
            "max_position_pct": config.max_position_pct,
            "min_score": config.min_score,
            "buy_limit_offset_pct": config.buy_limit_offset_pct,
            "sell_limit_offset_pct": config.sell_limit_offset_pct,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="V5 two-stage Top-K + predicted limit-fill backtest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--ranker-model-path", type=Path, default=DEFAULT_RANKER_MODEL)
    parser.add_argument("--price-model-path", type=Path, default=DEFAULT_PRICE_MODEL)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--price-processed-dir", type=Path, default=PRICE_PROCESSED_DIR)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--initial-cash", type=float, default=10_000_000)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument("--min-score", type=float, default=1.8)
    parser.add_argument("--buy-limit-offset-pct", type=float, default=0.0)
    parser.add_argument("--sell-limit-offset-pct", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--target-clip", type=float, default=None)
    parser.add_argument("--limit-stocks", type=int, default=0)
    parser.add_argument("--output-prefix", default=DEFAULT_OUTPUT_PREFIX)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.initial_cash <= 0:
        raise ValueError("--initial-cash must be greater than 0")
    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than 0")
    if args.max_positions <= 0:
        raise ValueError("--max-positions must be greater than 0")
    if args.rebalance_every <= 0:
        raise ValueError("--rebalance-every must be greater than 0")
    if not 0 < args.max_position_pct <= 1:
        raise ValueError("--max-position-pct must be between 0 and 1")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be greater than 0")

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
    )
    signal_df = merge_stage_predictions(rank_df, price_df)
    config = V5BacktestConfig(
        split=args.split,
        initial_cash=args.initial_cash,
        top_k=args.top_k,
        max_positions=args.max_positions,
        rebalance_every=args.rebalance_every,
        max_position_pct=args.max_position_pct,
        min_score=args.min_score,
        buy_limit_offset_pct=args.buy_limit_offset_pct,
        sell_limit_offset_pct=args.sell_limit_offset_pct,
    )
    equity_curve, orders, trades, summary = run_v5_backtest(signal_df, config)
    summary["model_paths"] = {
        "ranker": str(args.ranker_model_path),
        "price_range": str(args.price_model_path),
    }
    summary["processed_dirs"] = {
        "ranker": str(args.processed_dir),
        "price_range": str(args.price_processed_dir),
    }
    summary["checkpoints"] = {
        "ranker": {
            "model_name": rank_checkpoint.get("model_name"),
            "epoch": rank_checkpoint.get("epoch"),
            "target_mode": rank_checkpoint.get("target_mode"),
            "window_mode": rank_checkpoint.get("window_mode"),
            "sample_filters": rank_checkpoint.get("sample_filters"),
            "feature_version": rank_checkpoint.get("feature_version"),
            "train_splits": rank_checkpoint.get("train_splits"),
        },
        "price_range": {
            "model_name": price_checkpoint.get("model_name"),
            "epoch": price_checkpoint.get("epoch"),
            "target": price_checkpoint.get("target"),
            "feature_version": price_checkpoint.get("feature_version"),
            "train_splits": price_checkpoint.get("train_splits"),
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    signal_df.to_csv(REPORT_DIR / f"{prefix}_signals.csv", index=False, encoding="utf-8-sig")
    price_df.to_csv(
        REPORT_DIR / f"{prefix}_stage2_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    equity_curve.to_csv(
        REPORT_DIR / f"{prefix}_equity_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )
    orders.to_csv(REPORT_DIR / f"{prefix}_orders.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(REPORT_DIR / f"{prefix}_trades.csv", index=False, encoding="utf-8-sig")
    (REPORT_DIR / f"{prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    print(f"Outputs written to {REPORT_DIR.relative_to(ROOT_DIR)} with prefix {prefix}")


if __name__ == "__main__":
    main()
