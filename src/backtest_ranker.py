"""
Backtest the future-return ranker with a Top-K rebalancing strategy.

The ranker outputs a cross-sectional score for each stock each day. This
backtest turns those scores into a practical portfolio:

- rank all stocks by score each day
- hold up to Top-K / max_positions
- rebalance every 5 trading days by default, matching the label horizon
- sell holdings that leave Top-K on rebalance days
- apply stop-loss, take-profit, and max-hold-days exits
- use Taiwan lot size and transaction costs

Usage:
    python src/backtest_ranker.py
    python src/backtest_ranker.py --model-path models/ranker_final.pt --split test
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

from train_ranker import (  # noqa: E402
    load_checkpoint,
    load_grouped_data,
    predict_group,
)

REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "v5_stage1_ranker_1000_current.pt"
DEFAULT_PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4_1000"

LOT_SIZE = 1000
BUY_FEE_RATE = 0.001425
SELL_FEE_RATE = 0.001425
SELL_TAX_RATE = 0.003
TRADING_DAYS_PER_YEAR = 252
DEFAULT_REBALANCE_EVERY = 5


@dataclass(frozen=True)
class RankerBacktestConfig:
    """Config for ranker Top-K backtest."""

    split: str
    initial_cash: float
    top_k: int
    max_positions: int
    rebalance_every: int
    stop_loss: float
    take_profit: float
    max_hold_days: int
    max_position_pct: float
    min_score: float | None


@dataclass
class Position:
    """Current portfolio position."""

    shares: int
    avg_cost: float
    entry_date: pd.Timestamp
    entry_day_index: int
    entry_rank: int
    entry_score: float


def calculate_metrics(equity_curve: pd.DataFrame, initial_cash: float) -> dict[str, float]:
    """Calculate common backtest metrics."""

    if equity_curve.empty:
        return {
            "total_return": 0.0,
            "annual_return": 0.0,
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
        }

    equity = equity_curve["equity"].astype(float)
    daily_returns = equity.pct_change().dropna()
    total_return = equity.iloc[-1] / initial_cash - 1
    years = max(len(equity_curve) / TRADING_DAYS_PER_YEAR, 1 / TRADING_DAYS_PER_YEAR)
    annual_return = (1 + total_return) ** (1 / years) - 1
    running_max = equity.cummax()
    max_drawdown = (equity / running_max - 1).min()
    sharpe = 0.0
    if not daily_returns.empty and daily_returns.std(ddof=0) > 0:
        sharpe = daily_returns.mean() / daily_returns.std(ddof=0) * math.sqrt(TRADING_DAYS_PER_YEAR)

    return {
        "total_return": round(float(total_return), 6),
        "annual_return": round(float(annual_return), 6),
        "max_drawdown": round(float(max_drawdown), 6),
        "sharpe_ratio": round(float(sharpe), 6),
    }


def build_ranker_prediction_frame(
    model_path: Path,
    processed_dir: Path,
    split: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load ranker checkpoint and build daily prediction frame for one split."""

    if split not in {"train", "val", "test"}:
        raise ValueError("--split 必須是 train / val / test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(model_path, device)
    train_splits = tuple(checkpoint.get("train_splits", ("train",)))
    target_mode = str(checkpoint.get("target_mode", checkpoint.get("target", "future_return")))
    window_mode = str(checkpoint.get("window_mode", "previous_day"))
    sample_filters = checkpoint.get("sample_filters", {})
    target_config = checkpoint.get("target_config", {})
    hyper = checkpoint.get("hyperparameters", {})
    min_capacity = float(sample_filters.get("min_capacity", hyper.get("min_capacity", 0.0)))
    min_vol_ma20 = float(sample_filters.get("min_vol_ma20", hyper.get("min_vol_ma20", 0.0)))
    target_cost_rate = float(
        target_config.get("target_cost_rate", hyper.get("target_cost_rate", 0.00585))
    )
    downside_penalty = float(
        target_config.get("downside_penalty", hyper.get("downside_penalty", 0.5))
    )
    volatility_penalty = float(
        target_config.get("volatility_penalty", hyper.get("volatility_penalty", 0.0))
    )
    execution_entry_offset_pct = float(
        target_config.get(
            "execution_entry_offset_pct",
            hyper.get("execution_entry_offset_pct", 0.0),
        )
    )
    realized_path_horizon_days = int(
        target_config.get(
            "realized_path_horizon_days",
            hyper.get("realized_path_horizon_days", 5),
        )
    )
    realized_path_take_profit_pct = float(
        target_config.get(
            "realized_path_take_profit_pct",
            hyper.get("realized_path_take_profit_pct", 0.02),
        )
    )
    realized_path_stop_loss_pct = float(
        target_config.get(
            "realized_path_stop_loss_pct",
            hyper.get("realized_path_stop_loss_pct", 0.0),
        )
    )
    feature_cols: list[str] = list(checkpoint.get("feature_cols", []))
    groups = load_grouped_data(
        processed_dir,
        train_splits,
        target_mode=target_mode,
        feature_cols=feature_cols if feature_cols else None,
        window_mode=window_mode,
        min_capacity=min_capacity,
        min_vol_ma20=min_vol_ma20,
        target_cost_rate=target_cost_rate,
        downside_penalty=downside_penalty,
        volatility_penalty=volatility_penalty,
        execution_entry_offset_pct=execution_entry_offset_pct,
        realized_path_horizon_days=realized_path_horizon_days,
        realized_path_take_profit_pct=realized_path_take_profit_pct,
        realized_path_stop_loss_pct=realized_path_stop_loss_pct,
    )
    split_groups = groups.get(split, [])
    if not split_groups:
        raise ValueError(f"split={split} 沒有可回測資料")

    rows: list[dict[str, Any]] = []
    for group in split_groups:
        scores = predict_group(model, group, device)
        order = np.argsort(scores)[::-1]
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        for idx, code in enumerate(group.codes):
            rows.append(
                {
                    "date": pd.Timestamp(group.date),
                    "stock_code": code,
                    "close": float(group.close[idx]),
                    "score": float(scores[idx]),
                    "future_return": float(group.future_return[idx]),
                    "target_return": float(group.y[idx]),
                    "rank": int(ranks[idx]),
                }
            )

    pred_df = pd.DataFrame(rows).sort_values(["date", "rank"]).reset_index(drop=True)
    return pred_df, checkpoint


def benchmark_buy_and_hold(pred_df: pd.DataFrame, initial_cash: float) -> pd.DataFrame:
    """Build equal-weight buy-and-hold benchmark from the same universe."""

    close_matrix = pred_df.pivot(index="date", columns="stock_code", values="close").sort_index()
    close_matrix = close_matrix.ffill().dropna(axis=1, how="all")
    normalized = close_matrix.divide(close_matrix.iloc[0])
    benchmark_equity = normalized.mean(axis=1) * initial_cash
    return pd.DataFrame(
        {
            "date": benchmark_equity.index,
            "benchmark_equity": benchmark_equity.to_numpy(),
        }
    )


def topk_signal_summary(pred_df: pd.DataFrame, top_k: int) -> dict[str, float]:
    """Summarize model ranking quality in the backtest split."""

    daily_top_returns: list[float] = []
    daily_universe_returns: list[float] = []
    daily_excess_returns: list[float] = []
    daily_bottom_returns: list[float] = []
    daily_long_short_spreads: list[float] = []
    hit_rates: list[float] = []
    for _, day_df in pred_df.groupby("date", sort=True):
        top_df = day_df.nsmallest(top_k, "rank")
        bottom_df = day_df.nlargest(top_k, "rank")
        top_return = float(top_df["future_return"].mean())
        bottom_return = float(bottom_df["future_return"].mean())
        universe_return = float(day_df["future_return"].mean())
        daily_top_returns.append(top_return)
        daily_bottom_returns.append(bottom_return)
        daily_universe_returns.append(universe_return)
        daily_excess_returns.append(top_return - universe_return)
        daily_long_short_spreads.append(top_return - bottom_return)
        hit_rates.append(float((top_df["future_return"] > 0).mean()))

    top_return = float(np.mean(daily_top_returns)) if daily_top_returns else 0.0
    universe_return = float(np.mean(daily_universe_returns)) if daily_universe_returns else 0.0
    return {
        "daily_topk_future_return": round(top_return, 6),
        "daily_universe_future_return": round(universe_return, 6),
        "daily_topk_excess_future_return": round(
            float(np.mean(daily_excess_returns)) if daily_excess_returns else 0.0,
            6,
        ),
        "daily_topk_excess_median": round(
            float(np.median(daily_excess_returns)) if daily_excess_returns else 0.0,
            6,
        ),
        "daily_topk_excess_win_rate": round(
            float((np.array(daily_excess_returns) > 0).mean())
            if daily_excess_returns
            else 0.0,
            6,
        ),
        "daily_bottomk_future_return": round(
            float(np.mean(daily_bottom_returns)) if daily_bottom_returns else 0.0,
            6,
        ),
        "daily_long_short_spread": round(
            float(np.mean(daily_long_short_spreads))
            if daily_long_short_spreads
            else 0.0,
            6,
        ),
        "topk_hit_rate": round(float(np.mean(hit_rates)), 6) if hit_rates else 0.0,
    }


def should_rebalance(day_index: int, rebalance_every: int) -> bool:
    """Return whether the strategy should rebalance on this day."""

    return day_index == 0 or day_index % rebalance_every == 0


def execute_sell(
    date: pd.Timestamp,
    stock_code: str,
    position: Position,
    price: float,
    reason: str,
) -> tuple[float, dict[str, Any]]:
    """Sell a position and return proceeds plus trade row."""

    gross = position.shares * price
    cost = gross * (SELL_FEE_RATE + SELL_TAX_RATE)
    proceeds = gross - cost
    pnl = proceeds - position.shares * position.avg_cost
    return proceeds, {
        "date": date,
        "stock_code": stock_code,
        "side": "SELL",
        "shares": position.shares,
        "price": round(price, 4),
        "amount": round(proceeds, 2),
        "pnl": round(pnl, 2),
        "reason": reason,
        "entry_rank": position.entry_rank,
        "entry_score": round(position.entry_score, 6),
    }


def run_ranker_backtest(
    pred_df: pd.DataFrame,
    config: RankerBacktestConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run a Top-K ranker portfolio backtest."""

    cash = float(config.initial_cash)
    positions: dict[str, Position] = {}
    last_prices: dict[str, float] = {}
    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []

    for day_index, (date, day_df) in enumerate(pred_df.groupby("date", sort=True)):
        day_df = day_df.sort_values("rank")
        day_lookup = {str(row.stock_code): row for row in day_df.itertuples(index=False)}
        for row in day_df.itertuples(index=False):
            last_prices[str(row.stock_code)] = float(row.close)

        do_rebalance = should_rebalance(day_index, config.rebalance_every)
        top_count = min(config.top_k, len(day_df))
        target_df = day_df.head(top_count)
        if config.min_score is not None:
            target_df = target_df[target_df["score"] >= config.min_score]
        target_codes = set(target_df["stock_code"].astype(str).tolist())

        sell_reasons: dict[str, str] = {}
        for stock_code, position in list(positions.items()):
            price = last_prices.get(stock_code, position.avg_cost)
            current_return = price / position.avg_cost - 1
            held_days = max(day_index - position.entry_day_index, 0)

            if current_return <= -abs(config.stop_loss):
                sell_reasons[stock_code] = "stop_loss"
            elif current_return >= config.take_profit:
                sell_reasons[stock_code] = "take_profit"
            elif held_days >= config.max_hold_days:
                sell_reasons[stock_code] = "max_hold_days"
            elif do_rebalance and stock_code not in target_codes:
                sell_reasons[stock_code] = "dropped_from_topk"

        for stock_code, reason in sell_reasons.items():
            position = positions.pop(stock_code)
            proceeds, trade = execute_sell(
                pd.Timestamp(date),
                stock_code,
                position,
                last_prices.get(stock_code, position.avg_cost),
                reason,
            )
            cash += proceeds
            trade_rows.append(trade)

        holdings_value = sum(
            position.shares * last_prices.get(stock_code, position.avg_cost)
            for stock_code, position in positions.items()
        )
        equity_before_buy = cash + holdings_value

        if do_rebalance:
            buy_candidates = target_df[
                ~target_df["stock_code"].astype(str).isin(positions.keys())
            ].sort_values("rank")
        else:
            buy_candidates = pd.DataFrame()

        for row in buy_candidates.itertuples(index=False):
            if len(positions) >= config.max_positions:
                break

            target_value = min(
                equity_before_buy / config.max_positions,
                equity_before_buy * config.max_position_pct,
            )
            max_affordable_value = cash / (1 + BUY_FEE_RATE)
            invest_value = min(target_value, max_affordable_value)
            shares = int(invest_value // (float(row.close) * LOT_SIZE)) * LOT_SIZE
            if shares <= 0:
                continue

            gross = shares * float(row.close)
            fee = gross * BUY_FEE_RATE
            cash -= gross + fee
            positions[str(row.stock_code)] = Position(
                shares=shares,
                avg_cost=(gross + fee) / shares,
                entry_date=pd.Timestamp(date),
                entry_day_index=day_index,
                entry_rank=int(row.rank),
                entry_score=float(row.score),
            )
            trade_rows.append(
                {
                    "date": pd.Timestamp(date),
                    "stock_code": str(row.stock_code),
                    "side": "BUY",
                    "shares": shares,
                    "price": round(float(row.close), 4),
                    "amount": round(gross + fee, 2),
                    "pnl": 0.0,
                    "reason": "topk_rebalance",
                    "rank": int(row.rank),
                    "score": round(float(row.score), 6),
                }
            )

        holdings_value = sum(
            position.shares * last_prices.get(stock_code, position.avg_cost)
            for stock_code, position in positions.items()
        )
        equity_rows.append(
            {
                "date": pd.Timestamp(date),
                "cash": round(cash, 2),
                "holdings_value": round(holdings_value, 2),
                "equity": round(cash + holdings_value, 2),
                "positions": len(positions),
                "target_count": len(target_codes),
                "rebalanced": do_rebalance,
            }
        )

    final_date = pd.Timestamp(pred_df["date"].max())
    for stock_code, position in list(positions.items()):
        proceeds, trade = execute_sell(
            final_date,
            stock_code,
            position,
            last_prices.get(stock_code, position.avg_cost),
            "final_liquidation",
        )
        cash += proceeds
        trade_rows.append(trade)
        positions.pop(stock_code)

    if equity_rows:
        equity_rows[-1]["cash"] = round(cash, 2)
        equity_rows[-1]["holdings_value"] = 0.0
        equity_rows[-1]["equity"] = round(cash, 2)
        equity_rows[-1]["positions"] = 0

    equity_curve = pd.DataFrame(equity_rows)
    trades = pd.DataFrame(trade_rows)
    metrics = calculate_metrics(equity_curve, config.initial_cash)
    closed_trades = trades[trades["side"] == "SELL"] if not trades.empty else pd.DataFrame()
    metrics.update(
        {
            "initial_cash": round(float(config.initial_cash), 2),
            "final_equity": (
                round(float(equity_curve["equity"].iloc[-1]), 2)
                if not equity_curve.empty
                else round(float(config.initial_cash), 2)
            ),
            "top_k": config.top_k,
            "max_positions": config.max_positions,
            "trade_count": int(len(trades)),
            "closed_trade_count": int(len(closed_trades)),
            "win_rate": (
                round(float((closed_trades["pnl"] > 0).mean()), 6)
                if not closed_trades.empty
                else 0.0
            ),
        }
    )

    benchmark = benchmark_buy_and_hold(pred_df, config.initial_cash)
    benchmark_metrics = calculate_metrics(
        benchmark.rename(columns={"benchmark_equity": "equity"}),
        config.initial_cash,
    )
    unique_dates = pred_df["date"].drop_duplicates().sort_values()
    summary = {
        "strategy": metrics,
        "buy_and_hold_equal_weight": benchmark_metrics,
        "signal_summary": topk_signal_summary(pred_df, config.top_k),
        "period": {
            "start": str(unique_dates.iloc[0].date()) if not unique_dates.empty else None,
            "end": str(unique_dates.iloc[-1].date()) if not unique_dates.empty else None,
            "trading_days": int(len(unique_dates)),
            "stock_count": int(pred_df["stock_code"].nunique()),
        },
        "strategy_config": {
            "split": config.split,
            "top_k": config.top_k,
            "max_positions": config.max_positions,
            "rebalance_every": config.rebalance_every,
            "stop_loss": config.stop_loss,
            "take_profit": config.take_profit,
            "max_hold_days": config.max_hold_days,
            "max_position_pct": config.max_position_pct,
            "min_score": config.min_score,
        },
    }
    return equity_curve, trades, summary


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(description="Ranker Top-K 專用回測")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--initial-cash", type=float, default=10_000_000)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--rebalance-every", type=int, default=DEFAULT_REBALANCE_EVERY)
    parser.add_argument("--stop-loss", type=float, default=0.07)
    parser.add_argument("--take-profit", type=float, default=0.12)
    parser.add_argument("--max-hold-days", type=int, default=20)
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument(
        "--min-score",
        type=float,
        default=1.8,
        help="最低 ranker score 門檻；預設不限制，因 score 未校準成報酬率",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="reports 輸出檔名前綴；預設 backtest_ranker_<split>",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.initial_cash <= 0:
        raise ValueError("--initial-cash 必須大於 0")
    if args.top_k <= 0:
        raise ValueError("--top-k 必須大於 0")
    if args.max_positions <= 0:
        raise ValueError("--max-positions 必須大於 0")
    if args.rebalance_every <= 0:
        raise ValueError("--rebalance-every 必須大於 0")
    if not 0 < args.max_position_pct <= 1:
        raise ValueError("--max-position-pct 必須介於 0 與 1")

    pred_df, checkpoint = build_ranker_prediction_frame(
        args.model_path,
        args.processed_dir,
        args.split,
    )
    config = RankerBacktestConfig(
        split=args.split,
        initial_cash=args.initial_cash,
        top_k=args.top_k,
        max_positions=args.max_positions,
        rebalance_every=args.rebalance_every,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        max_hold_days=args.max_hold_days,
        max_position_pct=args.max_position_pct,
        min_score=args.min_score,
    )
    equity_curve, trades, summary = run_ranker_backtest(pred_df, config)
    summary["model_path"] = str(args.model_path)
    summary["processed_dir"] = str(args.processed_dir)
    summary["checkpoint"] = {
        "model_name": checkpoint.get("model_name"),
        "epoch": checkpoint.get("epoch"),
        "target": checkpoint.get("target"),
        "target_mode": checkpoint.get("target_mode"),
        "window_mode": checkpoint.get("window_mode"),
        "sample_filters": checkpoint.get("sample_filters"),
        "target_config": checkpoint.get("target_config"),
        "evaluation_return": checkpoint.get("evaluation_return"),
        "train_splits": checkpoint.get("train_splits"),
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or f"backtest_ranker_{args.split}"
    pred_df.to_csv(REPORT_DIR / f"{prefix}_signals.csv", index=False, encoding="utf-8-sig")
    equity_curve.to_csv(
        REPORT_DIR / f"{prefix}_equity_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )
    trades.to_csv(REPORT_DIR / f"{prefix}_trades.csv", index=False, encoding="utf-8-sig")
    (REPORT_DIR / f"{prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n── Ranker Top-K 回測摘要 ──")
    print(f"模型：{args.model_path}")
    print(f"資料：{args.processed_dir} split={args.split}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n輸出目錄：{REPORT_DIR.relative_to(ROOT_DIR)}，前綴：{prefix}")


if __name__ == "__main__":
    main()
