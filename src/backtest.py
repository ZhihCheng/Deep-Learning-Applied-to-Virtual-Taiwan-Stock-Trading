"""
Phase 4：模型訊號回測
===================
載入 models/<model>_best.pt，對 test split 產生每日 Buy/Hold/Sell 機率，
並支援 argmax baseline 與 ranking + 風控策略回測。

用法：
    python src/backtest.py
    python src/backtest.py --strategy rank --initial-cash 10000000 --max-positions 5
    python src/backtest.py --model lstm --model-path models/lstm_best.pt --strategy argmax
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
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from train import (
    DEFAULT_MODEL_NAME,
    FEATURE_COLS,
    WINDOW_SIZE,
    get_model_path,
    load_model_checkpoint,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed"
REPORT_DIR = ROOT_DIR / "reports"

LOT_SIZE = 1000
BUY_FEE_RATE = 0.001425
SELL_FEE_RATE = 0.001425
SELL_TAX_RATE = 0.003
TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class StrategyConfig:
    """Parameters for the ranking strategy."""

    strategy: str
    max_positions: int
    buy_score_threshold: float
    sell_score_threshold: float
    min_prob_buy: float
    sell_prob_threshold: float
    stop_loss: float
    take_profit: float
    max_hold_days: int
    max_position_pct: float
    top_k: int


@dataclass
class Position:
    """目前持倉狀態。"""

    shares: int
    avg_cost: float
    entry_date: pd.Timestamp


def load_model(
    device: torch.device,
    model_name: str,
    model_path: Path,
) -> torch.nn.Module:
    """載入已訓練模型權重。"""
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型檔：{model_path}")

    return load_model_checkpoint(model_path, device, model_name)


def build_prediction_frame(
    device: torch.device,
    model_name: str,
    model_path: Path,
) -> pd.DataFrame:
    """對 test split 建立每日模型預測表。"""
    parquet_files = sorted(
        path for path in PROCESSED_DIR.glob("*.parquet")
        if path.name != "class_weights.json"
    )
    if not parquet_files:
        raise FileNotFoundError(f"找不到 processed parquet：{PROCESSED_DIR}")

    model = load_model(device, model_name, model_path)
    rows: list[dict[str, Any]] = []

    for path in tqdm(parquet_files, desc="產生訊號", unit="支", ncols=80):
        df = pd.read_parquet(path).sort_values("date").reset_index(drop=True)
        scaler = StandardScaler()
        train_mask = df["split"] == "train"
        scaler.fit(df.loc[train_mask, FEATURE_COLS].to_numpy())
        features = scaler.transform(df[FEATURE_COLS].to_numpy())

        sequences: list[np.ndarray] = []
        metadata: list[dict[str, Any]] = []
        for idx in range(WINDOW_SIZE, len(df)):
            if df.loc[idx, "split"] != "test":
                continue

            sequences.append(features[idx - WINDOW_SIZE: idx])
            metadata.append({
                "date": pd.Timestamp(df.loc[idx, "date"]),
                "stock_code": str(df.loc[idx, "stock_code_id"]),
                "close": float(df.loc[idx, "close"]),
                "label": int(df.loc[idx, "label"]),
                "future_return": float(df.loc[idx, "future_return"]),
            })

        if not sequences:
            continue

        X = torch.tensor(np.stack(sequences), dtype=torch.float32, device=device)
        with torch.no_grad():
            probs = torch.softmax(model(X), dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

        for meta, pred, prob in zip(metadata, preds, probs):
            rows.append({
                **meta,
                "pred": int(pred),
                "prob_sell": float(prob[0]),
                "prob_hold": float(prob[1]),
                "prob_buy": float(prob[2]),
                "score": float(prob[2] - prob[0]),
            })

    pred_df = pd.DataFrame(rows).sort_values(["date", "stock_code"]).reset_index(drop=True)
    if pred_df.empty:
        raise ValueError("沒有產生任何 test split 訊號")
    return pred_df


def calculate_metrics(equity_curve: pd.DataFrame, initial_cash: float) -> dict[str, float]:
    """計算回測績效指標。"""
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


def benchmark_buy_and_hold(pred_df: pd.DataFrame, initial_cash: float) -> pd.DataFrame:
    """建立等權重 Buy & Hold 基準，不含交易成本。"""
    close_matrix = pred_df.pivot(index="date", columns="stock_code", values="close").sort_index()
    close_matrix = close_matrix.ffill().dropna(axis=1, how="all")
    normalized = close_matrix.divide(close_matrix.iloc[0])
    benchmark_equity = normalized.mean(axis=1) * initial_cash
    return pd.DataFrame({
        "date": benchmark_equity.index,
        "benchmark_equity": benchmark_equity.to_numpy(),
    })


def run_backtest(
    pred_df: pd.DataFrame,
    initial_cash: float,
    config: StrategyConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """執行策略回測。"""
    cash = float(initial_cash)
    positions: dict[str, Position] = {}
    last_prices: dict[str, float] = {}
    equity_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []

    if "score" not in pred_df.columns:
        pred_df = pred_df.copy()
        pred_df["score"] = pred_df["prob_buy"] - pred_df["prob_sell"]

    for date, day_df in pred_df.groupby("date", sort=True):
        day_df = day_df.sort_values(["score", "prob_buy"], ascending=False)
        day_lookup = {str(row.stock_code): row for row in day_df.itertuples(index=False)}
        for row in day_df.itertuples(index=False):
            last_prices[row.stock_code] = float(row.close)

        # Sell：argmax baseline 使用 pred==Sell；rank 策略加入停損停利與分數轉弱出場。
        sell_reasons: dict[str, str] = {}
        if config.strategy == "argmax":
            sell_codes = set(day_df.loc[day_df["pred"] == 0, "stock_code"])
            sell_reasons = {
                stock_code: "model_sell"
                for stock_code in sorted(sell_codes & positions.keys())
            }
        else:
            for stock_code, position in list(positions.items()):
                row = day_lookup.get(stock_code)
                price = last_prices.get(stock_code, position.avg_cost)
                current_return = price / position.avg_cost - 1
                held_days = max((pd.Timestamp(date) - position.entry_date).days, 0)

                if current_return <= -abs(config.stop_loss):
                    sell_reasons[stock_code] = "stop_loss"
                elif current_return >= config.take_profit:
                    sell_reasons[stock_code] = "take_profit"
                elif held_days >= config.max_hold_days:
                    sell_reasons[stock_code] = "max_hold_days"
                elif row is not None and float(row.prob_sell) >= config.sell_prob_threshold:
                    sell_reasons[stock_code] = "high_sell_prob"
                elif row is not None and float(row.score) <= config.sell_score_threshold:
                    sell_reasons[stock_code] = "weak_score"

        for stock_code, reason in sell_reasons.items():
            position = positions.pop(stock_code)
            price = last_prices[stock_code]
            gross = position.shares * price
            cost = gross * (SELL_FEE_RATE + SELL_TAX_RATE)
            proceeds = gross - cost
            pnl = proceeds - position.shares * position.avg_cost
            cash += proceeds
            trade_rows.append({
                "date": date,
                "stock_code": stock_code,
                "side": "SELL",
                "shares": position.shares,
                "price": price,
                "amount": round(proceeds, 2),
                "pnl": round(pnl, 2),
                "reason": reason,
            })

        equity_before_buy = cash + sum(
            position.shares * last_prices.get(stock_code, position.avg_cost)
            for stock_code, position in positions.items()
        )

        # Buy：argmax baseline 買 pred==Buy；rank 策略買分數最高且達門檻者。
        available_slots = config.max_positions - len(positions)
        buy_universe = day_df[~day_df["stock_code"].isin(positions)]
        if config.strategy == "argmax":
            buy_candidates = buy_universe[buy_universe["pred"] == 2].sort_values(
                "prob_buy",
                ascending=False,
            )
        else:
            buy_candidates = buy_universe.head(config.top_k)
            buy_candidates = buy_candidates[
                (buy_candidates["score"] >= config.buy_score_threshold)
                & (buy_candidates["prob_buy"] >= config.min_prob_buy)
            ]
        buy_candidates = buy_candidates.head(max(available_slots, 0))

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
            cost = gross * BUY_FEE_RATE
            cash -= gross + cost
            positions[row.stock_code] = Position(
                shares=shares,
                avg_cost=(gross + cost) / shares,
                entry_date=date,
            )
            trade_rows.append({
                "date": date,
                "stock_code": row.stock_code,
                "side": "BUY",
                "shares": shares,
                "price": float(row.close),
                "amount": round(gross + cost, 2),
                "pnl": 0.0,
                "reason": "model_buy" if config.strategy == "argmax" else "rank_buy",
            })

        holdings_value = sum(
            position.shares * last_prices.get(stock_code, position.avg_cost)
            for stock_code, position in positions.items()
        )
        equity_rows.append({
            "date": date,
            "cash": round(cash, 2),
            "holdings_value": round(holdings_value, 2),
            "equity": round(cash + holdings_value, 2),
            "positions": len(positions),
        })

    # 期末出清，讓策略報酬可與現金基準比較。
    final_date = pd.Timestamp(pred_df["date"].max())
    for stock_code, position in list(positions.items()):
        price = last_prices.get(stock_code, position.avg_cost)
        gross = position.shares * price
        cost = gross * (SELL_FEE_RATE + SELL_TAX_RATE)
        proceeds = gross - cost
        pnl = proceeds - position.shares * position.avg_cost
        cash += proceeds
        positions.pop(stock_code)
        trade_rows.append({
            "date": final_date,
            "stock_code": stock_code,
            "side": "SELL",
            "shares": position.shares,
            "price": price,
            "amount": round(proceeds, 2),
            "pnl": round(pnl, 2),
            "reason": "final_liquidation",
        })

    if equity_rows:
        equity_rows[-1]["cash"] = round(cash, 2)
        equity_rows[-1]["holdings_value"] = 0.0
        equity_rows[-1]["equity"] = round(cash, 2)
        equity_rows[-1]["positions"] = 0

    equity_curve = pd.DataFrame(equity_rows)
    trades = pd.DataFrame(trade_rows)
    metrics = calculate_metrics(equity_curve, initial_cash)

    closed_trades = trades[trades["side"] == "SELL"] if not trades.empty else pd.DataFrame()
    metrics.update({
        "initial_cash": round(float(initial_cash), 2),
        "final_equity": round(float(equity_curve["equity"].iloc[-1]), 2),
        "max_positions": config.max_positions,
        "trade_count": int(len(trades)),
        "closed_trade_count": int(len(closed_trades)),
        "win_rate": round(float((closed_trades["pnl"] > 0).mean()), 6)
        if not closed_trades.empty else 0.0,
    })

    benchmark = benchmark_buy_and_hold(pred_df, initial_cash)
    benchmark_metrics = calculate_metrics(
        benchmark.rename(columns={"benchmark_equity": "equity"}),
        initial_cash,
    )
    summary = {
        "strategy": metrics,
        "strategy_config": {
            "strategy": config.strategy,
            "buy_score_threshold": config.buy_score_threshold,
            "sell_score_threshold": config.sell_score_threshold,
            "min_prob_buy": config.min_prob_buy,
            "sell_prob_threshold": config.sell_prob_threshold,
            "stop_loss": config.stop_loss,
            "take_profit": config.take_profit,
            "max_hold_days": config.max_hold_days,
            "max_position_pct": config.max_position_pct,
            "top_k": config.top_k,
        },
        "buy_and_hold_equal_weight": benchmark_metrics,
        "signal_counts": {
            str(k): int(v)
            for k, v in pred_df["pred"].value_counts().sort_index().items()
        },
        "score_summary": {
            "mean": round(float(pred_df["score"].mean()), 6),
            "median": round(float(pred_df["score"].median()), 6),
            "p90": round(float(pred_df["score"].quantile(0.9)), 6),
            "p95": round(float(pred_df["score"].quantile(0.95)), 6),
        },
    }
    return equity_curve, trades, summary


def main() -> None:
    """CLI 入口。"""
    parser = argparse.ArgumentParser(description="Phase 4 模型策略回測")
    parser.add_argument("--model", choices=["attn_gru", "lstm"], default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--strategy", choices=["rank", "argmax"], default="rank")
    parser.add_argument("--initial-cash", type=float, default=10_000_000)
    parser.add_argument("--max-positions", type=int, default=5)
    parser.add_argument("--buy-score-threshold", type=float, default=0.03)
    parser.add_argument("--sell-score-threshold", type=float, default=-0.05)
    parser.add_argument("--min-prob-buy", type=float, default=0.34)
    parser.add_argument("--sell-prob-threshold", type=float, default=0.45)
    parser.add_argument("--stop-loss", type=float, default=0.07)
    parser.add_argument("--take-profit", type=float, default=0.12)
    parser.add_argument("--max-hold-days", type=int, default=20)
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument(
        "--output-prefix",
        type=str,
        default=None,
        help="reports 輸出檔名前綴；預設為 backtest_<model>_<strategy>",
    )
    args = parser.parse_args()

    if args.initial_cash <= 0:
        raise ValueError("--initial-cash 必須大於 0")
    if args.max_positions <= 0:
        raise ValueError("--max-positions 必須大於 0")
    if not 0 < args.max_position_pct <= 1:
        raise ValueError("--max-position-pct 必須介於 0 與 1")
    if args.top_k <= 0:
        raise ValueError("--top-k 必須大於 0")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = args.model_path or get_model_path(args.model)
    pred_df = build_prediction_frame(device, args.model, model_path)
    config = StrategyConfig(
        strategy=args.strategy,
        max_positions=args.max_positions,
        buy_score_threshold=args.buy_score_threshold,
        sell_score_threshold=args.sell_score_threshold,
        min_prob_buy=args.min_prob_buy,
        sell_prob_threshold=args.sell_prob_threshold,
        stop_loss=args.stop_loss,
        take_profit=args.take_profit,
        max_hold_days=args.max_hold_days,
        max_position_pct=args.max_position_pct,
        top_k=args.top_k,
    )
    equity_curve, trades, summary = run_backtest(
        pred_df=pred_df,
        initial_cash=args.initial_cash,
        config=config,
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix or f"backtest_{args.model}_{args.strategy}"
    pred_df.to_csv(REPORT_DIR / f"{prefix}_signals.csv", index=False, encoding="utf-8-sig")
    equity_curve.to_csv(REPORT_DIR / f"{prefix}_equity_curve.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(REPORT_DIR / f"{prefix}_trades.csv", index=False, encoding="utf-8-sig")
    (REPORT_DIR / f"{prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n── Phase 4 回測摘要 ──")
    print(f"模型：{args.model} ({model_path})")
    print(f"策略：{args.strategy}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n輸出目錄：{REPORT_DIR.relative_to(ROOT_DIR)}，前綴：{prefix}")


if __name__ == "__main__":
    main()
