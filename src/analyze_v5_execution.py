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

from backtest_v5_two_stage import REPORT_DIR, _limit_from_prediction  # noqa: E402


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


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert a dataframe to JSON-safe records."""

    cleaned = df.replace({np.nan: None})
    return cleaned.to_dict(orient="records")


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
            "mean_score": float(group["score"].mean()),
            "mean_rank": float(group["rank"].mean()),
            "mean_vol20": float(group["vol20"].mean()) if "vol20" in group.columns else None,
            "mean_range_pct": (
                float(group["range_pct"].mean()) if "range_pct" in group.columns else None
            ),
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
            "vol20",
            "range_pct",
            "vol_ratio_pct",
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


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    """Build diagnostics and write report tables."""

    signals = pd.read_csv(args.signals, low_memory=False)
    orders = pd.read_csv(args.orders, low_memory=False)
    trades = pd.read_csv(args.trades, low_memory=False)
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
    ).reset_index()

    orders = _numeric(
        orders.copy(),
        ["rank", "score", "limit_price", "true_next_close", "shares"],
    )
    orders["filled"] = _to_bool(orders["filled"])
    buy_orders = orders[orders["side"] == "BUY"].copy()
    top_keys = top[
        ["date", "stock_code", "future_return", "score", "rank", "stage2_buy_fillable"]
    ].copy()
    buy_join = buy_orders.merge(
        top_keys,
        left_on=["signal_date", "stock_code"],
        right_on=["date", "stock_code"],
        how="left",
        suffixes=("", "_signal"),
    )
    buy_orders_by_fill = buy_join.groupby("filled").agg(
        rows=("stock_code", "size"),
        mean_future_return=("future_return", "mean"),
        median_future_return=("future_return", "median"),
        future_return_win_rate=("future_return", lambda item: (item > 0).mean()),
        mean_score=("score_signal", "mean"),
        mean_rank=("rank_signal", "mean"),
    ).reset_index()

    sell_rows = trades[trades["side"] == "SELL"].copy()
    sell_rows = _numeric(sell_rows, ["pnl", "entry_rank", "entry_score"])
    closed_pnl_by_reason = sell_rows.groupby("reason").agg(
        rows=("pnl", "size"),
        total_pnl=("pnl", "sum"),
        mean_pnl=("pnl", "mean"),
        win_rate=("pnl", lambda item: (item > 0).mean()),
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
        "buy_orders_by_fill": buy_orders_by_fill,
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
        "top_k": args.top_k,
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
    parser.add_argument("--top-k", type=int, default=5)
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
