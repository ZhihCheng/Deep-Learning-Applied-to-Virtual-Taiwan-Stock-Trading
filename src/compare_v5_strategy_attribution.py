"""
Compare two V5 strategy runs at signal, order, and trade attribution levels.

The script is intended for post-backtest research: it compares Top-K selection,
BUY fill quality, and closed-trade PnL between two already-generated report
prefixes. It does not run model inference or backtests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DEFAULT_NUMERIC_COLUMNS = [
    "future_return",
    "target_return",
    "score",
    "rank",
    "pred_next_low_return",
    "pred_next_high_return",
    "stage2_buy_fillable",
    "stage2_sell_fillable",
    "capacity",
    "vol_ma20",
    "vol_ratio",
    "ret5",
    "ret20",
    "vol20",
    "max_dd20",
    "market_ret5",
    "market_ret20",
    "market_vol20",
    "market_breadth5",
    "market_breadth20",
    "rel_ret20",
    "vol_ratio_pct",
    "range_pct",
    "zero_volume_flag",
    "stale_close_flag",
    "buy_ordered",
    "buy_filled",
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


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Return JSON-safe records for a dataframe."""

    return df.replace({np.nan: None}).to_dict(orient="records")


def stock_code_series(series: pd.Series) -> pd.Series:
    """Normalize stock codes for cross-report joins."""

    return series.astype(str).str.replace(r"\.0$", "", regex=True)


def add_key(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    """Add normalized join keys to a dataframe."""

    result = df.copy()
    result[date_column] = pd.to_datetime(result[date_column])
    result["stock_code"] = stock_code_series(result["stock_code"])
    result["key_date"] = result[date_column].dt.strftime("%Y-%m-%d")
    result["strategy_key"] = result["key_date"] + "|" + result["stock_code"]
    return result


def load_signals(path: Path, strategy: str, top_k: int) -> pd.DataFrame:
    """Load and normalize Top-K signal rows for one strategy."""

    df = pd.read_csv(path, low_memory=False)
    required = {"date", "stock_code", "rank"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df = add_key(df, "date")
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce")
    top = df[df["rank"] <= top_k].copy()
    top["strategy"] = strategy
    return top


def load_orders(path: Path, strategy: str) -> pd.DataFrame:
    """Load and normalize order rows for one strategy."""

    df = pd.read_csv(path, low_memory=False)
    required = {"signal_date", "stock_code", "side", "filled"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df = add_key(df, "signal_date")
    df["strategy"] = strategy
    df["filled"] = df["filled"].astype(str).str.lower().isin({"true", "1", "yes"})
    return df


def load_trades(path: Path, strategy: str) -> pd.DataFrame:
    """Load and normalize trade rows for one strategy."""

    df = pd.read_csv(path, low_memory=False)
    required = {"signal_date", "stock_code", "side", "pnl"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    df = add_key(df, "signal_date")
    df["strategy"] = strategy
    df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
    if "date" in df.columns:
        df["trade_date"] = pd.to_datetime(df["date"])
    return df


def load_summary(path: Path, strategy: str) -> dict[str, Any]:
    """Load a compact strategy summary from a backtest summary JSON."""

    summary = json.loads(path.read_text(encoding="utf-8"))
    strategy_block = summary.get("strategy", {})
    order_block = summary.get("limit_order_summary", {})
    signal_block = summary.get("signal_summary", {})
    period_block = summary.get("period", {})
    config_block = summary.get("strategy_config", {})
    return {
        "strategy": strategy,
        "total_return": strategy_block.get("total_return"),
        "annual_return": strategy_block.get("annual_return"),
        "max_drawdown": strategy_block.get("max_drawdown"),
        "sharpe_ratio": strategy_block.get("sharpe_ratio"),
        "trade_count": strategy_block.get("trade_count"),
        "closed_trade_count": strategy_block.get("closed_trade_count"),
        "win_rate": strategy_block.get("win_rate"),
        "buy_orders": order_block.get("buy_orders"),
        "buy_fill_rate": order_block.get("buy_fill_rate"),
        "sell_orders": order_block.get("sell_orders"),
        "sell_fill_rate": order_block.get("sell_fill_rate"),
        "market_sell_orders": order_block.get("market_sell_orders", 0),
        "daily_topk_future_return": signal_block.get("daily_topk_future_return"),
        "daily_topk_excess_future_return": signal_block.get(
            "daily_topk_excess_future_return"
        ),
        "daily_topk_excess_win_rate": signal_block.get(
            "daily_topk_excess_win_rate"
        ),
        "start": period_block.get("start"),
        "end": period_block.get("end"),
        "top_k": config_block.get("top_k"),
        "min_score": config_block.get("min_score"),
        "entry_price_mode": config_block.get("entry_price_mode"),
        "buy_limit_offset_pct": config_block.get("buy_limit_offset_pct"),
        "take_profit_pct": config_block.get("take_profit_pct"),
        "max_entry_vol20": config_block.get("max_entry_vol20"),
        "marketable_entry_offset_pct": config_block.get(
            "marketable_entry_offset_pct"
        ),
        "marketable_entry_min_score": config_block.get("marketable_entry_min_score"),
        "marketable_entry_min_market_ret20": config_block.get(
            "marketable_entry_min_market_ret20"
        ),
    }


def buy_status_from_orders(orders: pd.DataFrame) -> pd.DataFrame:
    """Aggregate BUY order status by signal date and stock."""

    buys = orders[orders["side"].str.upper() == "BUY"].copy()
    if buys.empty:
        return pd.DataFrame(
            columns=[
                "strategy_key",
                "buy_ordered",
                "buy_filled",
                "buy_order_count",
                "buy_price_modes",
                "buy_reasons",
            ]
        )

    optional_columns = {
        "price_mode": "buy_price_modes",
        "reason": "buy_reasons",
    }
    aggregations: dict[str, Any] = {
        "buy_ordered": ("side", lambda value: True),
        "buy_filled": ("filled", "max"),
        "buy_order_count": ("side", "size"),
    }
    for source, target in optional_columns.items():
        if source in buys.columns:
            aggregations[target] = (
                source,
                lambda values: "|".join(sorted(set(values.dropna().astype(str)))),
            )

    return buys.groupby("strategy_key", as_index=False).agg(**aggregations)


def attach_buy_status(top: pd.DataFrame, orders: pd.DataFrame) -> pd.DataFrame:
    """Attach BUY order/fill status to Top-K signal rows."""

    status = buy_status_from_orders(orders)
    result = top.merge(status, on="strategy_key", how="left")
    result["buy_ordered"] = result["buy_ordered"].fillna(False).astype(bool)
    result["buy_filled"] = result["buy_filled"].fillna(False).astype(bool)
    result["buy_order_count"] = result["buy_order_count"].fillna(0).astype(int)
    result["decision_status"] = np.select(
        [
            result["buy_filled"],
            result["buy_ordered"] & ~result["buy_filled"],
        ],
        ["buy_filled", "buy_unfilled"],
        default="topk_not_ordered",
    )
    return result


def aggregate_numeric(
    df: pd.DataFrame,
    group_cols: list[str],
    numeric_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Aggregate common numeric diagnostics by group."""

    if df.empty:
        return pd.DataFrame(columns=group_cols)

    numeric_cols = numeric_cols or DEFAULT_NUMERIC_COLUMNS
    rows: list[dict[str, Any]] = []
    for group_values, group in df.groupby(group_cols, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        row = dict(zip(group_cols, group_values, strict=True))
        row["rows"] = int(len(group))
        date_col = "date" if "date" in group.columns else "signal_date"
        if date_col in group.columns:
            row["days"] = int(pd.to_datetime(group[date_col]).nunique())
        for column in numeric_cols:
            if column not in group.columns:
                continue
            values = pd.to_numeric(group[column], errors="coerce")
            if values.notna().any():
                row[f"mean_{column}"] = float(values.mean())
        if "future_return" in group.columns:
            returns = pd.to_numeric(group["future_return"], errors="coerce")
            row["future_return_win_rate"] = float((returns > 0).mean())
        if "buy_ordered" in group.columns:
            ordered = group["buy_ordered"].astype(bool)
            row["buy_order_rate"] = float(ordered.mean())
        if "buy_filled" in group.columns:
            filled = group["buy_filled"].astype(bool)
            row["topk_fill_rate"] = float(filled.mean())
        rows.append(row)
    return pd.DataFrame(rows)


def build_topk_comparison(
    left_top: pd.DataFrame,
    right_top: pd.DataFrame,
    left_orders: pd.DataFrame,
    right_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build Top-K overlap details, daily overlap, and group summaries."""

    left = attach_buy_status(left_top, left_orders)
    right = attach_buy_status(right_top, right_orders)
    left_keys = set(left["strategy_key"])
    right_keys = set(right["strategy_key"])
    left["selection_group"] = np.where(
        left["strategy_key"].isin(right_keys), "both", "left_only"
    )
    right["selection_group"] = np.where(
        right["strategy_key"].isin(left_keys), "both", "right_only"
    )
    detail = pd.concat([left, right], ignore_index=True, sort=False)

    daily_rows: list[dict[str, Any]] = []
    all_dates = sorted(set(left["key_date"]) | set(right["key_date"]))
    for key_date in all_dates:
        left_set = set(left.loc[left["key_date"] == key_date, "stock_code"])
        right_set = set(right.loc[right["key_date"] == key_date, "stock_code"])
        overlap = left_set & right_set
        daily_rows.append(
            {
                "date": key_date,
                "left_count": len(left_set),
                "right_count": len(right_set),
                "overlap_count": len(overlap),
                "left_only_count": len(left_set - right_set),
                "right_only_count": len(right_set - left_set),
                "overlap_rate_vs_left": (
                    None if not left_set else len(overlap) / len(left_set)
                ),
                "overlap_rate_vs_right": (
                    None if not right_set else len(overlap) / len(right_set)
                ),
            }
        )
    daily = pd.DataFrame(daily_rows)
    group_summary = aggregate_numeric(detail, ["strategy", "selection_group"])
    return detail, daily, group_summary


def build_buy_order_quality(
    signals: pd.DataFrame,
    orders: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize BUY order quality after attaching signal features."""

    buys = orders[orders["side"].str.upper() == "BUY"].copy()
    if buys.empty:
        return pd.DataFrame()

    signal_features = [
        "strategy_key",
        "future_return",
        "target_return",
        "vol20",
        "range_pct",
        "vol_ratio_pct",
        "market_ret20",
        "market_breadth5",
        "stage2_buy_fillable",
        "stage2_sell_fillable",
    ]
    existing = [column for column in signal_features if column in signals.columns]
    buys = buys.merge(signals[existing], on="strategy_key", how="left")
    group_cols = ["strategy", "filled"]
    if "price_mode" in buys.columns:
        group_cols.append("price_mode")
    return aggregate_numeric(buys, group_cols)


def build_closed_pnl_summary(trades: pd.DataFrame) -> pd.DataFrame:
    """Summarize realized PnL for closed SELL trades."""

    sells = trades[trades["side"].str.upper() == "SELL"].copy()
    if sells.empty:
        return pd.DataFrame()

    group_cols = ["strategy", "reason"]
    if "price_mode" in sells.columns:
        group_cols.append("price_mode")
    rows: list[dict[str, Any]] = []
    for group_values, group in sells.groupby(group_cols, dropna=False):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        pnl = pd.to_numeric(group["pnl"], errors="coerce")
        row = dict(zip(group_cols, group_values, strict=True))
        row["rows"] = int(len(group))
        row["total_pnl"] = float(pnl.sum())
        row["mean_pnl"] = float(pnl.mean())
        row["win_rate"] = float((pnl > 0).mean())
        row["mean_entry_rank"] = float(
            pd.to_numeric(group.get("entry_rank"), errors="coerce").mean()
        )
        row["mean_entry_score"] = float(
            pd.to_numeric(group.get("entry_score"), errors="coerce").mean()
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_closed_trade_detail(trades: pd.DataFrame) -> pd.DataFrame:
    """Return sorted closed SELL trade rows with high-signal columns."""

    sells = trades[trades["side"].str.upper() == "SELL"].copy()
    if sells.empty:
        return pd.DataFrame()
    columns = [
        "strategy",
        "signal_date",
        "next_date",
        "trade_date",
        "stock_code",
        "reason",
        "price_mode",
        "rank",
        "score",
        "entry_signal_date",
        "entry_fill_date",
        "entry_rank",
        "entry_score",
        "shares",
        "price",
        "amount",
        "pnl",
    ]
    existing = [column for column in columns if column in sells.columns]
    return sells[existing].sort_values(["strategy", "pnl"], ascending=[True, True])


def build_feature_gap(topk_group_summary: pd.DataFrame) -> pd.DataFrame:
    """Create a compact wide table for left/right-only feature differences."""

    if topk_group_summary.empty:
        return pd.DataFrame()

    feature_cols = [
        column
        for column in topk_group_summary.columns
        if column.startswith("mean_") or column.endswith("_rate")
    ]
    rows: list[dict[str, Any]] = []
    for feature in feature_cols:
        for group_name in ("both", "left_only", "right_only"):
            group = topk_group_summary[
                topk_group_summary["selection_group"] == group_name
            ]
            if group.empty:
                continue
            row: dict[str, Any] = {"feature": feature, "selection_group": group_name}
            for _, item in group.iterrows():
                row[str(item["strategy"])] = item.get(feature)
            rows.append(row)
    return pd.DataFrame(rows)


def compare(args: argparse.Namespace) -> dict[str, Any]:
    """Run a full strategy attribution comparison."""

    left_signals = load_signals(args.left_signals, args.left_name, args.top_k)
    right_signals = load_signals(args.right_signals, args.right_name, args.top_k)
    left_orders = load_orders(args.left_orders, args.left_name)
    right_orders = load_orders(args.right_orders, args.right_name)
    left_trades = load_trades(args.left_trades, args.left_name)
    right_trades = load_trades(args.right_trades, args.right_name)

    topk_detail, overlap_by_date, topk_group_summary = build_topk_comparison(
        left_signals,
        right_signals,
        left_orders,
        right_orders,
    )
    all_signals = pd.concat([left_signals, right_signals], ignore_index=True, sort=False)
    all_orders = pd.concat([left_orders, right_orders], ignore_index=True, sort=False)
    all_trades = pd.concat([left_trades, right_trades], ignore_index=True, sort=False)

    strategy_summary = pd.DataFrame(
        [
            load_summary(args.left_summary, args.left_name),
            load_summary(args.right_summary, args.right_name),
        ]
    )
    buy_order_quality = build_buy_order_quality(all_signals, all_orders)
    closed_pnl_by_reason = build_closed_pnl_summary(all_trades)
    closed_trade_detail = build_closed_trade_detail(all_trades)
    feature_gap = build_feature_gap(topk_group_summary)

    outputs = {
        "strategy_summary": strategy_summary,
        "topk_overlap_by_date": overlap_by_date,
        "topk_group_summary": topk_group_summary,
        "buy_order_quality": buy_order_quality,
        "closed_pnl_by_reason": closed_pnl_by_reason,
        "closed_trade_detail": closed_trade_detail,
        "feature_gap": feature_gap,
        "topk_detail": topk_detail,
    }
    prefix = args.output_prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(
            prefix.parent / f"{prefix.name}_{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    report = {
        "report": "v5_strategy_attribution_comparison",
        "left_name": args.left_name,
        "right_name": args.right_name,
        "top_k": args.top_k,
        "inputs": {
            "left_signals": str(args.left_signals),
            "right_signals": str(args.right_signals),
            "left_orders": str(args.left_orders),
            "right_orders": str(args.right_orders),
            "left_trades": str(args.left_trades),
            "right_trades": str(args.right_trades),
            "left_summary": str(args.left_summary),
            "right_summary": str(args.right_summary),
        },
        "tables": {
            name: records(frame if name != "topk_detail" else frame.head(200))
            for name, frame in outputs.items()
        },
    }
    summary_path = prefix.parent / f"{prefix.name}_summary.json"
    summary_path.write_text(
        json.dumps(json_safe(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="Compare two V5 strategy report sets",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--left-name", default="left")
    parser.add_argument("--right-name", default="right")
    parser.add_argument("--left-signals", type=Path, required=True)
    parser.add_argument("--right-signals", type=Path, required=True)
    parser.add_argument("--left-orders", type=Path, required=True)
    parser.add_argument("--right-orders", type=Path, required=True)
    parser.add_argument("--left-trades", type=Path, required=True)
    parser.add_argument("--right-trades", type=Path, required=True)
    parser.add_argument("--left-summary", type=Path, required=True)
    parser.add_argument("--right-summary", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("reports/v5_strategy_compare"),
    )
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.top_k <= 0:
        raise ValueError("--top-k must be greater than 0")
    report = compare(args)
    print(json.dumps(report["tables"]["strategy_summary"], ensure_ascii=False, indent=2))
    print("Strategy attribution comparison written.")


if __name__ == "__main__":
    main()
