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
    EXTRA_META_COLUMNS,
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
ENTRY_PRICE_MODES = ("predicted_low", "close_limit", "hybrid")
EXIT_PRICE_MODES = ("predicted_high", "close_limit", "market_on_exit")
EXECUTE_PROFILES = ("baseline", "conservative")


@dataclass(frozen=True)
class V5BacktestConfig:
    """Config for the V5 two-stage limit-order backtest."""

    split: str
    initial_cash: float
    top_k: int
    candidate_pool_size: int | None
    max_positions: int
    rebalance_every: int
    max_position_pct: float
    min_score: float | None
    buy_limit_offset_pct: float
    sell_limit_offset_pct: float
    entry_price_mode: str = "predicted_low"
    exit_price_mode: str = "predicted_high"
    exit_market_on_drop: bool = False
    hybrid_entry_max_rank: int = 2
    hybrid_entry_min_score: float | None = None
    hybrid_entry_min_market_breadth5: float | None = None
    hybrid_entry_min_market_ret20: float | None = None
    marketable_entry_offset_pct: float | None = None
    marketable_entry_max_rank: int = 0
    marketable_entry_min_score: float | None = None
    marketable_entry_max_vol20: float | None = None
    marketable_entry_max_range_pct: float | None = None
    marketable_entry_min_volume_percentile: float | None = None
    marketable_entry_min_market_breadth5: float | None = None
    marketable_entry_min_market_ret20: float | None = None
    min_expected_edge_pct: float = 0.0
    min_predicted_range_pct: float = 0.0
    min_vol_ma20: float = 0.0
    min_volume_percentile: float = 0.0
    max_entry_vol20: float | None = None
    min_market_breadth5: float | None = None
    min_market_ret20: float | None = None
    exclude_zero_volume: bool = False
    exclude_stale_close: bool = False
    stop_loss_pct: float | None = None
    take_profit_pct: float | None = None
    max_holding_days: int | None = None
    hold_pool_size: int | None = None
    max_rebalance_sells: int | None = None
    max_rebalance_buys: int | None = None
    execute_profile: str = "baseline"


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


def apply_execute_profile(args: argparse.Namespace) -> None:
    """Apply conservative execute-oriented defaults for comparable backtests."""

    if args.execute_profile != "conservative":
        return

    if args.min_score == 1.8:
        args.min_score = 0.8
    if args.candidate_pool_size is None:
        args.candidate_pool_size = 10
    if args.hold_pool_size is None:
        args.hold_pool_size = max(args.top_k, args.candidate_pool_size or args.top_k)
    if args.min_volume_percentile == 0.0:
        args.min_volume_percentile = 0.3
    if args.max_entry_vol20 is None:
        args.max_entry_vol20 = 0.04
    if args.max_rebalance_sells is None:
        args.max_rebalance_sells = 1
    if args.max_rebalance_buys is None:
        args.max_rebalance_buys = 1
    if args.max_position_pct == 0.20:
        args.max_position_pct = 0.15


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


def _finite_float(value: Any) -> float | None:
    """Convert a value to a finite float when possible."""

    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value_float):
        return None
    return value_float


def _parse_optional_date(value: str | None, arg_name: str) -> pd.Timestamp | None:
    """Parse an optional CLI date argument."""

    if value is None:
        return None
    try:
        return pd.Timestamp(value)
    except ValueError as exc:
        raise ValueError(f"{arg_name} must be a valid date, got {value!r}") from exc


def _filter_by_signal_date(
    frame: pd.DataFrame,
    *,
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
) -> pd.DataFrame:
    """Filter a signal-like frame by inclusive signal date."""

    if "date" not in frame.columns:
        if start_date is None and end_date is None:
            return frame
        raise ValueError("Cannot apply date filter because frame has no 'date' column")

    filtered = frame.copy()
    filtered["date"] = pd.to_datetime(filtered["date"])
    if start_date is not None:
        filtered = filtered[filtered["date"] >= start_date]
    if end_date is not None:
        filtered = filtered[filtered["date"] <= end_date]
    return filtered.reset_index(drop=True)


def _prediction_error_metrics(meta: pd.DataFrame) -> dict[str, float]:
    """Summarize Stage 2 prediction error and limit fillability."""

    if meta.empty:
        return {
            "samples": 0.0,
            "low_mae_pct": 0.0,
            "high_mae_pct": 0.0,
            "range_mae_pct": 0.0,
            "low_bias_pct": 0.0,
            "high_bias_pct": 0.0,
            "buy_limit_fill_rate": 0.0,
            "sell_limit_fill_rate": 0.0,
        }
    low_error = meta["pred_next_low_return"].astype(float) - meta["next_low_return"].astype(float)
    high_error = meta["pred_next_high_return"].astype(float) - meta["next_high_return"].astype(float)
    return {
        "samples": float(len(meta)),
        "low_mae_pct": float(low_error.abs().mean()),
        "high_mae_pct": float(high_error.abs().mean()),
        "range_mae_pct": float(pd.concat([low_error.abs(), high_error.abs()]).mean()),
        "low_bias_pct": float(low_error.mean()),
        "high_bias_pct": float(high_error.mean()),
        "buy_limit_fill_rate": float(meta["stage2_buy_fillable"].mean()),
        "sell_limit_fill_rate": float(meta["stage2_sell_fillable"].mean()),
    }


def _estimate_stage2_bias(
    pred: np.ndarray,
    data_meta: pd.DataFrame,
    split: str,
) -> dict[str, Any]:
    """Estimate additive return-space bias as pred - true."""

    true_low = data_meta["next_low_return"].to_numpy(dtype=float)
    true_high = data_meta["next_high_return"].to_numpy(dtype=float)
    low_error = pred[:, 0].astype(float) - true_low
    high_error = pred[:, 1].astype(float) - true_high
    return {
        "method": "bias_subtraction",
        "source_split": split,
        "samples": int(len(data_meta)),
        "low_bias_pct": float(np.mean(low_error)) if len(low_error) else 0.0,
        "high_bias_pct": float(np.mean(high_error)) if len(high_error) else 0.0,
    }


def _apply_stage2_calibration(
    pred: np.ndarray,
    calibration: dict[str, Any] | None,
    strength: float,
) -> np.ndarray:
    """Subtract estimated Stage 2 bias from predicted low/high returns."""

    if not calibration:
        return pred
    calibrated = pred.astype(float).copy()
    low_bias = float(calibration.get("low_bias_pct", 0.0))
    high_bias = float(calibration.get("high_bias_pct", 0.0))
    calibrated[:, 0] = calibrated[:, 0] - strength * low_bias
    calibrated[:, 1] = calibrated[:, 1] - strength * high_bias
    return np.sort(calibrated, axis=1)


def build_price_prediction_frame(
    model_path: Path,
    processed_dir: Path,
    split: str,
    batch_size: int,
    target_clip: float | None,
    limit_stocks: int,
    calibration_split: str | None = None,
    manual_low_bias_pct: float | None = None,
    manual_high_bias_pct: float | None = None,
    calibration_strength: float = 1.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the Stage 2 checkpoint and predict historical next-day ranges."""

    if split not in {"train", "val", "test"}:
        raise ValueError("--split must be train, val, or test")
    if calibration_split is not None and calibration_split not in {"train", "val", "test"}:
        raise ValueError("--stage2-calibration-split must be train, val, or test")
    if calibration_strength < 0:
        raise ValueError("--stage2-calibration-strength must be non-negative")
    if (manual_low_bias_pct is None) ^ (manual_high_bias_pct is None):
        raise ValueError("manual Stage 2 calibration requires both low and high bias values")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_price_checkpoint(model_path, device)
    checkpoint = dict(checkpoint)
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

    calibration: dict[str, Any] | None = None
    if manual_low_bias_pct is not None and manual_high_bias_pct is not None:
        calibration = {
            "method": "manual_bias_subtraction",
            "source_split": "manual",
            "samples": None,
            "low_bias_pct": float(manual_low_bias_pct),
            "high_bias_pct": float(manual_high_bias_pct),
        }
    elif calibration_split is not None:
        calibration_data = data_by_split[calibration_split]
        calibration_pred = predict_arrays(model, calibration_data, device, batch_size)
        calibration = _estimate_stage2_bias(
            calibration_pred,
            calibration_data.meta,
            calibration_split,
        )

    raw_pred = pred.copy()
    pred = _apply_stage2_calibration(pred, calibration, calibration_strength)

    meta = data.meta.copy()
    if meta.empty:
        return meta, checkpoint

    meta["date"] = pd.to_datetime(meta["date"])
    meta["next_date"] = pd.to_datetime(meta["next_date"])
    meta["stock_code"] = meta["stock_code"].astype(str)
    meta["raw_pred_next_low_return"] = raw_pred[:, 0]
    meta["raw_pred_next_high_return"] = raw_pred[:, 1]
    meta["raw_pred_next_low"] = meta["close"].astype(float) * (1.0 + raw_pred[:, 0])
    meta["raw_pred_next_high"] = meta["close"].astype(float) * (1.0 + raw_pred[:, 1])
    meta["pred_next_low_return"] = pred[:, 0]
    meta["pred_next_high_return"] = pred[:, 1]
    meta["pred_next_low"] = meta["close"].astype(float) * (1.0 + pred[:, 0])
    meta["pred_next_high"] = meta["close"].astype(float) * (1.0 + pred[:, 1])
    meta["stage2_calibrated"] = calibration is not None
    meta["stage2_buy_fillable"] = (
        meta["true_next_low"].astype(float) <= meta["pred_next_low"].astype(float)
    )
    meta["stage2_sell_fillable"] = (
        meta["true_next_high"].astype(float) >= meta["pred_next_high"].astype(float)
    )
    checkpoint["stage2_calibration"] = (
        {
            **calibration,
            "strength": float(calibration_strength),
            "target_split_metrics_after_calibration": _prediction_error_metrics(meta),
        }
        if calibration is not None
        else None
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
        "raw_pred_next_low_return",
        "raw_pred_next_high_return",
        "raw_pred_next_low",
        "raw_pred_next_high",
        "pred_next_low_return",
        "pred_next_high_return",
        "pred_next_low",
        "pred_next_high",
        "stage2_calibrated",
        "stage2_buy_fillable",
        "stage2_sell_fillable",
        *EXTRA_META_COLUMNS,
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


def _row_float(row: Any, name: str) -> float | None:
    """Read a finite float from an object row."""

    if isinstance(row, pd.Series):
        return _series_float(row, name)
    value = getattr(row, name, None)
    if value is None:
        return None
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value_float):
        return None
    return value_float


def _series_float(row: pd.Series, name: str) -> float | None:
    """Read a finite float from a Series-like row."""

    value = row.get(name)
    if value is None:
        return None
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value_float):
        return None
    return value_float


def _has_active_trade_gates(config: V5BacktestConfig) -> bool:
    """Return whether any optional V5.5 trade gate is active."""

    return (
        config.min_expected_edge_pct > 0
        or config.min_predicted_range_pct > 0
        or config.min_vol_ma20 > 0
        or config.min_volume_percentile > 0
        or config.max_entry_vol20 is not None
        or config.min_market_breadth5 is not None
        or config.min_market_ret20 is not None
        or config.exclude_zero_volume
        or config.exclude_stale_close
    )


def _trade_gate_reasons(row: pd.Series, config: V5BacktestConfig) -> list[str]:
    """Return rejection reasons for one candidate under V5.5 trade gates."""

    reasons: list[str] = []
    pred_low = _series_float(row, "pred_next_low")
    pred_high = _series_float(row, "pred_next_high")
    close = _series_float(row, "close")

    if config.min_expected_edge_pct > 0:
        if pred_low is None or pred_high is None or pred_low <= 0:
            reasons.append("missing_expected_edge")
        else:
            entry_reference = _entry_reference_price(row, config)[0]
            if entry_reference is None:
                reasons.append("missing_expected_edge")
                return reasons
            buy_offset, _ = _entry_limit_offset_pct(row, config)
            buy_limit = _limit_from_prediction(
                entry_reference,
                "BUY",
                buy_offset,
            )
            after_cost_edge = (
                pred_high / buy_limit
                - 1.0
                - BUY_FEE_RATE
                - SELL_FEE_RATE
                - SELL_TAX_RATE
            )
            if after_cost_edge < config.min_expected_edge_pct:
                reasons.append("low_expected_edge")

    if config.min_predicted_range_pct > 0:
        if pred_low is None or pred_high is None or close is None or close <= 0:
            reasons.append("missing_predicted_range")
        else:
            predicted_range = (pred_high - pred_low) / close
            if predicted_range < config.min_predicted_range_pct:
                reasons.append("narrow_predicted_range")

    if config.min_vol_ma20 > 0:
        vol_ma20 = _series_float(row, "vol_ma20")
        if vol_ma20 is None or vol_ma20 < config.min_vol_ma20:
            reasons.append("low_vol_ma20")

    if config.min_volume_percentile > 0:
        volume_percentile = _series_float(row, "vol_ratio_pct")
        if volume_percentile is None or volume_percentile < config.min_volume_percentile:
            reasons.append("low_volume_percentile")

    if config.max_entry_vol20 is not None:
        vol20 = _series_float(row, "vol20")
        if vol20 is None or vol20 > config.max_entry_vol20:
            reasons.append("high_entry_vol20")

    if config.min_market_breadth5 is not None:
        breadth = _series_float(row, "market_breadth5")
        if breadth is None or breadth < config.min_market_breadth5:
            reasons.append("weak_market_breadth5")

    if config.min_market_ret20 is not None:
        market_ret20 = _series_float(row, "market_ret20")
        if market_ret20 is None or market_ret20 < config.min_market_ret20:
            reasons.append("weak_market_ret20")

    if config.exclude_zero_volume:
        zero_volume = _series_float(row, "zero_volume_flag")
        if zero_volume is not None and zero_volume >= 0.5:
            reasons.append("zero_volume")

    if config.exclude_stale_close:
        stale_close = _series_float(row, "stale_close_flag")
        if stale_close is not None and stale_close >= 0.5:
            reasons.append("stale_close")

    return reasons


def _use_hybrid_close_entry(row: Any, config: V5BacktestConfig) -> bool:
    """Return whether hybrid entry should use close-limit instead of predicted-low."""

    rank = _row_float(row, "rank")
    score = _row_float(row, "score")
    breadth = _row_float(row, "market_breadth5")
    market_ret20 = _row_float(row, "market_ret20")

    rank_ok = (
        config.hybrid_entry_max_rank > 0
        and rank is not None
        and rank <= config.hybrid_entry_max_rank
    )
    score_ok = (
        config.hybrid_entry_min_score is not None
        and score is not None
        and score >= config.hybrid_entry_min_score
    )
    if not rank_ok and not score_ok:
        return False
    if (
        config.hybrid_entry_min_market_breadth5 is not None
        and (breadth is None or breadth < config.hybrid_entry_min_market_breadth5)
    ):
        return False
    if (
        config.hybrid_entry_min_market_ret20 is not None
        and (market_ret20 is None or market_ret20 < config.hybrid_entry_min_market_ret20)
    ):
        return False
    return True


def _use_marketable_entry(row: Any, config: V5BacktestConfig) -> bool:
    """Return whether a BUY candidate should use a marketable offset."""

    if config.marketable_entry_offset_pct is None:
        return False

    rank = _row_float(row, "rank")
    score = _row_float(row, "score")
    vol20 = _row_float(row, "vol20")
    range_pct = _row_float(row, "range_pct")
    volume_percentile = _row_float(row, "vol_ratio_pct")
    breadth = _row_float(row, "market_breadth5")
    market_ret20 = _row_float(row, "market_ret20")

    rank_ok = (
        config.marketable_entry_max_rank > 0
        and rank is not None
        and rank <= config.marketable_entry_max_rank
    )
    score_ok = (
        config.marketable_entry_min_score is not None
        and score is not None
        and score >= config.marketable_entry_min_score
    )
    if not rank_ok and not score_ok:
        return False
    if (
        config.marketable_entry_max_vol20 is not None
        and (vol20 is None or vol20 > config.marketable_entry_max_vol20)
    ):
        return False
    if (
        config.marketable_entry_max_range_pct is not None
        and (range_pct is None or range_pct > config.marketable_entry_max_range_pct)
    ):
        return False
    if (
        config.marketable_entry_min_volume_percentile is not None
        and (
            volume_percentile is None
            or volume_percentile < config.marketable_entry_min_volume_percentile
        )
    ):
        return False
    if (
        config.marketable_entry_min_market_breadth5 is not None
        and (breadth is None or breadth < config.marketable_entry_min_market_breadth5)
    ):
        return False
    if (
        config.marketable_entry_min_market_ret20 is not None
        and (market_ret20 is None or market_ret20 < config.marketable_entry_min_market_ret20)
    ):
        return False
    return True


def _entry_limit_offset_pct(row: Any, config: V5BacktestConfig) -> tuple[float, bool]:
    """Return the BUY offset for one candidate and whether it is conditional."""

    if _use_marketable_entry(row, config):
        return float(config.marketable_entry_offset_pct), True
    return config.buy_limit_offset_pct, False


def _entry_reference_price(row: Any, config: V5BacktestConfig) -> tuple[float | None, str]:
    """Return the buy reference price and price-mode label."""

    if config.entry_price_mode == "predicted_low":
        return _row_float(row, "pred_next_low"), "predicted_low"
    if config.entry_price_mode == "close_limit":
        return _row_float(row, "close"), "close_limit"
    if config.entry_price_mode == "hybrid":
        if _use_hybrid_close_entry(row, config):
            return _row_float(row, "close"), "hybrid_close"
        return _row_float(row, "pred_next_low"), "hybrid_predicted_low"
    raise ValueError(f"Unsupported entry price mode: {config.entry_price_mode}")


def _exit_reference_price(
    row: Any | None,
    reason: str,
    config: V5BacktestConfig,
) -> tuple[float | None, str, bool]:
    """Return sell reference price, price-mode label, and whether it is market-like."""

    if row is None:
        return None, config.exit_price_mode, False
    effective_mode = config.exit_price_mode
    if config.exit_market_on_drop and reason == "dropped_from_topk":
        effective_mode = "market_on_exit"

    if effective_mode == "predicted_high":
        return _row_float(row, "pred_next_high"), "predicted_high", False
    if effective_mode == "close_limit":
        return _row_float(row, "close"), "close_limit", False
    if effective_mode == "market_on_exit":
        return _row_float(row, "true_next_close"), "market_on_exit", True
    raise ValueError(f"Unsupported exit price mode: {effective_mode}")


def _apply_trade_gates(
    target_df: pd.DataFrame,
    config: V5BacktestConfig,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Filter target candidates with optional V5.5 trade gates."""

    if target_df.empty or not _has_active_trade_gates(config):
        return target_df, {}

    keep_indices: list[Any] = []
    reason_counts: dict[str, int] = {}
    for index, row in target_df.iterrows():
        reasons = _trade_gate_reasons(row, config)
        if not reasons:
            keep_indices.append(index)
            continue
        for reason in reasons:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

    return target_df.loc[keep_indices].copy(), reason_counts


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
        "price_mode": None,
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
    true_high = getattr(row, "true_next_high", None) if row is not None else None
    reference_price, price_mode, is_market = _exit_reference_price(row, reason, config)

    if reference_price is None or not math.isfinite(float(reference_price)):
        order.update(
            {
                "filled": False,
                "shares": position.shares,
                "limit_price": None,
                "price_mode": price_mode,
            }
        )
        return 0.0, order, None

    if is_market:
        limit_price = float(reference_price)
        execution_price = limit_price
        filled = True
    else:
        limit_price = _limit_from_prediction(
            float(reference_price),
            "SELL",
            config.sell_limit_offset_pct,
        )
        execution_price = limit_price
        filled = (
            true_high is not None
            and math.isfinite(float(true_high))
            and float(true_high) >= limit_price
        )
    order.update(
        {
            "filled": bool(filled),
            "shares": position.shares,
            "limit_price": None if is_market else round(limit_price, 4),
            "price_mode": price_mode,
        }
    )
    if not filled:
        return 0.0, order, None

    gross = position.shares * execution_price
    costs = gross * (SELL_FEE_RATE + SELL_TAX_RATE)
    proceeds = gross - costs
    pnl = proceeds - position.shares * position.avg_cost
    trade = {
        **order,
        "date": next_date,
        "price": round(execution_price, 4),
        "amount": round(proceeds, 2),
        "pnl": round(pnl, 2),
        "entry_signal_date": position.entry_signal_date,
        "entry_fill_date": position.entry_fill_date,
        "entry_rank": position.entry_rank,
        "entry_score": round(position.entry_score, 6),
    }
    return proceeds, order, trade


def _protective_exit_order(
    signal_date: pd.Timestamp,
    stock_code: str,
    position: V5Position,
    row: Any | None,
    day_index: int,
    config: V5BacktestConfig,
) -> tuple[float, dict[str, Any], dict[str, Any]] | None:
    """Evaluate stop-loss, take-profit, and max-holding exits."""

    if row is None:
        return None

    next_date = _as_timestamp(getattr(row, "next_date", signal_date))
    true_low = _finite_float(getattr(row, "true_next_low", None))
    true_high = _finite_float(getattr(row, "true_next_high", None))
    true_close = _finite_float(getattr(row, "true_next_close", None))

    reason: str | None = None
    price_mode: str | None = None
    execution_price: float | None = None
    limit_price: float | None = None

    if config.stop_loss_pct is not None:
        stop_price = position.avg_cost * (1.0 - config.stop_loss_pct)
        if true_low is not None and true_low <= stop_price:
            reason = "stop_loss"
            price_mode = "stop_loss"
            execution_price = stop_price
            limit_price = stop_price

    if reason is None and config.take_profit_pct is not None:
        take_price = position.avg_cost * (1.0 + config.take_profit_pct)
        if true_high is not None and true_high >= take_price:
            reason = "take_profit"
            price_mode = "take_profit"
            execution_price = take_price
            limit_price = take_price

    holding_days = day_index - position.entry_day_index
    if (
        reason is None
        and config.max_holding_days is not None
        and holding_days >= config.max_holding_days
        and true_close is not None
    ):
        reason = "max_holding_period"
        price_mode = "market_on_exit"
        execution_price = true_close
        limit_price = None

    if reason is None or execution_price is None:
        return None

    order = _order_base(signal_date, next_date, stock_code, "SELL", reason, row)
    order.update(
        {
            "filled": True,
            "shares": position.shares,
            "limit_price": None if limit_price is None else round(limit_price, 4),
            "price_mode": price_mode,
        }
    )

    gross = position.shares * execution_price
    costs = gross * (SELL_FEE_RATE + SELL_TAX_RATE)
    proceeds = gross - costs
    pnl = proceeds - position.shares * position.avg_cost
    trade = {
        **order,
        "date": next_date,
        "price": round(execution_price, 4),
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
    true_low = getattr(row, "true_next_low", None)
    reference_price, price_mode = _entry_reference_price(row, config)
    buy_offset, marketable_entry = _entry_limit_offset_pct(row, config)
    if marketable_entry:
        price_mode = f"{price_mode}_marketable"

    if reference_price is None or not math.isfinite(float(reference_price)):
        order.update(
            {"filled": False, "shares": 0, "limit_price": None, "price_mode": price_mode}
        )
        return cash, None, order, None

    limit_price = _limit_from_prediction(
        float(reference_price),
        "BUY",
        buy_offset,
    )
    if limit_price <= 0:
        order.update(
            {"filled": False, "shares": 0, "limit_price": None, "price_mode": price_mode}
        )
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
            "price_mode": price_mode,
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
        try:
            next_close_float = float(next_close)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(next_close_float):
            continue
        last_prices[str(row.stock_code)] = next_close_float


def _rebalance_sell_priority(row: Any | None, position: V5Position) -> tuple[int, float, int]:
    """Prioritize low-turnover sells: missing rows, then weak score / worse rank."""

    if row is None:
        return (0, float("-inf"), 0)
    score = _finite_float(getattr(row, "score", None))
    rank = getattr(row, "rank", None)
    try:
        rank_int = int(rank)
    except (TypeError, ValueError):
        rank_int = 0
    return (1, score if score is not None else float("-inf"), -rank_int)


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
    gate_stats: dict[str, Any] = {
        "active": _has_active_trade_gates(config),
        "candidate_rows": 0,
        "passed_rows": 0,
        "rejected_rows": 0,
        "reason_counts": {},
    }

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
        candidate_pool_size = max(
            config.top_k,
            config.candidate_pool_size or config.top_k,
            config.hold_pool_size or config.top_k,
        )
        target_df = day_df.head(min(candidate_pool_size, len(day_df)))
        if config.min_score is not None:
            target_df = target_df[target_df["score"] >= config.min_score]
        pre_gate_count = int(len(target_df))
        target_df, gate_reason_counts = _apply_trade_gates(target_df, config)
        passed_count = int(len(target_df))
        target_df = target_df.sort_values("rank")
        hold_pool_size = max(config.top_k, config.hold_pool_size or config.top_k)
        keep_df = target_df.head(hold_pool_size)
        buy_target_df = target_df.head(config.top_k)
        gate_stats["candidate_rows"] += pre_gate_count
        gate_stats["passed_rows"] += passed_count
        gate_stats["selected_rows"] = int(gate_stats.get("selected_rows", 0)) + int(
            len(buy_target_df)
        )
        gate_stats["keep_rows"] = int(gate_stats.get("keep_rows", 0)) + int(
            len(keep_df)
        )
        gate_stats["rejected_rows"] += pre_gate_count - passed_count
        for reason, count in gate_reason_counts.items():
            reason_counts = gate_stats["reason_counts"]
            reason_counts[reason] = int(reason_counts.get(reason, 0)) + int(count)
        target_codes = set(buy_target_df["stock_code"].astype(str).tolist())
        keep_codes = set(keep_df["stock_code"].astype(str).tolist())

        protective_exited_codes: set[str] = set()
        for stock_code, position in list(positions.items()):
            protective_result = _protective_exit_order(
                signal_date,
                stock_code,
                position,
                day_lookup.get(stock_code),
                day_index,
                config,
            )
            if protective_result is None:
                continue
            proceeds, order, trade = protective_result
            order_rows.append(order)
            cash += proceeds
            trade_rows.append(trade)
            positions.pop(stock_code)
            protective_exited_codes.add(stock_code)

        if do_rebalance:
            sell_candidates = [
                (stock_code, position, day_lookup.get(stock_code))
                for stock_code, position in list(positions.items())
                if stock_code not in keep_codes
            ]
            sell_candidates.sort(
                key=lambda item: _rebalance_sell_priority(item[2], item[1])
            )
            if config.max_rebalance_sells is not None:
                sell_candidates = sell_candidates[: config.max_rebalance_sells]
            for stock_code, position, row in sell_candidates:
                if stock_code in keep_codes:
                    continue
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
            buy_candidates = buy_target_df[
                ~buy_target_df["stock_code"].astype(str).isin(
                    set(positions.keys()) | protective_exited_codes
                )
            ].sort_values("rank")
            if config.max_rebalance_buys is not None:
                buy_candidates = buy_candidates.head(config.max_rebalance_buys)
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
                "keep_count": len(keep_codes),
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
                "price_mode": "final_close",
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
    summary = build_summary(signal_df, equity_curve, orders, trades, config, gate_stats)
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
            "market_sell_orders": 0,
            "missing_stage2_orders": 0,
        }

    buy = orders[orders["side"] == "BUY"]
    sell = orders[orders["side"] == "SELL"]
    market_sell = (
        sell[sell["price_mode"].astype(str) == "market_on_exit"]
        if "price_mode" in sell.columns
        else pd.DataFrame()
    )
    known_market_modes = {"market_on_exit"}
    known_threshold_modes = {"stop_loss", "take_profit"}
    if "price_mode" in orders.columns:
        missing = orders[
            orders["limit_price"].isna()
            & ~orders["price_mode"].astype(str).isin(
                known_market_modes | known_threshold_modes
            )
        ]
    else:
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
        "market_sell_orders": int(len(market_sell)),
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
    gate_stats: dict[str, Any] | None = None,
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
        "trade_gate_summary": gate_stats
        or {
            "active": False,
            "candidate_rows": 0,
            "passed_rows": 0,
            "selected_rows": 0,
            "keep_rows": 0,
            "rejected_rows": 0,
            "reason_counts": {},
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
            "execute_profile": config.execute_profile,
            "top_k": config.top_k,
            "candidate_pool_size": config.candidate_pool_size,
            "hold_pool_size": config.hold_pool_size,
            "max_positions": config.max_positions,
            "rebalance_every": config.rebalance_every,
            "max_rebalance_sells": config.max_rebalance_sells,
            "max_rebalance_buys": config.max_rebalance_buys,
            "max_position_pct": config.max_position_pct,
            "min_score": config.min_score,
            "buy_limit_offset_pct": config.buy_limit_offset_pct,
            "sell_limit_offset_pct": config.sell_limit_offset_pct,
            "entry_price_mode": config.entry_price_mode,
            "exit_price_mode": config.exit_price_mode,
            "exit_market_on_drop": config.exit_market_on_drop,
            "hybrid_entry_max_rank": config.hybrid_entry_max_rank,
            "hybrid_entry_min_score": config.hybrid_entry_min_score,
            "hybrid_entry_min_market_breadth5": config.hybrid_entry_min_market_breadth5,
            "hybrid_entry_min_market_ret20": config.hybrid_entry_min_market_ret20,
            "marketable_entry_offset_pct": config.marketable_entry_offset_pct,
            "marketable_entry_max_rank": config.marketable_entry_max_rank,
            "marketable_entry_min_score": config.marketable_entry_min_score,
            "marketable_entry_max_vol20": config.marketable_entry_max_vol20,
            "marketable_entry_max_range_pct": config.marketable_entry_max_range_pct,
            "marketable_entry_min_volume_percentile": (
                config.marketable_entry_min_volume_percentile
            ),
            "marketable_entry_min_market_breadth5": (
                config.marketable_entry_min_market_breadth5
            ),
            "marketable_entry_min_market_ret20": (
                config.marketable_entry_min_market_ret20
            ),
            "min_expected_edge_pct": config.min_expected_edge_pct,
            "min_predicted_range_pct": config.min_predicted_range_pct,
            "min_vol_ma20": config.min_vol_ma20,
            "min_volume_percentile": config.min_volume_percentile,
            "max_entry_vol20": config.max_entry_vol20,
            "min_market_breadth5": config.min_market_breadth5,
            "min_market_ret20": config.min_market_ret20,
            "exclude_zero_volume": config.exclude_zero_volume,
            "exclude_stale_close": config.exclude_stale_close,
            "stop_loss_pct": config.stop_loss_pct,
            "take_profit_pct": config.take_profit_pct,
            "max_holding_days": config.max_holding_days,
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
    parser.add_argument(
        "--signals-csv",
        type=Path,
        default=None,
        help="Use an existing merged V5 signals CSV instead of running model inference.",
    )
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--price-processed-dir", type=Path, default=PRICE_PROCESSED_DIR)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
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
    parser.add_argument(
        "--max-rebalance-sells",
        type=int,
        default=None,
        help="Low-turnover guard: maximum rebalance sells per signal day.",
    )
    parser.add_argument(
        "--max-rebalance-buys",
        type=int,
        default=None,
        help="Low-turnover guard: maximum rebalance buys per signal day.",
    )
    parser.add_argument(
        "--execute-profile",
        choices=EXECUTE_PROFILES,
        default="baseline",
        help="Named backtest profile; conservative enables low-turnover guards.",
    )
    parser.add_argument("--max-position-pct", type=float, default=0.20)
    parser.add_argument("--min-score", type=float, default=1.8)
    parser.add_argument("--buy-limit-offset-pct", type=float, default=0.0)
    parser.add_argument("--sell-limit-offset-pct", type=float, default=0.0)
    parser.add_argument(
        "--entry-price-mode",
        choices=ENTRY_PRICE_MODES,
        default="predicted_low",
        help="V5.6.1 entry policy: predicted low, previous close limit, or hybrid.",
    )
    parser.add_argument(
        "--exit-price-mode",
        choices=EXIT_PRICE_MODES,
        default="predicted_high",
        help="V5.6.1 exit policy: predicted high, previous close limit, or next close.",
    )
    parser.add_argument(
        "--exit-market-on-drop",
        action="store_true",
        help="Use next-close market-like exits when a held stock drops out of Top-K.",
    )
    parser.add_argument(
        "--hybrid-entry-max-rank",
        type=int,
        default=2,
        help="Hybrid entry uses close-limit for ranks up to this value.",
    )
    parser.add_argument(
        "--hybrid-entry-min-score",
        type=float,
        default=None,
        help="Hybrid entry also uses close-limit when score is at least this value.",
    )
    parser.add_argument(
        "--hybrid-entry-min-market-breadth5",
        type=float,
        default=None,
        help="Optional market-breadth floor for hybrid close-limit entries.",
    )
    parser.add_argument(
        "--hybrid-entry-min-market-ret20",
        type=float,
        default=None,
        help="Optional market 20-day return floor for hybrid close-limit entries.",
    )
    parser.add_argument(
        "--marketable-entry-offset-pct",
        type=float,
        default=None,
        help="Conditional BUY offset used only when marketable-entry rules pass.",
    )
    parser.add_argument(
        "--marketable-entry-max-rank",
        type=int,
        default=0,
        help="Enable conditional marketable entry for ranks up to this value.",
    )
    parser.add_argument(
        "--marketable-entry-min-score",
        type=float,
        default=None,
        help="Enable conditional marketable entry when score is at least this value.",
    )
    parser.add_argument(
        "--marketable-entry-max-vol20",
        type=float,
        default=None,
        help="Optional vol20 cap for conditional marketable entry.",
    )
    parser.add_argument(
        "--marketable-entry-max-range-pct",
        type=float,
        default=None,
        help="Optional range_pct cap for conditional marketable entry.",
    )
    parser.add_argument(
        "--marketable-entry-min-volume-percentile",
        type=float,
        default=None,
        help="Optional vol_ratio_pct floor for conditional marketable entry.",
    )
    parser.add_argument(
        "--marketable-entry-min-market-breadth5",
        type=float,
        default=None,
        help="Optional market breadth floor for conditional marketable entry.",
    )
    parser.add_argument(
        "--marketable-entry-min-market-ret20",
        type=float,
        default=None,
        help="Optional market 20-day return floor for conditional marketable entry.",
    )
    parser.add_argument(
        "--min-expected-edge-pct",
        type=float,
        default=0.0,
        help="V5.5 gate: minimum predicted high/buy-limit edge after costs.",
    )
    parser.add_argument(
        "--min-predicted-range-pct",
        type=float,
        default=0.0,
        help="V5.5 gate: minimum predicted high-low range divided by close.",
    )
    parser.add_argument(
        "--min-vol-ma20",
        type=float,
        default=0.0,
        help="V5.5 gate: minimum 20-day average capacity.",
    )
    parser.add_argument(
        "--min-volume-percentile",
        type=float,
        default=0.0,
        help="V5.5 gate: minimum same-day vol_ratio percentile from V5.4 features.",
    )
    parser.add_argument(
        "--max-entry-vol20",
        type=float,
        default=None,
        help="V5.5 gate: maximum 20-day return volatility for new targets.",
    )
    parser.add_argument(
        "--min-market-breadth5",
        type=float,
        default=None,
        help="V5.5 gate: minimum V5.4 5-day market breadth.",
    )
    parser.add_argument(
        "--min-market-ret20",
        type=float,
        default=None,
        help="V5.5 gate: minimum V5.4 20-day market return.",
    )
    parser.add_argument(
        "--exclude-zero-volume",
        action="store_true",
        help="V5.5 gate: reject candidates with zero-volume flag.",
    )
    parser.add_argument(
        "--exclude-stale-close",
        action="store_true",
        help="V5.5 gate: reject candidates with stale-close flag.",
    )
    parser.add_argument(
        "--stop-loss-pct",
        type=float,
        default=None,
        help="Protective exit: sell if next low falls this fraction below average cost.",
    )
    parser.add_argument(
        "--take-profit-pct",
        type=float,
        default=None,
        help="Protective exit: sell if next high rises this fraction above average cost.",
    )
    parser.add_argument(
        "--max-holding-days",
        type=int,
        default=None,
        help="Protective exit: sell at next close after this many signal days.",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--target-clip", type=float, default=None)
    parser.add_argument("--limit-stocks", type=int, default=0)
    parser.add_argument(
        "--start-date",
        default=None,
        help="Inclusive signal-date filter for focused window backtests.",
    )
    parser.add_argument(
        "--end-date",
        default=None,
        help="Inclusive signal-date filter for focused window backtests.",
    )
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
    if args.stop_loss_pct is not None and args.stop_loss_pct <= 0:
        raise ValueError("--stop-loss-pct must be greater than 0")
    if args.take_profit_pct is not None and args.take_profit_pct <= 0:
        raise ValueError("--take-profit-pct must be greater than 0")
    if args.max_holding_days is not None and args.max_holding_days <= 0:
        raise ValueError("--max-holding-days must be greater than 0")
    if args.min_market_breadth5 is not None and not 0 <= args.min_market_breadth5 <= 1:
        raise ValueError("--min-market-breadth5 must be between 0 and 1")
    if args.hybrid_entry_max_rank < 0:
        raise ValueError("--hybrid-entry-max-rank must be non-negative")
    if (
        args.hybrid_entry_min_market_breadth5 is not None
        and not 0 <= args.hybrid_entry_min_market_breadth5 <= 1
    ):
        raise ValueError("--hybrid-entry-min-market-breadth5 must be between 0 and 1")
    if (
        args.marketable_entry_offset_pct is not None
        and args.marketable_entry_offset_pct < args.buy_limit_offset_pct
    ):
        raise ValueError(
            "--marketable-entry-offset-pct must be greater than or equal to "
            "--buy-limit-offset-pct"
        )
    if args.marketable_entry_max_rank < 0:
        raise ValueError("--marketable-entry-max-rank must be non-negative")
    if (
        args.marketable_entry_offset_pct is not None
        and args.marketable_entry_max_rank <= 0
        and args.marketable_entry_min_score is None
    ):
        raise ValueError(
            "--marketable-entry-offset-pct requires --marketable-entry-max-rank "
            "or --marketable-entry-min-score"
        )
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
    start_date = _parse_optional_date(args.start_date, "--start-date")
    end_date = _parse_optional_date(args.end_date, "--end-date")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("--start-date must be on or before --end-date")

    if args.signals_csv is not None:
        signal_df = pd.read_csv(args.signals_csv, low_memory=False)
        rank_checkpoint: dict[str, Any] = {}
        price_checkpoint: dict[str, Any] = {}
        price_df = pd.DataFrame()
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
    raw_signal_rows = int(len(signal_df))
    raw_signal_days = int(pd.to_datetime(signal_df["date"]).nunique())
    signal_df = _filter_by_signal_date(
        signal_df,
        start_date=start_date,
        end_date=end_date,
    )
    if signal_df.empty:
        raise ValueError("No signal rows remain after applying the date filter")
    if args.signals_csv is not None:
        stage2_output_df = signal_df.copy()
    else:
        stage2_output_df = _filter_by_signal_date(
            price_df,
            start_date=start_date,
            end_date=end_date,
        )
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
        marketable_entry_offset_pct=args.marketable_entry_offset_pct,
        marketable_entry_max_rank=args.marketable_entry_max_rank,
        marketable_entry_min_score=args.marketable_entry_min_score,
        marketable_entry_max_vol20=args.marketable_entry_max_vol20,
        marketable_entry_max_range_pct=args.marketable_entry_max_range_pct,
        marketable_entry_min_volume_percentile=(
            args.marketable_entry_min_volume_percentile
        ),
        marketable_entry_min_market_breadth5=args.marketable_entry_min_market_breadth5,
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
        execute_profile=args.execute_profile,
    )
    equity_curve, orders, trades, summary = run_v5_backtest(signal_df, config)
    if args.signals_csv is None:
        summary["model_paths"] = {
            "ranker": str(args.ranker_model_path),
            "price_range": str(args.price_model_path),
        }
        summary["processed_dirs"] = {
            "ranker": str(args.processed_dir),
            "price_range": str(args.price_processed_dir),
        }
    else:
        summary["model_paths"] = {
            "ranker": None,
            "price_range": None,
        }
        summary["processed_dirs"] = {
            "ranker": None,
            "price_range": None,
        }
    summary["source_signals_csv"] = None if args.signals_csv is None else str(args.signals_csv)
    summary["date_filter"] = {
        "start_date": None if start_date is None else start_date.date().isoformat(),
        "end_date": None if end_date is None else end_date.date().isoformat(),
        "raw_signal_rows": raw_signal_rows,
        "raw_signal_days": raw_signal_days,
        "filtered_signal_rows": int(len(signal_df)),
        "filtered_signal_days": int(signal_df["date"].nunique()),
    }
    summary["checkpoints"] = {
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
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    prefix = args.output_prefix
    signal_df.to_csv(REPORT_DIR / f"{prefix}_signals.csv", index=False, encoding="utf-8-sig")
    stage2_output_df.to_csv(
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
