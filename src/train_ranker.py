"""
Train a future-return ranker for top-k stock selection.

The classification baseline predicts Sell/Hold/Buy for each stock in isolation.
This script trains a daily cross-sectional ranking objective, which better
matches the trading task: "pick the best K stocks from the target universe
each day". V5.2 adds target modes that can align Stage 1 with trading costs
and downside risk instead of ranking only by raw future_return. V5.6.1 adds
execution-aware targets that only reward returns a configured next-day entry
policy could realistically fill.

Usage:
    python src/train_ranker.py
    python src/train_ranker.py --evaluate
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from train import (  # noqa: E402
    CNNGRUAttentionClassifier,
    FEATURE_COLS as _V2_FEATURE_COLS,
    WINDOW_SIZE,
)

# V4 feature support: import lazily to avoid hard dependency
def _load_feature_cols(feature_version: str) -> list[str]:
    """Return feature column list for the requested feature version."""
    if feature_version in {"v4", "v54"}:
        try:
            if feature_version == "v54":
                from feature_engineer_v4 import FEATURE_COLS_V54 as _V54_COLS  # noqa: E402
                return list(_V54_COLS)
            from feature_engineer_v4 import FEATURE_COLS as _V4_COLS  # noqa: E402
            return list(_V4_COLS)
        except ImportError as exc:
            raise ImportError(
                "feature_engineer_v4.py not found in src/; "
                "run with --feature-version v2 for the classic 12-feature set"
            ) from exc
    # default v2
    return list(_V2_FEATURE_COLS)

FEATURE_COLS = _V2_FEATURE_COLS  # default; overridden in train() / evaluate() via args

PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4_1000"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
DEFAULT_MODEL_PATH = MODEL_DIR / "v5_stage1_ranker_1000_current.pt"
DEFAULT_HISTORY_PATH = MODEL_DIR / "v5_stage1_ranker_1000_current_history.json"
DEFAULT_PREDICTIONS_PATH = REPORT_DIR / "v5_stage1_ranker_1000_current_test_predictions.csv"
DEFAULT_SUMMARY_PATH = REPORT_DIR / "v5_stage1_ranker_1000_current_summary.json"

SEED = 42
DEFAULT_EPOCHS = 60
DEFAULT_PATIENCE = 10
DEFAULT_LR = 1e-3
DEFAULT_TARGET_TEMPERATURE = 0.03
DEFAULT_REGRESSION_WEIGHT = 0.2
DEFAULT_PAIRWISE_WEIGHT = 0.2
DEFAULT_PAIRWISE_GAP = 0.005
DEFAULT_TOP_K = 5
DEFAULT_TARGET_MODE = "future_return"
TARGET_MODES = (
    "future_return",
    "relative_return",
    "after_cost",
    "relative_after_cost",
    "risk_adjusted_return",
    "relative_risk_adjusted",
    "execution_return",
    "relative_execution_return",
    "execution_risk_adjusted",
    "relative_execution_risk_adjusted",
    "realized_path_return",
    "relative_realized_path_return",
    "rank_future_return",
    "rank_after_cost",
    "rank_risk_adjusted",
    "rank_execution_return",
    "rank_execution_risk_adjusted",
    "rank_realized_path_return",
)
DEFAULT_WINDOW_MODE = "current_day"
WINDOW_MODES = ("previous_day", "current_day")
DEFAULT_MIN_CAPACITY = 0.0
DEFAULT_MIN_VOL_MA20 = 0.0
DEFAULT_TARGET_COST_RATE = 0.001425 + 0.001425 + 0.003
DEFAULT_DOWNSIDE_PENALTY = 0.5
DEFAULT_VOLATILITY_PENALTY = 0.0
DEFAULT_EXECUTION_ENTRY_OFFSET_PCT = 0.0
DEFAULT_REALIZED_PATH_HORIZON_DAYS = 5
DEFAULT_REALIZED_PATH_TAKE_PROFIT_PCT = 0.02
DEFAULT_REALIZED_PATH_STOP_LOSS_PCT = 0.0
EARLY_STOP_METRICS = (
    "topk_excess_return",
    "topk_excess_win_rate",
    "long_short_spread",
    "spearman_ic",
    "precision_at_k",
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DailyGroup:
    """One cross-sectional training/evaluation group for a trading day."""

    date: str
    split: str
    codes: list[str]
    close: np.ndarray
    X: np.ndarray
    y: np.ndarray
    future_return: np.ndarray


@dataclass(frozen=True)
class RankingConfig:
    """Training objective configuration."""

    top_k: int
    target_temperature: float
    regression_weight: float
    pairwise_weight: float
    pairwise_gap: float


def build_ranker_model(feature_cols: list[str] | None = None) -> torch.nn.Module:
    """Build the compact CNN + BiGRU + Attention ranker.

    Args:
        feature_cols: feature column list; if None uses V2 defaults.
                      The input_size of the first layer is inferred from len(feature_cols).
    """
    n_features = len(feature_cols) if feature_cols else len(_V2_FEATURE_COLS)
    return CNNGRUAttentionClassifier(input_size=n_features, n_classes=1)


def parse_splits(values: list[str]) -> tuple[str, ...]:
    """Validate split names from CLI args."""

    valid = {"train", "val", "test"}
    splits = tuple(dict.fromkeys(values))
    unknown = sorted(set(splits) - valid)
    if unknown:
        raise ValueError(f"未知 split：{', '.join(unknown)}")
    return splits


def _finite_or_zero(value: Any) -> float:
    """Return a finite float or 0.0 for missing optional target inputs."""

    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(value_float):
        return 0.0
    return value_float


def _centered_percentile_rank(values: np.ndarray) -> np.ndarray:
    """Convert one daily cross-section to centered percentile ranks."""

    if values.size <= 1:
        return np.zeros_like(values, dtype=np.float32)
    ranks = pd.Series(values).rank(method="average", pct=True).to_numpy(dtype=np.float32)
    return (ranks - 0.5).astype(np.float32)


def _is_execution_target_mode(target_mode: str) -> bool:
    """Return whether a target mode needs next-day execution labels."""

    return target_mode in {
        "execution_return",
        "relative_execution_return",
        "rank_execution_return",
        "execution_risk_adjusted",
        "relative_execution_risk_adjusted",
        "rank_execution_risk_adjusted",
    }


def _is_execution_risk_adjusted_target_mode(target_mode: str) -> bool:
    """Return whether an execution-aware target also subtracts risk penalties."""

    return target_mode in {
        "execution_risk_adjusted",
        "relative_execution_risk_adjusted",
        "rank_execution_risk_adjusted",
    }


def _is_realized_path_target_mode(target_mode: str) -> bool:
    """Return whether a target mode simulates post-entry OHLC path outcomes."""

    return target_mode in {
        "realized_path_return",
        "relative_realized_path_return",
        "rank_realized_path_return",
    }


def _needs_next_day_execution_data(target_mode: str) -> bool:
    """Return whether labels need at least next-day low fillability data."""

    return _is_execution_target_mode(target_mode) or _is_realized_path_target_mode(
        target_mode
    )


def _execution_return_targets(
    rows: list[dict[str, Any]],
    target_cost_rate: float,
    execution_entry_offset_pct: float,
) -> np.ndarray:
    """Approximate return realized by a next-day close-based limit entry.

    The label rewards a row only when the next day's low trades at or below
    close * (1 + execution_entry_offset_pct).  Filled rows use the configured
    entry price as the cost basis and the existing 5-day close-to-close
    future_return as the exit proxy; unfilled rows receive a neutral 0 target.
    """

    offset = float(execution_entry_offset_pct)
    close = np.array([row["close"] for row in rows], dtype=np.float32)
    next_low = np.array([row["next_low"] for row in rows], dtype=np.float32)
    future_returns = np.array([row["future_return"] for row in rows], dtype=np.float32)
    entry_prices = close * (1.0 + offset)
    fillable = (
        (close > 0.0)
        & (entry_prices > 0.0)
        & np.isfinite(next_low)
        & (next_low <= entry_prices)
    )
    future_close = close * (1.0 + future_returns)
    entry_based_returns = (future_close / entry_prices) - 1.0 - float(target_cost_rate)
    return np.where(fillable, entry_based_returns, 0.0).astype(np.float32)


def _realized_path_return_targets(
    rows: list[dict[str, Any]],
    target_cost_rate: float,
    execution_entry_offset_pct: float,
    realized_path_horizon_days: int,
    realized_path_take_profit_pct: float,
    realized_path_stop_loss_pct: float,
) -> np.ndarray:
    """Simulate a simple filled-trade path target from future OHLC data.

    The target uses next-day limit fillability for entry, then walks forward
    over the configured horizon. Protective exits are evaluated from the day
    after entry onward, matching the current backtest shape where a position
    cannot be exited before it exists in the next signal loop.
    """

    horizon = int(realized_path_horizon_days)
    entry_offset = float(execution_entry_offset_pct)
    take_profit_pct = float(realized_path_take_profit_pct)
    stop_loss_pct = float(realized_path_stop_loss_pct)
    cost_rate = float(target_cost_rate)

    targets: list[float] = []
    for row in rows:
        close = float(row["close"])
        lows = np.asarray(row["future_lows"], dtype=np.float32)
        highs = np.asarray(row["future_highs"], dtype=np.float32)
        closes = np.asarray(row["future_closes"], dtype=np.float32)
        if (
            close <= 0.0
            or len(lows) < horizon
            or len(highs) < horizon
            or len(closes) < horizon
            or not np.isfinite(lows).all()
            or not np.isfinite(highs).all()
            or not np.isfinite(closes).all()
        ):
            targets.append(0.0)
            continue

        entry_price = close * (1.0 + entry_offset)
        if entry_price <= 0.0 or lows[0] > entry_price:
            targets.append(0.0)
            continue

        exit_price = float(closes[horizon - 1])
        for day_offset in range(1, horizon):
            if stop_loss_pct > 0.0:
                stop_price = entry_price * (1.0 - stop_loss_pct)
                if lows[day_offset] <= stop_price:
                    exit_price = stop_price
                    break
            if take_profit_pct > 0.0:
                take_price = entry_price * (1.0 + take_profit_pct)
                if highs[day_offset] >= take_price:
                    exit_price = take_price
                    break

        targets.append((exit_price / entry_price) - 1.0 - cost_rate)
    return np.asarray(targets, dtype=np.float32)


def _build_group_targets(
    rows: list[dict[str, Any]],
    target_mode: str,
    target_cost_rate: float,
    downside_penalty: float,
    volatility_penalty: float,
    execution_entry_offset_pct: float,
    realized_path_horizon_days: int,
    realized_path_take_profit_pct: float,
    realized_path_stop_loss_pct: float,
) -> np.ndarray:
    """Build the Stage 1 training target for one signal-date cross-section."""

    future_returns = np.array(
        [row["future_return"] for row in rows],
        dtype=np.float32,
    )
    rank_mode = target_mode.startswith("rank_")

    if target_mode in {"future_return", "relative_return", "rank_future_return"}:
        targets = future_returns.copy()
    elif target_mode in {"after_cost", "relative_after_cost", "rank_after_cost"}:
        targets = future_returns - float(target_cost_rate)
    elif target_mode in {
        "risk_adjusted_return",
        "relative_risk_adjusted",
        "rank_risk_adjusted",
    }:
        max_dd20 = np.array(
            [max(0.0, -_finite_or_zero(row.get("max_dd20"))) for row in rows],
            dtype=np.float32,
        )
        vol20 = np.array(
            [max(0.0, _finite_or_zero(row.get("vol20"))) for row in rows],
            dtype=np.float32,
        )
        targets = (
            future_returns
            - float(target_cost_rate)
            - float(downside_penalty) * max_dd20
            - float(volatility_penalty) * vol20
        )
    elif _is_execution_target_mode(target_mode):
        targets = _execution_return_targets(
            rows,
            target_cost_rate=target_cost_rate,
            execution_entry_offset_pct=execution_entry_offset_pct,
        )
        if _is_execution_risk_adjusted_target_mode(target_mode):
            max_dd20 = np.array(
                [max(0.0, -_finite_or_zero(row.get("max_dd20"))) for row in rows],
                dtype=np.float32,
            )
            vol20 = np.array(
                [max(0.0, _finite_or_zero(row.get("vol20"))) for row in rows],
                dtype=np.float32,
            )
            targets = (
                targets
                - float(downside_penalty) * max_dd20
                - float(volatility_penalty) * vol20
            )
    elif _is_realized_path_target_mode(target_mode):
        targets = _realized_path_return_targets(
            rows,
            target_cost_rate=target_cost_rate,
            execution_entry_offset_pct=execution_entry_offset_pct,
            realized_path_horizon_days=realized_path_horizon_days,
            realized_path_take_profit_pct=realized_path_take_profit_pct,
            realized_path_stop_loss_pct=realized_path_stop_loss_pct,
        )
    else:
        raise ValueError(f"--target-mode 必須是 {', '.join(TARGET_MODES)}")

    if rank_mode:
        targets = _centered_percentile_rank(targets)
    elif target_mode.startswith("relative_"):
        targets = targets - float(targets.mean())
    return targets.astype(np.float32)


def load_grouped_data(
    processed_dir: Path,
    scaler_fit_splits: tuple[str, ...],
    target_mode: str = DEFAULT_TARGET_MODE,
    feature_cols: list[str] | None = None,
    window_mode: str = DEFAULT_WINDOW_MODE,
    min_capacity: float = DEFAULT_MIN_CAPACITY,
    min_vol_ma20: float = DEFAULT_MIN_VOL_MA20,
    target_cost_rate: float = DEFAULT_TARGET_COST_RATE,
    downside_penalty: float = DEFAULT_DOWNSIDE_PENALTY,
    volatility_penalty: float = DEFAULT_VOLATILITY_PENALTY,
    execution_entry_offset_pct: float = DEFAULT_EXECUTION_ENTRY_OFFSET_PCT,
    realized_path_horizon_days: int = DEFAULT_REALIZED_PATH_HORIZON_DAYS,
    realized_path_take_profit_pct: float = DEFAULT_REALIZED_PATH_TAKE_PROFIT_PCT,
    realized_path_stop_loss_pct: float = DEFAULT_REALIZED_PATH_STOP_LOSS_PCT,
) -> dict[str, list[DailyGroup]]:
    """Load processed parquet files into date-grouped ranking samples.

    Args:
        processed_dir: directory with processed parquet files.
        scaler_fit_splits: splits used to fit the StandardScaler.
        target_mode: Stage 1 label construction mode.
        feature_cols: feature column list (V2=12 cols, V4=19 cols).
                      If None, falls back to module-level FEATURE_COLS.
        window_mode: 'previous_day' preserves the original loader behavior;
                     'current_day' aligns training with latest inference.
        min_capacity: skip samples whose current capacity is below this value.
        min_vol_ma20: skip samples whose current 20-day average capacity is below this value.
        target_cost_rate: round-trip cost subtracted by cost-aware targets.
        downside_penalty: multiplier for 20-day max drawdown in risk-adjusted targets.
        volatility_penalty: multiplier for 20-day volatility in risk-adjusted targets.
        execution_entry_offset_pct: buy-limit offset used by execution-aware targets.
        realized_path_horizon_days: holding-path horizon used by realized-path targets.
        realized_path_take_profit_pct: optional take-profit threshold for realized-path targets.
        realized_path_stop_loss_pct: optional stop-loss threshold for realized-path targets.
    """
    local_cols = feature_cols if feature_cols is not None else list(FEATURE_COLS)
    execution_target = _needs_next_day_execution_data(target_mode)
    realized_path_target = _is_realized_path_target_mode(target_mode)

    if target_mode not in TARGET_MODES:
        raise ValueError(f"--target-mode 必須是 {', '.join(TARGET_MODES)}")
    if window_mode not in WINDOW_MODES:
        raise ValueError(f"--window-mode must be one of: {', '.join(WINDOW_MODES)}")
    if (
        min_capacity < 0
        or min_vol_ma20 < 0
        or target_cost_rate < 0
        or downside_penalty < 0
        or volatility_penalty < 0
        or execution_entry_offset_pct < 0
        or realized_path_horizon_days <= 0
        or realized_path_take_profit_pct < 0
        or realized_path_stop_loss_pct < 0
    ):
        raise ValueError(
            "filters, costs, penalties, and realized-path settings are invalid"
        )

    parquet_files = sorted(processed_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"找不到 processed parquet：{processed_dir}")

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    skipped_scaler_fit: list[str] = []
    for path in tqdm(parquet_files, desc="讀取 ranking 資料", unit="檔", ncols=80):
        df = pd.read_parquet(path).sort_values("date").reset_index(drop=True)
        fit_mask = df["split"].isin(scaler_fit_splits)
        if not fit_mask.any():
            skipped_scaler_fit.append(path.name)
            continue

        scaler = StandardScaler()
        features = df[local_cols].to_numpy()
        scaler.fit(features[fit_mask])
        features_scaled = scaler.transform(features)

        future_return_arr = pd.to_numeric(
            df["future_return"],
            errors="coerce",
        ).to_numpy(dtype=float)
        close_arr = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
        high_arr = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
        low_arr = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
        next_low_arr = (
            pd.Series(low_arr).shift(-1).to_numpy(dtype=float)
            if execution_target
            else np.full(len(df), np.nan, dtype=float)
        )
        split_arr = df["split"].astype(str).to_numpy()
        date_arr = pd.to_datetime(df["date"]).dt.date.astype(str).to_numpy()
        code_arr = df["stock_code_id"].astype(str).to_numpy()
        capacity_arr = (
            pd.to_numeric(df["capacity"], errors="coerce").to_numpy(dtype=float)
            if "capacity" in df.columns
            else None
        )
        vol_ma20_arr = (
            pd.to_numeric(df["vol_ma20"], errors="coerce").to_numpy(dtype=float)
            if "vol_ma20" in df.columns
            else None
        )
        max_dd20_arr = (
            pd.to_numeric(df["max_dd20"], errors="coerce").to_numpy(dtype=float)
            if "max_dd20" in df.columns
            else np.zeros(len(df), dtype=float)
        )
        vol20_arr = (
            pd.to_numeric(df["vol20"], errors="coerce").to_numpy(dtype=float)
            if "vol20" in df.columns
            else np.zeros(len(df), dtype=float)
        )

        start_idx = WINDOW_SIZE if window_mode == "previous_day" else WINDOW_SIZE - 1
        for idx in range(start_idx, len(df)):
            future_return = float(future_return_arr[idx])
            if not np.isfinite(future_return):
                continue
            next_low = float(next_low_arr[idx])
            if execution_target and not np.isfinite(next_low):
                continue
            future_lows = np.empty(0, dtype=np.float32)
            future_highs = np.empty(0, dtype=np.float32)
            future_closes = np.empty(0, dtype=np.float32)
            if realized_path_target:
                end_idx = idx + int(realized_path_horizon_days)
                if end_idx >= len(df):
                    continue
                future_lows = low_arr[idx + 1: end_idx + 1].astype(np.float32)
                future_highs = high_arr[idx + 1: end_idx + 1].astype(np.float32)
                future_closes = close_arr[idx + 1: end_idx + 1].astype(np.float32)
                if (
                    len(future_lows) < realized_path_horizon_days
                    or len(future_highs) < realized_path_horizon_days
                    or len(future_closes) < realized_path_horizon_days
                    or not np.isfinite(future_lows).all()
                    or not np.isfinite(future_highs).all()
                    or not np.isfinite(future_closes).all()
                ):
                    continue
            if min_capacity > 0 and capacity_arr is not None:
                capacity = float(capacity_arr[idx])
                if not np.isfinite(capacity) or capacity < min_capacity:
                    continue
            if min_vol_ma20 > 0 and vol_ma20_arr is not None:
                vol_ma20 = float(vol_ma20_arr[idx])
                if not np.isfinite(vol_ma20) or vol_ma20 < min_vol_ma20:
                    continue
            if window_mode == "previous_day":
                window = features_scaled[idx - WINDOW_SIZE: idx]
            else:
                window = features_scaled[idx - WINDOW_SIZE + 1: idx + 1]
            split = str(split_arr[idx])
            date = str(date_arr[idx])
            key = (split, date)
            buckets.setdefault(key, []).append(
                {
                    "code": str(code_arr[idx]),
                    "close": float(close_arr[idx]),
                    "X": window.astype(np.float32),
                    "future_return": future_return,
                    "next_low": next_low,
                    "future_lows": future_lows,
                    "future_highs": future_highs,
                    "future_closes": future_closes,
                    "max_dd20": _finite_or_zero(max_dd20_arr[idx]),
                    "vol20": _finite_or_zero(vol20_arr[idx]),
                }
            )

    grouped: dict[str, list[DailyGroup]] = {"train": [], "val": [], "test": []}
    for (split, date), rows in sorted(buckets.items(), key=lambda item: item[0]):
        if split not in grouped or len(rows) < 2:
            continue
        future_returns = np.array(
            [row["future_return"] for row in rows],
            dtype=np.float32,
        )
        targets = _build_group_targets(
            rows,
            target_mode=target_mode,
            target_cost_rate=target_cost_rate,
            downside_penalty=downside_penalty,
            volatility_penalty=volatility_penalty,
            execution_entry_offset_pct=execution_entry_offset_pct,
            realized_path_horizon_days=realized_path_horizon_days,
            realized_path_take_profit_pct=realized_path_take_profit_pct,
            realized_path_stop_loss_pct=realized_path_stop_loss_pct,
        )
        grouped[split].append(
            DailyGroup(
                date=date,
                split=split,
                codes=[row["code"] for row in rows],
                close=np.array([row["close"] for row in rows], dtype=np.float32),
                X=np.stack([row["X"] for row in rows], axis=0),
                y=targets,
                future_return=future_returns,
            )
        )

    if skipped_scaler_fit:
        log.warning(
            "略過 %d 檔沒有 scaler-fit split 的股票；前 10 檔：%s",
            len(skipped_scaler_fit),
            skipped_scaler_fit[:10],
        )
    for split, groups in grouped.items():
        sample_count = sum(len(group.codes) for group in groups)
        log.info("%s groups=%d samples=%d", split, len(groups), sample_count)
    return grouped


def ranking_loss(
    scores: torch.Tensor,
    returns: torch.Tensor,
    config: RankingConfig,
) -> torch.Tensor:
    """Listwise + pairwise + regression loss for cross-sectional ranking."""

    scores = scores.flatten()
    returns = returns.flatten()
    target_probs = torch.softmax(returns / config.target_temperature, dim=0)
    listwise = -(target_probs * F.log_softmax(scores, dim=0)).sum()
    regression = F.smooth_l1_loss(scores, returns)

    pairwise = scores.new_tensor(0.0)
    if config.pairwise_weight > 0 and scores.numel() > 1:
        return_diff = returns[:, None] - returns[None, :]
        score_diff = scores[:, None] - scores[None, :]
        mask = torch.triu(torch.abs(return_diff) > config.pairwise_gap, diagonal=1)
        if mask.any():
            signs = torch.sign(return_diff[mask])
            pairwise = F.softplus(-signs * score_diff[mask]).mean()

    return (
        listwise
        + config.regression_weight * regression
        + config.pairwise_weight * pairwise
    )


def run_groups(
    model: torch.nn.Module,
    groups: list[DailyGroup],
    config: RankingConfig,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """Run one pass over daily groups and return average loss."""

    training = optimizer is not None
    model.train(training)
    ordered_groups = list(groups)
    if training:
        random.shuffle(ordered_groups)

    total_loss = 0.0
    total_samples = 0
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for group in ordered_groups:
            X = torch.tensor(group.X, dtype=torch.float32, device=device)
            y = torch.tensor(group.y, dtype=torch.float32, device=device)
            scores = model(X).flatten()
            loss = ranking_loss(scores, y, config)

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += float(loss.item()) * len(group.codes)
            total_samples += len(group.codes)

    return total_loss / max(total_samples, 1)


def predict_group(
    model: torch.nn.Module,
    group: DailyGroup,
    device: torch.device,
) -> np.ndarray:
    """Predict ranking scores for one daily group."""

    with torch.no_grad():
        X = torch.tensor(group.X, dtype=torch.float32, device=device)
        return model(X).flatten().cpu().numpy()


def evaluate_groups(
    model: torch.nn.Module,
    groups: list[DailyGroup],
    config: RankingConfig,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate ranking quality with top-k trading-oriented metrics."""

    was_training = model.training
    model.eval()
    losses: list[float] = []
    pearsons: list[float] = []
    spearmans: list[float] = []
    top_returns: list[float] = []
    universe_returns: list[float] = []
    top_excess_returns: list[float] = []
    bottom_returns: list[float] = []
    long_short_spreads: list[float] = []
    oracle_returns: list[float] = []
    precision_at_k: list[float] = []
    hit_rates: list[float] = []

    try:
        for group in groups:
            scores = predict_group(model, group, device)
            targets = group.y.astype(float)
            future_returns = group.future_return.astype(float)
            loss = ranking_loss(
                torch.tensor(scores, dtype=torch.float32),
                torch.tensor(targets, dtype=torch.float32),
                config,
            )
            losses.append(float(loss.item()))

            if np.std(scores) > 0 and np.std(future_returns) > 0:
                pearsons.append(float(np.corrcoef(scores, future_returns)[0, 1]))
                spearman = pd.Series(scores).corr(
                    pd.Series(future_returns),
                    method="spearman",
                )
                if pd.notna(spearman):
                    spearmans.append(float(spearman))

            k = min(config.top_k, len(future_returns))
            pred_top = np.argsort(scores)[-k:][::-1]
            pred_bottom = np.argsort(scores)[:k]
            true_top = np.argsort(future_returns)[-k:][::-1]
            top_future_returns = future_returns[pred_top]
            bottom_future_returns = future_returns[pred_bottom]
            universe_return = float(future_returns.mean())
            top_return = float(top_future_returns.mean())
            bottom_return = float(bottom_future_returns.mean())
            top_returns.append(float(top_future_returns.mean()))
            universe_returns.append(universe_return)
            top_excess_returns.append(top_return - universe_return)
            bottom_returns.append(bottom_return)
            long_short_spreads.append(top_return - bottom_return)
            oracle_returns.append(float(future_returns[true_top].mean()))
            precision_at_k.append(float(len(set(pred_top) & set(true_top)) / k))
            hit_rates.append(float((top_future_returns > 0).mean()))
    finally:
        model.train(was_training)

    return {
        "loss": float(np.mean(losses)) if losses else 0.0,
        "pearson_ic": float(np.nanmean(pearsons)) if pearsons else 0.0,
        "spearman_ic": float(np.nanmean(spearmans)) if spearmans else 0.0,
        "topk_return": float(np.mean(top_returns)) if top_returns else 0.0,
        "universe_return": float(np.mean(universe_returns)) if universe_returns else 0.0,
        "topk_excess_return": (
            float(np.mean(top_excess_returns))
            if top_excess_returns
            else 0.0
        ),
        "topk_excess_median": (
            float(np.median(top_excess_returns)) if top_excess_returns else 0.0
        ),
        "topk_excess_win_rate": (
            float(np.mean(np.array(top_excess_returns) > 0))
            if top_excess_returns
            else 0.0
        ),
        "bottomk_return": float(np.mean(bottom_returns)) if bottom_returns else 0.0,
        "long_short_spread": (
            float(np.mean(long_short_spreads)) if long_short_spreads else 0.0
        ),
        "oracle_topk_return": float(np.mean(oracle_returns)) if oracle_returns else 0.0,
        "precision_at_k": float(np.mean(precision_at_k)) if precision_at_k else 0.0,
        "hit_rate": float(np.mean(hit_rates)) if hit_rates else 0.0,
        "days": float(len(groups)),
    }


def write_predictions(
    model: torch.nn.Module,
    groups: list[DailyGroup],
    device: torch.device,
    output: Path,
) -> None:
    """Write per-stock daily ranking predictions to CSV."""

    rows: list[dict[str, Any]] = []
    for group in groups:
        scores = predict_group(model, group, device)
        order = np.argsort(scores)[::-1]
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        for idx, code in enumerate(group.codes):
            rows.append(
                {
                    "date": group.date,
                    "stock_code": code,
                    "close": float(group.close[idx]),
                    "predicted_return_score": float(scores[idx]),
                    "future_return": float(group.future_return[idx]),
                    "target_return": float(group.y[idx]),
                    "rank": int(ranks[idx]),
                }
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["date", "rank"]).to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )


def save_checkpoint(
    model: torch.nn.Module,
    model_path: Path,
    epoch: int,
    val_metrics: dict[str, float],
    args: argparse.Namespace,
    feature_cols: list[str] | None = None,
) -> None:
    """Save the best ranking checkpoint."""

    _fcols = feature_cols if feature_cols is not None else list(FEATURE_COLS)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": "attn_gru_ranker",
            "model_state_dict": model.state_dict(),
            "feature_cols": _fcols,
            "feature_count": len(_fcols),
            "feature_version": getattr(args, "feature_version", "v2"),
            "window_size": WINDOW_SIZE,
            "window_mode": getattr(args, "window_mode", DEFAULT_WINDOW_MODE),
            "sample_filters": {
                "min_capacity": float(getattr(args, "min_capacity", DEFAULT_MIN_CAPACITY)),
                "min_vol_ma20": float(getattr(args, "min_vol_ma20", DEFAULT_MIN_VOL_MA20)),
            },
            "target_config": {
                "target_cost_rate": float(getattr(args, "target_cost_rate", DEFAULT_TARGET_COST_RATE)),
                "downside_penalty": float(getattr(args, "downside_penalty", DEFAULT_DOWNSIDE_PENALTY)),
                "volatility_penalty": float(getattr(args, "volatility_penalty", DEFAULT_VOLATILITY_PENALTY)),
                "execution_entry_offset_pct": float(
                    getattr(
                        args,
                        "execution_entry_offset_pct",
                        DEFAULT_EXECUTION_ENTRY_OFFSET_PCT,
                    )
                ),
                "realized_path_horizon_days": int(
                    getattr(
                        args,
                        "realized_path_horizon_days",
                        DEFAULT_REALIZED_PATH_HORIZON_DAYS,
                    )
                ),
                "realized_path_take_profit_pct": float(
                    getattr(
                        args,
                        "realized_path_take_profit_pct",
                        DEFAULT_REALIZED_PATH_TAKE_PROFIT_PCT,
                    )
                ),
                "realized_path_stop_loss_pct": float(
                    getattr(
                        args,
                        "realized_path_stop_loss_pct",
                        DEFAULT_REALIZED_PATH_STOP_LOSS_PCT,
                    )
                ),
            },
            "target": args.target_mode,
            "target_mode": args.target_mode,
            "evaluation_return": "future_return",
            "epoch": epoch,
            "val_metrics": val_metrics,
            "train_splits": args.train_splits,
            "processed_dir": str(args.processed_dir),
            "hyperparameters": {
                "lr": args.lr,
                "top_k": args.top_k,
                "target_mode": args.target_mode,
                "window_mode": getattr(args, "window_mode", DEFAULT_WINDOW_MODE),
                "min_capacity": float(getattr(args, "min_capacity", DEFAULT_MIN_CAPACITY)),
                "min_vol_ma20": float(getattr(args, "min_vol_ma20", DEFAULT_MIN_VOL_MA20)),
                "target_cost_rate": float(getattr(args, "target_cost_rate", DEFAULT_TARGET_COST_RATE)),
                "downside_penalty": float(getattr(args, "downside_penalty", DEFAULT_DOWNSIDE_PENALTY)),
                "volatility_penalty": float(getattr(args, "volatility_penalty", DEFAULT_VOLATILITY_PENALTY)),
                "execution_entry_offset_pct": float(
                    getattr(
                        args,
                        "execution_entry_offset_pct",
                        DEFAULT_EXECUTION_ENTRY_OFFSET_PCT,
                    )
                ),
                "realized_path_horizon_days": int(
                    getattr(
                        args,
                        "realized_path_horizon_days",
                        DEFAULT_REALIZED_PATH_HORIZON_DAYS,
                    )
                ),
                "realized_path_take_profit_pct": float(
                    getattr(
                        args,
                        "realized_path_take_profit_pct",
                        DEFAULT_REALIZED_PATH_TAKE_PROFIT_PCT,
                    )
                ),
                "realized_path_stop_loss_pct": float(
                    getattr(
                        args,
                        "realized_path_stop_loss_pct",
                        DEFAULT_REALIZED_PATH_STOP_LOSS_PCT,
                    )
                ),
                "target_temperature": args.target_temperature,
                "regression_weight": args.regression_weight,
                "pairwise_weight": args.pairwise_weight,
                "pairwise_gap": args.pairwise_gap,
                "early_stop_metric": getattr(args, "early_stop_metric", "topk_excess_return"),
            },
        },
        model_path,
    )


def load_checkpoint(model_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a ranking checkpoint, rebuilding model with correct input_size from checkpoint metadata."""

    checkpoint = torch.load(model_path, map_location=device)
    feature_cols = checkpoint.get("feature_cols", list(_V2_FEATURE_COLS))
    model = build_ranker_model(feature_cols=feature_cols).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def train(args: argparse.Namespace) -> None:
    """Train the ranker and evaluate it on validation/test groups."""

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    args.train_splits = parse_splits(args.train_splits)
    # Resolve feature_cols for this training run
    feature_cols = _load_feature_cols(getattr(args, "feature_version", "v2"))
    log.info("Feature version: %s  (%d features)", getattr(args, "feature_version", "v2"), len(feature_cols))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = RankingConfig(
        top_k=args.top_k,
        target_temperature=args.target_temperature,
        regression_weight=args.regression_weight,
        pairwise_weight=args.pairwise_weight,
        pairwise_gap=args.pairwise_gap,
    )
    groups = load_grouped_data(
        args.processed_dir,
        args.train_splits,
        target_mode=args.target_mode,
        feature_cols=feature_cols,
        window_mode=args.window_mode,
        min_capacity=args.min_capacity,
        min_vol_ma20=args.min_vol_ma20,
        target_cost_rate=args.target_cost_rate,
        downside_penalty=args.downside_penalty,
        volatility_penalty=args.volatility_penalty,
        execution_entry_offset_pct=args.execution_entry_offset_pct,
        realized_path_horizon_days=args.realized_path_horizon_days,
        realized_path_take_profit_pct=args.realized_path_take_profit_pct,
        realized_path_stop_loss_pct=args.realized_path_stop_loss_pct,
    )
    train_groups = [
        group
        for split in args.train_splits
        for group in groups.get(split, [])
    ]
    if not train_groups:
        raise ValueError("訓練 groups 必須存在")

    if args.final_fit:
        model = build_ranker_model(feature_cols=feature_cols).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        history: list[dict[str, Any]] = []
        log.info("=" * 60)
        log.info("Final-fit：使用指定 splits 的全部已標註資料訓練")
        log.info("Train splits: %s", ", ".join(args.train_splits))
        log.info("=" * 60)
        for epoch in range(1, args.epochs + 1):
            train_loss = run_groups(model, train_groups, config, device, optimizer)
            train_metrics = evaluate_groups(model, train_groups, config, device)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    **{f"train_{key}": value for key, value in train_metrics.items()},
                }
            )
            log.info(
                "Epoch %3d/%d train_loss=%.4f train_top%d=%.4f train_excess=%.4f",
                epoch,
                args.epochs,
                train_loss,
                args.top_k,
                train_metrics["topk_return"],
                train_metrics["topk_excess_return"],
            )

        save_checkpoint(model, args.model_path, args.epochs, train_metrics, args, feature_cols=feature_cols)
        args.history_path.parent.mkdir(parents=True, exist_ok=True)
        args.history_path.write_text(
            json.dumps(history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        summary = {
            "mode": "final_fit",
            "model_path": str(args.model_path),
            "processed_dir": str(args.processed_dir),
            "train_splits": list(args.train_splits),
            "target_mode": args.target_mode,
            "window_mode": args.window_mode,
            "sample_filters": {
                "min_capacity": args.min_capacity,
                "min_vol_ma20": args.min_vol_ma20,
            },
            "target_config": {
                "target_cost_rate": args.target_cost_rate,
                "downside_penalty": args.downside_penalty,
                "volatility_penalty": args.volatility_penalty,
                "execution_entry_offset_pct": args.execution_entry_offset_pct,
                "realized_path_horizon_days": args.realized_path_horizon_days,
                "realized_path_take_profit_pct": args.realized_path_take_profit_pct,
                "realized_path_stop_loss_pct": args.realized_path_stop_loss_pct,
            },
            "top_k": args.top_k,
            "early_stop_metric": args.early_stop_metric,
            "train": train_metrics,
        }
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    val_groups = groups.get(args.val_split, [])
    test_groups = groups.get(args.test_split, [])
    if not val_groups:
        raise ValueError("驗證 groups 必須存在")

    model = build_ranker_model(feature_cols=feature_cols).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    best_val_score = -float("inf")
    patience_count = 0
    history: list[dict[str, Any]] = []

    log.info("=" * 60)
    log.info("未來報酬排序模型訓練開始")
    log.info("Device: %s", device)
    log.info("Processed dir: %s", args.processed_dir)
    log.info("Train splits: %s", ", ".join(args.train_splits))
    log.info("Top-K: %d", args.top_k)
    log.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_groups(model, train_groups, config, device, optimizer)
        val_metrics = evaluate_groups(model, val_groups, config, device)
        scheduler.step(val_metrics["loss"])
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)

        val_score = val_metrics[args.early_stop_metric]
        improved = val_score > best_val_score
        marker = " ★" if improved else ""
        log.info(
            "Epoch %3d/%d train_loss=%.4f val_loss=%.4f "
            "val_top%d=%.4f val_excess=%.4f val_win=%.4f "
            "val_ic=%.4f %s=%.4f%s",
            epoch,
            args.epochs,
            train_loss,
            val_metrics["loss"],
            args.top_k,
            val_metrics["topk_return"],
            val_metrics["topk_excess_return"],
            val_metrics["topk_excess_win_rate"],
            val_metrics["spearman_ic"],
            args.early_stop_metric,
            val_score,
            marker,
        )

        if improved:
            best_val_score = val_score
            patience_count = 0
            save_checkpoint(model, args.model_path, epoch, val_metrics, args, feature_cols=feature_cols)
        else:
            patience_count += 1
            if patience_count >= args.patience:
                log.info("Early stopping triggered (patience=%d)", args.patience)
                break

    args.history_path.parent.mkdir(parents=True, exist_ok=True)
    args.history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model, _ = load_checkpoint(args.model_path, device)
    val_metrics = evaluate_groups(model, val_groups, config, device)
    test_metrics = evaluate_groups(model, test_groups, config, device)
    write_predictions(model, test_groups, device, args.predictions_output)
    summary = {
        "model_path": str(args.model_path),
        "processed_dir": str(args.processed_dir),
        "train_splits": list(args.train_splits),
        "target_mode": args.target_mode,
        "window_mode": args.window_mode,
        "sample_filters": {
            "min_capacity": args.min_capacity,
            "min_vol_ma20": args.min_vol_ma20,
        },
        "target_config": {
            "target_cost_rate": args.target_cost_rate,
            "downside_penalty": args.downside_penalty,
            "volatility_penalty": args.volatility_penalty,
            "execution_entry_offset_pct": args.execution_entry_offset_pct,
            "realized_path_horizon_days": args.realized_path_horizon_days,
            "realized_path_take_profit_pct": args.realized_path_take_profit_pct,
            "realized_path_stop_loss_pct": args.realized_path_stop_loss_pct,
        },
        "val_split": args.val_split,
        "test_split": args.test_split,
        "top_k": args.top_k,
        "early_stop_metric": args.early_stop_metric,
        "val": val_metrics,
        "test": test_metrics,
        "predictions_output": str(args.predictions_output),
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def evaluate(args: argparse.Namespace) -> None:
    """Load an existing ranker and write evaluation outputs."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.model_path, device)
    train_splits = parse_splits(list(checkpoint.get("train_splits", ["train"])))
    config_data = checkpoint.get("hyperparameters", {})
    target_mode = str(
        checkpoint.get(
            "target_mode",
            config_data.get("target_mode", checkpoint.get("target", args.target_mode)),
        )
    )
    window_mode = str(
        checkpoint.get("window_mode", config_data.get("window_mode", args.window_mode))
    )
    sample_filters = checkpoint.get("sample_filters", {})
    target_config = checkpoint.get("target_config", {})
    min_capacity = float(
        sample_filters.get("min_capacity", config_data.get("min_capacity", args.min_capacity))
    )
    min_vol_ma20 = float(
        sample_filters.get("min_vol_ma20", config_data.get("min_vol_ma20", args.min_vol_ma20))
    )
    target_cost_rate = float(
        target_config.get(
            "target_cost_rate",
            config_data.get("target_cost_rate", args.target_cost_rate),
        )
    )
    downside_penalty = float(
        target_config.get(
            "downside_penalty",
            config_data.get("downside_penalty", args.downside_penalty),
        )
    )
    volatility_penalty = float(
        target_config.get(
            "volatility_penalty",
            config_data.get("volatility_penalty", args.volatility_penalty),
        )
    )
    execution_entry_offset_pct = float(
        target_config.get(
            "execution_entry_offset_pct",
            config_data.get(
                "execution_entry_offset_pct",
                args.execution_entry_offset_pct,
            ),
        )
    )
    realized_path_horizon_days = int(
        target_config.get(
            "realized_path_horizon_days",
            config_data.get(
                "realized_path_horizon_days",
                args.realized_path_horizon_days,
            ),
        )
    )
    realized_path_take_profit_pct = float(
        target_config.get(
            "realized_path_take_profit_pct",
            config_data.get(
                "realized_path_take_profit_pct",
                args.realized_path_take_profit_pct,
            ),
        )
    )
    realized_path_stop_loss_pct = float(
        target_config.get(
            "realized_path_stop_loss_pct",
            config_data.get(
                "realized_path_stop_loss_pct",
                args.realized_path_stop_loss_pct,
            ),
        )
    )
    config = RankingConfig(
        top_k=args.top_k,
        target_temperature=float(config_data.get("target_temperature", args.target_temperature)),
        regression_weight=float(config_data.get("regression_weight", args.regression_weight)),
        pairwise_weight=float(config_data.get("pairwise_weight", args.pairwise_weight)),
        pairwise_gap=float(config_data.get("pairwise_gap", args.pairwise_gap)),
    )
    processed_dir = args.processed_dir or Path(checkpoint.get("processed_dir", PROCESSED_DIR))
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
    val_metrics = evaluate_groups(model, groups.get(args.val_split, []), config, device)
    test_groups = groups.get(args.test_split, [])
    test_metrics = evaluate_groups(model, test_groups, config, device)
    write_predictions(model, test_groups, device, args.predictions_output)
    summary = {
        "model_path": str(args.model_path),
        "processed_dir": str(processed_dir),
        "train_splits": list(train_splits),
        "target_mode": target_mode,
        "window_mode": window_mode,
        "sample_filters": {
            "min_capacity": min_capacity,
            "min_vol_ma20": min_vol_ma20,
        },
        "target_config": {
            "target_cost_rate": target_cost_rate,
            "downside_penalty": downside_penalty,
            "volatility_penalty": volatility_penalty,
            "execution_entry_offset_pct": execution_entry_offset_pct,
            "realized_path_horizon_days": realized_path_horizon_days,
            "realized_path_take_profit_pct": realized_path_take_profit_pct,
            "realized_path_stop_loss_pct": realized_path_stop_loss_pct,
        },
        "top_k": args.top_k,
        "checkpoint_early_stop_metric": config_data.get("early_stop_metric"),
        "val": val_metrics,
        "test": test_metrics,
        "predictions_output": str(args.predictions_output),
    }
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(description="未來報酬排序 / Top-K 選股模型")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--predictions-output", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--train-splits", nargs="+", default=["train"])
    parser.add_argument("--val-split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--test-split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--target-mode",
        choices=TARGET_MODES,
        default=DEFAULT_TARGET_MODE,
        help=(
            "Stage 1 label mode. future_return/relative_return rank raw 5-day returns; "
            "after_cost variants subtract round-trip cost; risk_adjusted variants also "
            "penalize max_dd20 and vol20; execution_return variants reward only "
            "next-day fillable entries; realized_path variants simulate entry, "
            "take-profit/stop-loss, and horizon close exits; "
            "execution_risk_adjusted combines both; "
            "rank_* variants train on same-day "
            "centered percentile ranks for V5.6 robustness."
        ),
    )
    parser.add_argument(
        "--window-mode",
        choices=WINDOW_MODES,
        default=DEFAULT_WINDOW_MODE,
        help=(
            "previous_day keeps the original training window; "
            "current_day uses the scored day's features like latest inference."
        ),
    )
    parser.add_argument(
        "--min-capacity",
        type=float,
        default=DEFAULT_MIN_CAPACITY,
        help="Skip ranking samples with current capacity below this threshold.",
    )
    parser.add_argument(
        "--min-vol-ma20",
        type=float,
        default=DEFAULT_MIN_VOL_MA20,
        help="Skip ranking samples with 20-day average capacity below this threshold.",
    )
    parser.add_argument("--target-temperature", type=float, default=DEFAULT_TARGET_TEMPERATURE)
    parser.add_argument(
        "--target-cost-rate",
        type=float,
        default=DEFAULT_TARGET_COST_RATE,
        help="Round-trip cost rate used by after-cost/risk-adjusted target modes.",
    )
    parser.add_argument(
        "--downside-penalty",
        type=float,
        default=DEFAULT_DOWNSIDE_PENALTY,
        help="Penalty multiplier for abs(max_dd20) in risk-adjusted target modes.",
    )
    parser.add_argument(
        "--volatility-penalty",
        type=float,
        default=DEFAULT_VOLATILITY_PENALTY,
        help="Penalty multiplier for vol20 in risk-adjusted target modes.",
    )
    parser.add_argument(
        "--execution-entry-offset-pct",
        type=float,
        default=DEFAULT_EXECUTION_ENTRY_OFFSET_PCT,
        help=(
            "Entry limit offset for execution_return targets. 0.0 models "
            "close-limit entry; 0.01 models a +1%% marketable-style entry."
        ),
    )
    parser.add_argument(
        "--realized-path-horizon-days",
        type=int,
        default=DEFAULT_REALIZED_PATH_HORIZON_DAYS,
        help=(
            "Forward OHLC horizon for realized_path targets. The default 5 "
            "matches the existing future_return horizon and rebalance cadence."
        ),
    )
    parser.add_argument(
        "--realized-path-take-profit-pct",
        type=float,
        default=DEFAULT_REALIZED_PATH_TAKE_PROFIT_PCT,
        help=(
            "Take-profit threshold for realized_path targets. 0 disables it; "
            "0.02 models a 2%% take-profit."
        ),
    )
    parser.add_argument(
        "--realized-path-stop-loss-pct",
        type=float,
        default=DEFAULT_REALIZED_PATH_STOP_LOSS_PCT,
        help=(
            "Stop-loss threshold for realized_path targets. 0 disables it; "
            "protective exits check stop-loss before take-profit."
        ),
    )
    parser.add_argument("--regression-weight", type=float, default=DEFAULT_REGRESSION_WEIGHT)
    parser.add_argument("--pairwise-weight", type=float, default=DEFAULT_PAIRWISE_WEIGHT)
    parser.add_argument("--pairwise-gap", type=float, default=DEFAULT_PAIRWISE_GAP)
    parser.add_argument(
        "--early-stop-metric",
        choices=EARLY_STOP_METRICS,
        default="topk_excess_return",
        help="Validation metric used to select the best checkpoint.",
    )
    parser.add_argument(
        "--final-fit",
        action="store_true",
        help="使用 train-splits 全部資料訓練最終模型，不做早停或測試評估",
    )
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument(
        "--feature-version",
        choices=["v2", "v4", "v54"],
        default="v4",
        help="特徵版本：v2=12 個技術指標，v4=19 個，v54=V4 + market-regime features；"
             "v4/v54 需先執行 feature_engineer_v4.py",
    )
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.epochs <= 0:
        raise ValueError("--epochs 必須大於 0")
    if args.patience <= 0:
        raise ValueError("--patience 必須大於 0")
    if args.top_k <= 0:
        raise ValueError("--top-k 必須大於 0")
    if args.target_temperature <= 0:
        raise ValueError("--target-temperature 必須大於 0")
    if args.lr <= 0:
        raise ValueError("--lr 必須大於 0")

    if args.target_mode not in TARGET_MODES:
        raise ValueError(f"--target-mode 必須是 {', '.join(TARGET_MODES)}")
    if args.window_mode not in WINDOW_MODES:
        raise ValueError(f"--window-mode must be one of: {', '.join(WINDOW_MODES)}")
    if args.min_capacity < 0:
        raise ValueError("--min-capacity must be non-negative")
    if args.min_vol_ma20 < 0:
        raise ValueError("--min-vol-ma20 must be non-negative")
    if args.target_cost_rate < 0:
        raise ValueError("--target-cost-rate must be non-negative")
    if args.downside_penalty < 0:
        raise ValueError("--downside-penalty must be non-negative")
    if args.volatility_penalty < 0:
        raise ValueError("--volatility-penalty must be non-negative")
    if args.execution_entry_offset_pct < 0:
        raise ValueError("--execution-entry-offset-pct must be non-negative")
    if args.realized_path_horizon_days <= 0:
        raise ValueError("--realized-path-horizon-days must be positive")
    if args.realized_path_take_profit_pct < 0:
        raise ValueError("--realized-path-take-profit-pct must be non-negative")
    if args.realized_path_stop_loss_pct < 0:
        raise ValueError("--realized-path-stop-loss-pct must be non-negative")

    if args.evaluate:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
