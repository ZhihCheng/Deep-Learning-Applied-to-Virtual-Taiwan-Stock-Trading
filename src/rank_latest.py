"""
Rank the latest available day for the canonical stock pool with ranker model.

Supports both 12-feature and 19-feature checkpoints automatically:
  - Reads feature_cols and processed_dir from the checkpoint metadata
  - Applies the correct feature pipeline accordingly

Usage:
    python src/rank_latest.py --model-path models/v5_stage1_ranker_1000_current.pt --min-score 1.8
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from train import WINDOW_SIZE  # noqa: E402
from train_ranker import load_checkpoint  # noqa: E402

RAW_DIR = ROOT_DIR / "data" / "raw_yahoo_1000"
PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4_1000"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "v5_stage1_ranker_1000_current.pt"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "v5_stage1_latest_topk.csv"
DEFAULT_SUMMARY = ROOT_DIR / "reports" / "v5_stage1_latest_topk_summary.json"

LIVE_CROSS_SECTION_DEFAULTS: dict[str, float] = {
    "rel_ret5": 0.0,
    "market_ret5": 0.0,
    "market_ret20": 0.0,
    "market_vol20": 0.0,
    "market_breadth5": 0.0,
    "market_breadth20": 0.0,
    "rel_ret20": 0.0,
    "vol_ratio_pct": 0.5,
    "range_pct": 0.5,
}


@dataclass
class PreparedStock:
    """Feature frame and scaler prepared for one stock before scoring."""

    code: str
    df: pd.DataFrame
    scaler: StandardScaler


# ── 特徵計算（按需載入 12-feature 或 19-feature pipeline）────────────

def _get_feature_pipeline(feature_cols: list[str]):
    """Return (add_features_fn, feature_cols) based on checkpoint feature_cols length."""

    n = len(feature_cols)

    if n <= 12:
        # V2: use original feature_engineer functions
        from feature_engineer import (  # noqa: E402
            add_bollinger_bands,
            add_daily_return,
            add_kd,
            add_macd,
            add_moving_averages,
            add_rsi,
            add_volume_features,
        )

        def add_features_v2(df: pd.DataFrame) -> pd.DataFrame:
            df = df.sort_values("date").reset_index(drop=True)
            df = add_moving_averages(df)
            df = add_volume_features(df)
            df = add_daily_return(df)
            df = add_rsi(df)
            df = add_macd(df)
            df = add_bollinger_bands(df)
            df = add_kd(df)
            return df.dropna(subset=feature_cols).reset_index(drop=True)

        return add_features_v2

    else:
        # 19-feature pipeline: use extended feature_engineer_v4 functions.
        from feature_engineer_v4 import (  # noqa: E402
            add_bollinger_bands,
            add_daily_return,
            add_kd,
            add_macd,
            add_momentum_volatility,
            add_moving_averages,
            add_rsi,
            add_volume_features,
        )

        def add_features_v4(df: pd.DataFrame) -> pd.DataFrame:
            df = df.sort_values("date").reset_index(drop=True)
            df = add_moving_averages(df)
            df = add_volume_features(df)
            df = add_daily_return(df)
            df = add_rsi(df)
            df = add_macd(df)
            df = add_bollinger_bands(df)
            df = add_kd(df)
            df = add_momentum_volatility(df)
            df["hl_range"] = (df["high"] - df["low"]) / df["close"].replace(0, pd.NA)
            df["zero_volume_flag"] = (df["capacity"].fillna(0) <= 0).astype(float)
            df["stale_close_flag"] = df["close"].diff().abs().le(1e-12).fillna(False).astype(float)
            if not df.empty:
                df.loc[df.index[0], "stale_close_flag"] = 0.0
            for col, default in LIVE_CROSS_SECTION_DEFAULTS.items():
                if col in feature_cols:
                    df[col] = default
            per_stock_cols = [
                c for c in feature_cols if c not in LIVE_CROSS_SECTION_DEFAULTS
            ]
            return df.dropna(subset=per_stock_cols).reset_index(drop=True)

        return add_features_v4


def fit_scaler(
    processed_path: Path,
    train_splits: tuple[str, ...],
    feature_cols: list[str],
) -> StandardScaler:
    """Fit a per-stock scaler with the same split policy as training."""

    df = pd.read_parquet(processed_path).sort_values("date").reset_index(drop=True)
    mask = df["split"].isin(train_splits)
    if not mask.any():
        raise ValueError(f"{processed_path.name} 沒有可 fit scaler 的 split")
    scaler = StandardScaler()
    scaler.fit(df.loc[mask, feature_cols].to_numpy())
    return scaler


def _patch_live_cross_section_features(prepared_stocks: list[PreparedStock]) -> None:
    """Patch V4/V5.4 cross-sectional features using the current raw universe."""

    records: list[pd.DataFrame] = []
    for stock in prepared_stocks:
        if "date" not in stock.df.columns:
            continue
        cols = [
            "date",
            "ret5",
            "ret20",
            "vol20",
            "vol_ratio",
            "hl_range",
            "zero_volume_flag",
            "stale_close_flag",
        ]
        df = stock.df[[col for col in cols if col in stock.df.columns]].copy()
        for col in cols:
            if col not in df.columns:
                df[col] = 0.0
        df["stock_code"] = stock.code
        df["date_key"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
        records.append(df[["stock_code", "date_key", *cols[1:]]])

    if not records:
        return

    all_df = pd.concat(records, ignore_index=True)
    if all_df.empty:
        return
    for col in [
        "ret5",
        "ret20",
        "vol20",
        "vol_ratio",
        "hl_range",
        "zero_volume_flag",
        "stale_close_flag",
    ]:
        all_df[col] = pd.to_numeric(all_df[col], errors="coerce")

    date_stats = (
        all_df.groupby("date_key")
        .agg(
            ret5_mean=("ret5", "mean"),
            ret5_std=("ret5", "std"),
            ret20_mean=("ret20", "mean"),
            ret20_std=("ret20", "std"),
            market_vol20=("vol20", "mean"),
            market_breadth5=("ret5", lambda values: float((values.dropna() > 0).mean()) if not values.dropna().empty else 0.0),
            market_breadth20=("ret20", lambda values: float((values.dropna() > 0).mean()) if not values.dropna().empty else 0.0),
        )
        .reset_index()
    )
    date_stats["ret5_std"] = date_stats["ret5_std"].fillna(0.0)
    date_stats["ret20_std"] = date_stats["ret20_std"].fillna(0.0)

    all_df = all_df.merge(date_stats, on="date_key", how="left")
    eps = 1e-8
    all_df["rel_ret5"] = (
        (all_df["ret5"] - all_df["ret5_mean"]) /
        (all_df["ret5_std"] + eps)
    ).clip(-5.0, 5.0)
    all_df["rel_ret20"] = (
        (all_df["ret20"] - all_df["ret20_mean"]) /
        (all_df["ret20_std"] + eps)
    ).clip(-5.0, 5.0)
    all_df["market_ret5"] = all_df["ret5_mean"]
    all_df["market_ret20"] = all_df["ret20_mean"]
    all_df["vol_ratio_pct"] = all_df.groupby("date_key")["vol_ratio"].rank(
        method="average",
        pct=True,
    ).fillna(0.5)
    all_df["range_pct"] = all_df.groupby("date_key")["hl_range"].rank(
        method="average",
        pct=True,
    ).fillna(0.5)
    for col, default in LIVE_CROSS_SECTION_DEFAULTS.items():
        all_df[col] = pd.to_numeric(all_df[col], errors="coerce").fillna(default)

    lookup = all_df.set_index(["stock_code", "date_key"])

    for stock in prepared_stocks:
        date_keys = pd.to_datetime(stock.df["date"]).dt.strftime("%Y-%m-%d")
        keys = pd.MultiIndex.from_arrays(
            [[stock.code] * len(stock.df), date_keys],
            names=["stock_code", "date_key"],
        )
        patch_values = lookup.reindex(keys)
        for col, default in LIVE_CROSS_SECTION_DEFAULTS.items():
            if col in stock.df.columns:
                stock.df[col] = patch_values[col].fillna(default).to_numpy(dtype=float)


def _patch_cross_section_rel_ret5(prepared_stocks: list[PreparedStock]) -> None:
    """Backward-compatible alias for older Stage 2 imports."""

    _patch_live_cross_section_features(prepared_stocks)


def latest_rank_rows(
    raw_dir: Path,
    processed_dir: Path,
    model_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Predict latest ranking scores for all available stocks."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(model_path, device)
    train_splits = tuple(checkpoint.get("train_splits", ("train",)))
    feature_cols: list[str] = list(checkpoint.get("feature_cols", []))
    sample_filters = checkpoint.get("sample_filters", {})
    hyper = checkpoint.get("hyperparameters", {})
    min_capacity = float(sample_filters.get("min_capacity", hyper.get("min_capacity", 0.0)))
    min_vol_ma20 = float(sample_filters.get("min_vol_ma20", hyper.get("min_vol_ma20", 0.0)))

    # Override processed_dir from checkpoint if not explicitly given
    # (handled at call site; passed-in processed_dir takes precedence)

    add_features = _get_feature_pipeline(feature_cols)
    is_v4 = len(feature_cols) > 12

    rows: list[dict[str, Any]] = []
    issues: list[dict[str, str]] = []
    prepared_stocks: list[PreparedStock] = []

    for raw_path in sorted(raw_dir.glob("*.parquet")):
        code = raw_path.stem
        processed_path = processed_dir / raw_path.name
        try:
            if not processed_path.exists():
                raise FileNotFoundError(f"missing processed file: {processed_path}")
            scaler = fit_scaler(processed_path, train_splits, feature_cols)
            df = add_features(pd.read_parquet(raw_path))
            if len(df) < WINDOW_SIZE:
                raise ValueError(f"valid feature rows < {WINDOW_SIZE}")
            prepared_stocks.append(PreparedStock(code=code, df=df, scaler=scaler))
        except Exception as exc:
            issues.append(
                {
                    "stock_code": code,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    if is_v4 and any(col in feature_cols for col in LIVE_CROSS_SECTION_DEFAULTS):
        _patch_live_cross_section_features(prepared_stocks)

    for stock in prepared_stocks:
        try:
            window = stock.df[feature_cols].to_numpy()[-WINDOW_SIZE:]
            X = stock.scaler.transform(window)
            X_tensor = torch.tensor(X[None, :, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                score = float(model(X_tensor).flatten().cpu().item())
            latest = stock.df.iloc[-1]
            latest_capacity = float(latest.get("capacity", float("nan")))
            latest_vol_ma20 = float(latest.get("vol_ma20", float("nan")))
            if (
                min_capacity > 0
                and (not math.isfinite(latest_capacity) or latest_capacity < min_capacity)
            ):
                issues.append(
                    {
                        "stock_code": stock.code,
                        "reason": f"filtered_by_min_capacity: {min_capacity}",
                    }
                )
                continue
            if (
                min_vol_ma20 > 0
                and (not math.isfinite(latest_vol_ma20) or latest_vol_ma20 < min_vol_ma20)
            ):
                issues.append(
                    {
                        "stock_code": stock.code,
                        "reason": f"filtered_by_min_vol_ma20: {min_vol_ma20}",
                    }
                )
                continue
            rows.append(
                {
                    "stock_code": stock.code,
                    "latest_date": pd.Timestamp(latest["date"]).date().isoformat(),
                    "close": float(latest["close"]),
                    "predicted_return_score": score,
                    "ret5": float(latest.get("ret5", float("nan"))),
                    "rel_ret5": float(latest.get("rel_ret5", float("nan"))),
                    "ret20": float(latest.get("ret20", float("nan"))),
                    "vol20": float(latest.get("vol20", float("nan"))),
                    "vol_ma20": float(latest.get("vol_ma20", float("nan"))),
                    "vol_ratio_pct": float(latest.get("vol_ratio_pct", float("nan"))),
                    "market_breadth5": float(latest.get("market_breadth5", float("nan"))),
                    "market_ret20": float(latest.get("market_ret20", float("nan"))),
                    "zero_volume_flag": float(latest.get("zero_volume_flag", float("nan"))),
                    "stale_close_flag": float(latest.get("stale_close_flag", float("nan"))),
                }
            )
        except Exception as exc:
            issues.append(
                {
                    "stock_code": stock.code,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    rows = sorted(rows, key=lambda row: row["predicted_return_score"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows, issues, checkpoint


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(description="用排名模型輸出最新 Top-K 選股")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=1.8,
        help="Processed parquet 目錄；若不指定，則從 checkpoint 中讀取 processed_dir",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--min-score",
        type=float,
        default=0,
        help="最低 ranker score 門檻；低於門檻的股票不列入 top_candidates",
    )
    parser.add_argument(
        "--max-stale-days",
        type=int,
        default=None,
        help="允許最新資料落後整體最大日期的日曆天數；預設不過濾",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.max_stale_days is not None and args.max_stale_days < 0:
        raise ValueError("--max-stale-days 必須大於或等於 0")
    if args.top_k <= 0:
        raise ValueError("--top-k 必須大於 0")

    # Resolve processed_dir: CLI → checkpoint fallback → default
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, checkpoint = load_checkpoint(args.model_path, device)
    if args.processed_dir is None:
        ckpt_processed = checkpoint.get("processed_dir")
        if ckpt_processed:
            args.processed_dir = Path(ckpt_processed)
        else:
            args.processed_dir = PROCESSED_DIR

    rows, issues, checkpoint = latest_rank_rows(args.raw_dir, args.processed_dir, args.model_path)
    latest_date_max = max((row["latest_date"] for row in rows), default=None)
    min_allowed_date = None
    if latest_date_max is not None and args.max_stale_days is not None:
        min_allowed_date = (
            pd.Timestamp(latest_date_max) - pd.Timedelta(days=args.max_stale_days)
        ).date().isoformat()
    for row in rows:
        row["passes_min_score"] = (
            args.min_score is None
            or row["predicted_return_score"] >= args.min_score
        )
        row["passes_freshness"] = (
            min_allowed_date is None
            or row["latest_date"] >= min_allowed_date
        )
    candidate_rows = [
        row
        for row in rows
        if row["passes_min_score"] and row["passes_freshness"]
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8-sig")

    top_rows = candidate_rows[: args.top_k]
    summary = {
        "model_path": str(args.model_path),
        "feature_version": checkpoint.get("feature_version", "v2"),
        "feature_count": len(checkpoint.get("feature_cols", [])),
        "checkpoint_target": checkpoint.get("target"),
        "checkpoint_target_mode": checkpoint.get("target_mode"),
        "evaluation_return": checkpoint.get("evaluation_return"),
        "rel_ret5_mode": (
            "live_cross_section" if "rel_ret5" in checkpoint.get("feature_cols", []) else None
        ),
        "sample_filters": checkpoint.get("sample_filters"),
        "raw_dir": str(args.raw_dir),
        "processed_dir": str(args.processed_dir),
        "success_count": len(rows),
        "issue_count": len(issues),
        "top_k": args.top_k,
        "min_score": args.min_score,
        "max_stale_days": args.max_stale_days,
        "min_allowed_date": min_allowed_date,
        "candidate_count": len(candidate_rows),
        "latest_date_min": min((row["latest_date"] for row in rows), default=None),
        "latest_date_max": latest_date_max,
        "top_candidates": top_rows,
        "issues": issues,
        "output": str(args.output),
    }
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
