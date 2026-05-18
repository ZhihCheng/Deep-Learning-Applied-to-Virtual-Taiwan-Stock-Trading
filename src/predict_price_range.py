"""
Predict V5 Stage 2 next-day high/low prices for the latest available day.

The predictor consumes the current V5 raw/processed feature pipeline, then
converts predicted relative low/high returns back into prices.
It can score the whole universe or a selected list of stock codes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from rank_latest import (  # noqa: E402
    RAW_DIR,
    PreparedStock,
    _get_feature_pipeline,
    _patch_cross_section_rel_ret5,
    fit_scaler,
)
from train import WINDOW_SIZE  # noqa: E402
from train_price_range import load_price_checkpoint  # noqa: E402

DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "v5_price_range.pt"
DEFAULT_OUTPUT = ROOT_DIR / "reports" / "v5_price_range_latest.csv"
DEFAULT_SUMMARY = ROOT_DIR / "reports" / "v5_price_range_latest_summary.json"


def normalize_stock_codes(values: list[str] | None) -> set[str] | None:
    """Normalize optional stock-code filters."""

    if not values:
        return None
    return {str(value).strip() for value in values if str(value).strip()}


def latest_price_range_rows(
    raw_dir: Path,
    processed_dir: Path,
    model_path: Path,
    stock_codes: set[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    """Predict latest next-day price range rows."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_price_checkpoint(model_path, device)
    train_splits = tuple(checkpoint.get("train_splits", ("train",)))
    feature_cols: list[str] = list(checkpoint.get("feature_cols", []))
    if not feature_cols:
        raise ValueError(f"{model_path} 缺少 feature_cols metadata")

    add_features = _get_feature_pipeline(feature_cols)
    is_v4 = len(feature_cols) > 12
    prepared_stocks: list[PreparedStock] = []
    issues: list[dict[str, str]] = []

    raw_files = sorted(raw_dir.glob("*.parquet"))
    for raw_path in raw_files:
        code = raw_path.stem
        if stock_codes is not None and code not in stock_codes:
            continue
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

    if is_v4 and "rel_ret5" in feature_cols:
        _patch_cross_section_rel_ret5(prepared_stocks)

    rows: list[dict[str, Any]] = []
    for stock in prepared_stocks:
        try:
            window = stock.df[feature_cols].to_numpy()[-WINDOW_SIZE:]
            X = stock.scaler.transform(window)
            X_tensor = torch.tensor(X[None, :, :], dtype=torch.float32, device=device)
            with torch.no_grad():
                pred = model(X_tensor).flatten().detach().cpu().numpy()
            low_ret = float(min(pred[0], pred[1]))
            high_ret = float(max(pred[0], pred[1]))
            latest = stock.df.iloc[-1]
            close = float(latest["close"])
            pred_low = max(close * (1.0 + low_ret), 0.01)
            pred_high = max(close * (1.0 + high_ret), pred_low)
            rows.append(
                {
                    "stock_code": stock.code,
                    "latest_date": pd.Timestamp(latest["date"]).date().isoformat(),
                    "close": close,
                    "pred_next_low_return": low_ret,
                    "pred_next_high_return": high_ret,
                    "pred_next_low": pred_low,
                    "pred_next_high": pred_high,
                    "ret5": float(latest.get("ret5", float("nan"))),
                    "rel_ret5": float(latest.get("rel_ret5", float("nan"))),
                }
            )
        except Exception as exc:
            issues.append(
                {
                    "stock_code": stock.code,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )

    if stock_codes is not None:
        order = {code: idx for idx, code in enumerate(stock_codes)}
        rows.sort(key=lambda row: order.get(str(row["stock_code"]), len(order)))
    else:
        rows.sort(key=lambda row: row["stock_code"])
    return rows, issues, checkpoint


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser."""

    parser = argparse.ArgumentParser(
        description="V5 Stage 2 latest next-day high/low prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=None,
        help="Processed parquet 目錄；若不指定，從 checkpoint metadata 讀取",
    )
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--stock-codes", nargs="*", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY)
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, checkpoint = load_price_checkpoint(args.model_path, device)
    processed_dir = args.processed_dir
    if processed_dir is None:
        ckpt_processed = checkpoint.get("processed_dir")
        processed_dir = Path(ckpt_processed) if ckpt_processed else ROOT_DIR / "data" / "processed_yahoo_v4_1000"

    rows, issues, checkpoint = latest_price_range_rows(
        raw_dir=args.raw_dir,
        processed_dir=processed_dir,
        model_path=args.model_path,
        stock_codes=normalize_stock_codes(args.stock_codes),
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8-sig")
    summary = {
        "model_path": str(args.model_path),
        "feature_version": checkpoint.get("feature_version"),
        "feature_count": len(checkpoint.get("feature_cols", [])),
        "target": checkpoint.get("target"),
        "raw_dir": str(args.raw_dir),
        "processed_dir": str(processed_dir),
        "requested_stock_count": len(args.stock_codes or []),
        "success_count": len(rows),
        "issue_count": len(issues),
        "latest_date_min": min((row["latest_date"] for row in rows), default=None),
        "latest_date_max": max((row["latest_date"] for row in rows), default=None),
        "output": str(args.output),
        "issues": issues,
    }
    args.summary_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
