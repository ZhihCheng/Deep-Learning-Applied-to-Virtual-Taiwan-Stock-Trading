"""
Train the V5 Stage 2 next-day high/low predictor.

Stage 1 chooses the stocks. This script adds Stage 2: for each selected stock,
predict the next trading day's low and
high relative to the latest close.  The targets are:

    next_low_return  = next_day_low  / current_close - 1
    next_high_return = next_day_high / current_close - 1

Using relative targets keeps the regression scale stable across cheap and
expensive stocks, while inference can convert the prediction back to prices.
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from train import (  # noqa: E402
    CNNGRUAttentionClassifier,
    FEATURE_COLS as V2_FEATURE_COLS,
    WINDOW_SIZE,
)

PROCESSED_DIR = ROOT_DIR / "data" / "processed_yahoo_v4_1000"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

DEFAULT_MODEL_PATH = MODEL_DIR / "v5_price_range.pt"
DEFAULT_HISTORY_PATH = MODEL_DIR / "v5_price_range_history.json"
DEFAULT_SUMMARY_PATH = REPORT_DIR / "v5_price_range_summary.json"
DEFAULT_PREDICTIONS_PATH = REPORT_DIR / "v5_price_range_test_predictions.csv"

SEED = 42
DEFAULT_EPOCHS = 30
DEFAULT_PATIENCE = 6
DEFAULT_BATCH_SIZE = 1024
DEFAULT_LR = 1e-3
DEFAULT_TARGET_CLIP = 0.35
TARGET_COLUMNS = ["next_low_return", "next_high_return"]
EXTRA_META_COLUMNS = [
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
]

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class PriceRangeData:
    """In-memory sequence data and metadata for one split."""

    X: np.ndarray
    y: np.ndarray
    meta: pd.DataFrame


class PriceRangeDataset(Dataset):
    """Torch dataset for next-day low/high regression."""

    def __init__(self, data: PriceRangeData) -> None:
        self.X = torch.tensor(data.X, dtype=torch.float32)
        self.y = torch.tensor(data.y, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def load_feature_cols(feature_version: str) -> list[str]:
    """Return feature columns for V2 or V4 processed datasets."""

    if feature_version == "v4":
        from feature_engineer_v4 import FEATURE_COLS as v4_cols  # noqa: E402

        return list(v4_cols)
    return list(V2_FEATURE_COLS)


def parse_splits(values: list[str]) -> tuple[str, ...]:
    """Validate split names and keep input order without duplicates."""

    valid = {"train", "val", "test"}
    splits = tuple(dict.fromkeys(values))
    unknown = sorted(set(splits) - valid)
    if unknown:
        raise ValueError(f"未知 split：{', '.join(unknown)}")
    return splits


def build_price_model(feature_cols: list[str]) -> torch.nn.Module:
    """Build a compact CNN + BiGRU + attention regressor with two outputs."""

    return CNNGRUAttentionClassifier(
        input_size=len(feature_cols),
        n_classes=len(TARGET_COLUMNS),
    )


def _meta_float(value: Any) -> float:
    """Convert optional metadata values to a finite float."""

    if isinstance(value, pd.Series):
        value = value.iloc[0] if not value.empty else np.nan
    try:
        value_float = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not np.isfinite(value_float):
        return 0.0
    return value_float


def _empty_split() -> PriceRangeData:
    """Create an empty split with the expected structure."""

    meta_cols = [
        "date",
        "next_date",
        "stock_code",
        "close",
        "true_next_low",
        "true_next_high",
        "true_next_close",
        *TARGET_COLUMNS,
        *EXTRA_META_COLUMNS,
    ]
    return PriceRangeData(
        X=np.empty((0, WINDOW_SIZE, 0), dtype=np.float32),
        y=np.empty((0, len(TARGET_COLUMNS)), dtype=np.float32),
        meta=pd.DataFrame(columns=meta_cols),
    )


def load_price_range_data(
    processed_dir: Path,
    scaler_fit_splits: tuple[str, ...],
    feature_cols: list[str],
    target_clip: float,
    limit_stocks: int = 0,
) -> dict[str, PriceRangeData]:
    """Load processed parquet files and build next-day range sequences.

    The input window ends on the current trading day.  The regression target is
    the next available trading day's high/low relative to the current close.
    """

    parquet_files = sorted(processed_dir.glob("*.parquet"))
    if limit_stocks > 0:
        parquet_files = parquet_files[:limit_stocks]
    if not parquet_files:
        raise FileNotFoundError(f"找不到 processed parquet：{processed_dir}")

    split_rows: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_targets: dict[str, list[np.ndarray]] = {"train": [], "val": [], "test": []}
    split_meta: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    skipped: list[dict[str, str]] = []

    for path in tqdm(parquet_files, desc="讀取 V5 range 資料", unit="檔", ncols=80):
        try:
            df = pd.read_parquet(path).sort_values("date").reset_index(drop=True)
            missing = [col for col in feature_cols if col not in df.columns]
            if missing:
                raise ValueError(f"missing feature cols: {missing}")
            required = {"date", "split", "close", "low", "high", "stock_code_id"}
            missing_required = sorted(required - set(df.columns))
            if missing_required:
                raise ValueError(f"missing required cols: {missing_required}")

            fit_mask = df["split"].isin(scaler_fit_splits)
            if not fit_mask.any():
                raise ValueError(f"沒有可用於 scaler fit 的 split：{scaler_fit_splits}")

            scaler = StandardScaler()
            features = df[feature_cols].to_numpy(dtype=np.float32)
            scaler.fit(features[fit_mask])
            features_scaled = scaler.transform(features).astype(np.float32)

            for idx in range(WINDOW_SIZE - 1, len(df) - 1):
                split = str(df.loc[idx, "split"])
                if split not in split_rows:
                    continue

                close = float(df.loc[idx, "close"])
                next_low = float(df.loc[idx + 1, "low"])
                next_high = float(df.loc[idx + 1, "high"])
                next_close = float(df.loc[idx + 1, "close"])
                if close <= 0 or next_low <= 0 or next_high <= 0 or next_close <= 0:
                    continue

                low_ret = next_low / close - 1.0
                high_ret = next_high / close - 1.0
                if not np.isfinite(low_ret) or not np.isfinite(high_ret):
                    continue

                low_ret = float(np.clip(low_ret, -target_clip, target_clip))
                high_ret = float(np.clip(high_ret, -target_clip, target_clip))
                low_ret, high_ret = sorted((low_ret, high_ret))

                meta_row: dict[str, Any] = {
                    "date": pd.Timestamp(df.loc[idx, "date"]).date().isoformat(),
                    "next_date": pd.Timestamp(df.loc[idx + 1, "date"]).date().isoformat(),
                    "stock_code": str(df.loc[idx, "stock_code_id"]),
                    "close": close,
                    "true_next_low": next_low,
                    "true_next_high": next_high,
                    "true_next_close": next_close,
                    "next_low_return": low_ret,
                    "next_high_return": high_ret,
                }
                for col in EXTRA_META_COLUMNS:
                    if col in df.columns:
                        meta_row[col] = _meta_float(df.loc[idx, col])

                window = features_scaled[idx - WINDOW_SIZE + 1 : idx + 1]
                split_rows[split].append(window)
                split_targets[split].append(
                    np.array([low_ret, high_ret], dtype=np.float32)
                )
                split_meta[split].append(meta_row)
        except Exception as exc:
            skipped.append({"stock_code": path.stem, "reason": f"{type(exc).__name__}: {exc}"})

    result: dict[str, PriceRangeData] = {}
    for split in ("train", "val", "test"):
        if split_rows[split]:
            result[split] = PriceRangeData(
                X=np.stack(split_rows[split], axis=0).astype(np.float32),
                y=np.stack(split_targets[split], axis=0).astype(np.float32),
                meta=pd.DataFrame(split_meta[split]),
            )
        else:
            empty = _empty_split()
            result[split] = PriceRangeData(
                X=np.empty((0, WINDOW_SIZE, len(feature_cols)), dtype=np.float32),
                y=empty.y,
                meta=empty.meta,
            )
        log.info("%s samples=%d", split, len(result[split].y))

    if skipped:
        log.warning("略過 %d 檔資料；前 10 筆：%s", len(skipped), skipped[:10])
    return result


def make_loader(
    data: PriceRangeData,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Create a DataLoader for one split."""

    return DataLoader(
        PriceRangeDataset(data),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
    )


def ordered_range_predictions(pred: np.ndarray) -> np.ndarray:
    """Ensure the first output is low-return and the second is high-return."""

    low = np.minimum(pred[:, 0], pred[:, 1])
    high = np.maximum(pred[:, 0], pred[:, 1])
    return np.stack([low, high], axis=1)


def predict_arrays(
    model: torch.nn.Module,
    data: PriceRangeData,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """Predict all samples in one split."""

    if len(data.y) == 0:
        return np.empty((0, len(TARGET_COLUMNS)), dtype=np.float32)
    model.eval()
    preds: list[np.ndarray] = []
    loader = make_loader(data, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for X, _ in loader:
            X = X.to(device)
            pred = model(X).detach().cpu().numpy()
            preds.append(pred)
    return ordered_range_predictions(np.concatenate(preds, axis=0))


def evaluate_data(
    model: torch.nn.Module,
    data: PriceRangeData,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    """Evaluate range prediction quality on one split."""

    if len(data.y) == 0:
        return {
            "samples": 0.0,
            "loss": 0.0,
            "low_mae_pct": 0.0,
            "high_mae_pct": 0.0,
            "range_mae_pct": 0.0,
            "low_bias_pct": 0.0,
            "high_bias_pct": 0.0,
            "buy_limit_fill_rate": 0.0,
            "sell_limit_fill_rate": 0.0,
        }

    pred = predict_arrays(model, data, device, batch_size)
    true = data.y.astype(np.float32)
    loss = float(np.mean(np.abs(pred - true)))
    low_error = pred[:, 0] - true[:, 0]
    high_error = pred[:, 1] - true[:, 1]
    return {
        "samples": float(len(true)),
        "loss": loss,
        "low_mae_pct": float(np.mean(np.abs(low_error))),
        "high_mae_pct": float(np.mean(np.abs(high_error))),
        "range_mae_pct": float(np.mean(np.abs(pred - true))),
        "low_bias_pct": float(np.mean(low_error)),
        "high_bias_pct": float(np.mean(high_error)),
        "buy_limit_fill_rate": float(np.mean(true[:, 0] <= pred[:, 0])),
        "sell_limit_fill_rate": float(np.mean(true[:, 1] >= pred[:, 1])),
    }


def run_train_epoch(
    model: torch.nn.Module,
    data: PriceRangeData,
    device: torch.device,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Run one training epoch."""

    model.train()
    loader = make_loader(data, batch_size=batch_size, shuffle=True)
    total_loss = 0.0
    total_samples = 0
    for X, y in loader:
        X = X.to(device)
        y = y.to(device)
        pred = model(X)
        low = torch.minimum(pred[:, 0], pred[:, 1])
        high = torch.maximum(pred[:, 0], pred[:, 1])
        pred_ordered = torch.stack([low, high], dim=1)
        loss = F.smooth_l1_loss(pred_ordered, y)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item()) * int(y.shape[0])
        total_samples += int(y.shape[0])
    return total_loss / max(total_samples, 1)


def save_checkpoint(
    model: torch.nn.Module,
    model_path: Path,
    epoch: int,
    val_metrics: dict[str, float],
    args: argparse.Namespace,
    feature_cols: list[str],
) -> None:
    """Save V5 Stage 2 checkpoint."""

    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": "v5_price_range_regressor",
            "model_state_dict": model.state_dict(),
            "feature_cols": feature_cols,
            "feature_version": args.feature_version,
            "window_size": WINDOW_SIZE,
            "target": "next_day_high_low_return",
            "target_columns": TARGET_COLUMNS,
            "processed_dir": str(args.processed_dir),
            "train_splits": list(args.train_splits),
            "epoch": epoch,
            "val_metrics": val_metrics,
            "hyperparameters": {
                "lr": args.lr,
                "batch_size": args.batch_size,
                "target_clip": args.target_clip,
            },
        },
        model_path,
    )


def load_price_checkpoint(
    model_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load a V5 Stage 2 checkpoint."""

    checkpoint = torch.load(model_path, map_location=device)
    feature_cols = list(checkpoint.get("feature_cols", V2_FEATURE_COLS))
    model = build_price_model(feature_cols).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def write_predictions(
    model: torch.nn.Module,
    data: PriceRangeData,
    device: torch.device,
    batch_size: int,
    output: Path,
) -> None:
    """Write detailed predictions for one split."""

    if len(data.y) == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame().to_csv(output, index=False, encoding="utf-8-sig")
        return

    pred = predict_arrays(model, data, device, batch_size)
    meta = data.meta.copy()
    meta["pred_next_low_return"] = pred[:, 0]
    meta["pred_next_high_return"] = pred[:, 1]
    meta["pred_next_low"] = meta["close"].astype(float) * (1.0 + pred[:, 0])
    meta["pred_next_high"] = meta["close"].astype(float) * (1.0 + pred[:, 1])
    meta["low_abs_error_pct"] = (
        meta["pred_next_low"].astype(float) - meta["true_next_low"].astype(float)
    ).abs() / meta["close"].astype(float)
    meta["high_abs_error_pct"] = (
        meta["pred_next_high"].astype(float) - meta["true_next_high"].astype(float)
    ).abs() / meta["close"].astype(float)
    output.parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(output, index=False, encoding="utf-8-sig")


def train(args: argparse.Namespace) -> None:
    """Train and evaluate the V5 Stage 2 model."""

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    args.train_splits = parse_splits(args.train_splits)
    feature_cols = load_feature_cols(args.feature_version)
    data = load_price_range_data(
        args.processed_dir,
        args.train_splits,
        feature_cols,
        target_clip=args.target_clip,
        limit_stocks=args.limit_stocks,
    )
    train_parts = [data[split] for split in args.train_splits]
    if not train_parts or sum(len(part.y) for part in train_parts) == 0:
        raise ValueError("訓練資料為空")

    train_data = PriceRangeData(
        X=np.concatenate([part.X for part in train_parts], axis=0),
        y=np.concatenate([part.y for part in train_parts], axis=0),
        meta=pd.concat([part.meta for part in train_parts], ignore_index=True),
    )
    val_data = data[args.val_split]
    test_data = data[args.test_split]
    if len(val_data.y) == 0 and not args.final_fit:
        raise ValueError("驗證資料為空；可改用 --final-fit")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_price_model(feature_cols).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
    )

    best_val = float("inf")
    patience_count = 0
    history: list[dict[str, Any]] = []

    log.info("=" * 60)
    log.info("V5 Stage 2 next-day high/low 訓練開始")
    log.info("Device: %s", device)
    log.info("Processed dir: %s", args.processed_dir)
    log.info("Feature version: %s (%d features)", args.feature_version, len(feature_cols))
    log.info("Train samples: %d", len(train_data.y))
    log.info("=" * 60)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_train_epoch(
            model,
            train_data,
            device,
            args.batch_size,
            optimizer,
        )
        train_metrics = evaluate_data(model, train_data, device, args.batch_size)
        if args.final_fit:
            val_metrics = train_metrics
            val_score = train_metrics["range_mae_pct"]
        else:
            val_metrics = evaluate_data(model, val_data, device, args.batch_size)
            val_score = val_metrics["range_mae_pct"]
            scheduler.step(val_score)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        improved = val_score < best_val
        marker = " *" if improved else ""
        log.info(
            "Epoch %3d/%d train_loss=%.5f val_range_mae=%.5f "
            "val_low_mae=%.5f val_high_mae=%.5f%s",
            epoch,
            args.epochs,
            train_loss,
            val_metrics["range_mae_pct"],
            val_metrics["low_mae_pct"],
            val_metrics["high_mae_pct"],
            marker,
        )

        if improved:
            best_val = val_score
            patience_count = 0
            save_checkpoint(model, args.model_path, epoch, val_metrics, args, feature_cols)
        else:
            patience_count += 1
            if not args.final_fit and patience_count >= args.patience:
                log.info("Early stopping triggered (patience=%d)", args.patience)
                break

    args.history_path.parent.mkdir(parents=True, exist_ok=True)
    args.history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    model, checkpoint = load_price_checkpoint(args.model_path, device)
    val_metrics = evaluate_data(model, val_data, device, args.batch_size)
    test_metrics = evaluate_data(model, test_data, device, args.batch_size)
    write_predictions(model, test_data, device, args.batch_size, args.predictions_output)

    summary = {
        "model_path": str(args.model_path),
        "processed_dir": str(args.processed_dir),
        "feature_version": args.feature_version,
        "feature_count": len(feature_cols),
        "target": "next_day_high_low_return",
        "target_columns": TARGET_COLUMNS,
        "train_splits": list(args.train_splits),
        "val_split": args.val_split,
        "test_split": args.test_split,
        "epoch": checkpoint.get("epoch"),
        "train_samples": int(len(train_data.y)),
        "val_samples": int(len(val_data.y)),
        "test_samples": int(len(test_data.y)),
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
    """Evaluate an existing V5 Stage 2 checkpoint."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_price_checkpoint(args.model_path, device)
    feature_cols = list(checkpoint.get("feature_cols", load_feature_cols(args.feature_version)))
    train_splits = parse_splits(list(checkpoint.get("train_splits", args.train_splits)))
    processed_dir = args.processed_dir or Path(checkpoint.get("processed_dir", PROCESSED_DIR))
    data = load_price_range_data(
        processed_dir,
        train_splits,
        feature_cols,
        target_clip=args.target_clip,
        limit_stocks=args.limit_stocks,
    )
    val_metrics = evaluate_data(model, data[args.val_split], device, args.batch_size)
    test_metrics = evaluate_data(model, data[args.test_split], device, args.batch_size)
    write_predictions(model, data[args.test_split], device, args.batch_size, args.predictions_output)
    summary = {
        "model_path": str(args.model_path),
        "processed_dir": str(processed_dir),
        "feature_version": checkpoint.get("feature_version"),
        "feature_count": len(feature_cols),
        "target": checkpoint.get("target"),
        "target_columns": checkpoint.get("target_columns"),
        "train_splits": list(train_splits),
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

    parser = argparse.ArgumentParser(
        description="V5 Stage 2：預測下一交易日 high/low",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--history-path", type=Path, default=DEFAULT_HISTORY_PATH)
    parser.add_argument("--summary-output", type=Path, default=DEFAULT_SUMMARY_PATH)
    parser.add_argument("--predictions-output", type=Path, default=DEFAULT_PREDICTIONS_PATH)
    parser.add_argument("--feature-version", choices=["v2", "v4"], default="v4")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--patience", type=int, default=DEFAULT_PATIENCE)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--target-clip", type=float, default=DEFAULT_TARGET_CLIP)
    parser.add_argument("--train-splits", nargs="+", default=["train"])
    parser.add_argument("--val-split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--test-split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--limit-stocks", type=int, default=0, help="除錯用，只讀前 N 檔")
    parser.add_argument("--final-fit", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    return parser


def main() -> None:
    """CLI entrypoint."""

    args = build_parser().parse_args()
    if args.epochs <= 0:
        raise ValueError("--epochs 必須大於 0")
    if args.patience <= 0:
        raise ValueError("--patience 必須大於 0")
    if args.batch_size <= 0:
        raise ValueError("--batch-size 必須大於 0")
    if args.lr <= 0:
        raise ValueError("--lr 必須大於 0")
    if args.target_clip <= 0:
        raise ValueError("--target-clip 必須大於 0")

    if args.evaluate:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
