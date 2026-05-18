"""
Phase 3：時序模型訓練
====================
資料來源 ：data/processed/*.parquet（由 feature_engineer.py 產出）
模型架構 ：預設 CNN + BiGRU + Attention，可用 --model lstm 跑舊 baseline
不平衡處理：CrossEntropyLoss + class_weight（方案 A）
輸出      ：models/<model>_best.pt（最佳驗證 loss checkpoint）

用法：
    python src/train.py                         # 訓練新版 attn_gru
    python src/train.py --model lstm            # 訓練舊版 LSTM baseline
    python src/train.py --evaluate              # 載入最佳權重，輸出測試集報告
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

# ── 路徑設定 ─────────────────────────────────────────────────────────
ROOT_DIR      = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
WEIGHTS_PATH  = PROCESSED_DIR / "class_weights.json"
MODEL_DIR     = ROOT_DIR / "models"

# ── 超參數 ────────────────────────────────────────────────────────────
DEFAULT_MODEL_NAME = "attn_gru"
MODEL_CHOICES = ("attn_gru", "lstm")
WINDOW_SIZE   = 20      # 輸入序列長度（交易日）
HIDDEN_SIZE   = 64      # RNN 隱藏層維度
NUM_LAYERS    = 2       # LSTM 堆疊層數
DROPOUT       = 0.2     # Dropout 比率
N_CLASSES     = 3       # 輸出類別數
BATCH_SIZE    = 256     # 批次大小
LR            = 1e-3    # Adam 學習率
MAX_EPOCHS    = 100     # 最大訓練 epoch
PATIENCE      = 10      # Early Stopping patience
SEED          = 42


def get_model_path(model_name: str = DEFAULT_MODEL_NAME) -> Path:
    """Return the default checkpoint path for a model name."""
    return MODEL_DIR / f"{model_name}_best.pt"


MODEL_PATH = get_model_path(DEFAULT_MODEL_NAME)

FEATURE_COLS: list[str] = [
    "close_ma5", "close_ma20", "close_ma60",
    "vol_ratio", "daily_return",
    "rsi14",
    "macd", "macd_signal", "macd_hist",
    "bb_pct",
    "kd_k", "kd_d",
]

# ── Logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# 資料集
# ══════════════════════════════════════════════════════════════════════

class StockSequenceDataset(Dataset):
    """Sliding-window 時序資料集。

    每個樣本為 (X, y)：
        X：shape (window_size, n_features)，已正規化
        y：int，標籤 0/1/2

    Args:
        sequences: list of (window_array, label) tuples
    """

    def __init__(self, sequences: list[tuple[np.ndarray, int]]) -> None:
        self.X = torch.tensor(
            np.stack([s[0] for s in sequences], axis=0), dtype=torch.float32
        )
        self.y = torch.tensor([s[1] for s in sequences], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def build_sequences(
    df: pd.DataFrame,
    scaler: StandardScaler,
    split: str,
    fit_scaler: bool = False,
) -> list[tuple[np.ndarray, int]]:
    """從單支股票 DataFrame 切出 sliding-window 序列。

    Args:
        df: 含特徵欄位、label、split 欄位的 DataFrame（按日期升序）
        scaler: StandardScaler 實例（fit_scaler=True 時會 fit）
        split: "train" / "val" / "test"
        fit_scaler: 是否在此次呼叫中 fit scaler（只對 train 做）

    Returns:
        list of (X_array, label) tuples
    """
    features = df[FEATURE_COLS].values

    if fit_scaler:
        # 只用 train 資料 fit
        train_mask = df["split"] == "train"
        scaler.fit(features[train_mask])

    features_scaled = scaler.transform(features)
    labels = df["label"].values
    splits = df["split"].values

    sequences: list[tuple[np.ndarray, int]] = []
    for i in range(WINDOW_SIZE, len(df)):
        # 序列的最後一筆必須屬於目標 split
        if splits[i] != split:
            continue
        window = features_scaled[i - WINDOW_SIZE: i]   # (window, n_feat)
        label  = int(labels[i])
        sequences.append((window, label))

    return sequences


def load_all_splits() -> tuple[
    StockSequenceDataset,
    StockSequenceDataset,
    StockSequenceDataset,
]:
    """讀取所有股票的 Parquet，合併成 train / val / test Dataset。

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    parquet_files = sorted(PROCESSED_DIR.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"找不到任何 Parquet 檔（{PROCESSED_DIR}）")

    train_seqs: list[tuple[np.ndarray, int]] = []
    val_seqs:   list[tuple[np.ndarray, int]] = []
    test_seqs:  list[tuple[np.ndarray, int]] = []

    for path in tqdm(parquet_files, desc="讀取資料", unit="支", ncols=70):
        df = pd.read_parquet(path).sort_values("date").reset_index(drop=True)
        scaler = StandardScaler()

        train_seqs += build_sequences(df, scaler, "train", fit_scaler=True)
        val_seqs   += build_sequences(df, scaler, "val")
        test_seqs  += build_sequences(df, scaler, "test")

    log.info(f"序列數量 → train={len(train_seqs)}, val={len(val_seqs)}, test={len(test_seqs)}")
    return (
        StockSequenceDataset(train_seqs),
        StockSequenceDataset(val_seqs),
        StockSequenceDataset(test_seqs),
    )


# ══════════════════════════════════════════════════════════════════════
# 模型架構
# ══════════════════════════════════════════════════════════════════════

class LSTMClassifier(nn.Module):
    """2 層 LSTM + Dropout + 全連接輸出層。

    Args:
        input_size:  特徵維度
        hidden_size: LSTM 隱藏層大小
        num_layers:  LSTM 堆疊層數
        dropout:     Dropout 比率
        n_classes:   輸出類別數

    Input shape:  (batch, seq_len, input_size)
    Output shape: (batch, n_classes)  ← 未經 Softmax（由 Loss 處理）
    """

    def __init__(
        self,
        input_size:  int = len(FEATURE_COLS),
        hidden_size: int = HIDDEN_SIZE,
        num_layers:  int = NUM_LAYERS,
        dropout:     float = DROPOUT,
        n_classes:   int = N_CLASSES,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc      = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            logits: (batch, n_classes)
        """
        out, _ = self.lstm(x)       # (batch, seq_len, hidden)
        last    = out[:, -1, :]     # 取最後一個時間步
        return self.fc(self.dropout(last))


class AttentionPooling(nn.Module):
    """Learn a weighted average over the time dimension."""

    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return attention-pooled context.

        Args:
            x: Tensor with shape (batch, seq_len, input_size).

        Returns:
            Tensor with shape (batch, input_size).
        """
        weights = torch.softmax(self.score(x), dim=1)
        return torch.sum(weights * x, dim=1)


class CNNGRUAttentionClassifier(nn.Module):
    """1D CNN + bidirectional GRU + attention pooling classifier.

    This architecture is still compact enough for the current dataset, but it
    reads the whole 20-day window instead of only the final recurrent state.
    The convolution block captures short local price/volume patterns, while
    attention lets the model emphasize the more informative days in the window.
    """

    def __init__(
        self,
        input_size: int = len(FEATURE_COLS),
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LAYERS,
        dropout: float = DROPOUT,
        n_classes: int = N_CLASSES,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(input_size, hidden_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.attention = AttentionPooling(hidden_size * 2, hidden_size)
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        x = x.transpose(1, 2)
        x = self.temporal_conv(x).transpose(1, 2)
        out, _ = self.gru(x)
        context = self.attention(out)
        return self.classifier(context)


def build_model(model_name: str = DEFAULT_MODEL_NAME) -> nn.Module:
    """Build a supported model by name."""
    if model_name == "attn_gru":
        return CNNGRUAttentionClassifier()
    if model_name == "lstm":
        return LSTMClassifier()
    raise ValueError(f"不支援的模型：{model_name}")


# ══════════════════════════════════════════════════════════════════════
# 訓練 / 評估工具
# ══════════════════════════════════════════════════════════════════════

def get_class_weights(device: torch.device) -> torch.Tensor:
    """從 class_weights.json 載入 class_weight 張量。"""
    if not WEIGHTS_PATH.exists():
        log.warning("找不到 class_weights.json，使用均等權重")
        return torch.ones(N_CLASSES, device=device)

    data = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    weights = [data["class_weights"][str(i)] for i in range(N_CLASSES)]
    log.info(f"class_weights：{weights}")
    return torch.tensor(weights, dtype=torch.float32, device=device)


def save_checkpoint(
    model: nn.Module,
    model_name: str,
    model_path: Path,
    epoch: int,
    val_loss: float,
    val_acc: float,
) -> None:
    """Save model weights with enough metadata for backtest/evaluation."""
    torch.save(
        {
            "model_name": model_name,
            "model_state_dict": model.state_dict(),
            "feature_cols": FEATURE_COLS,
            "window_size": WINDOW_SIZE,
            "epoch": epoch,
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "hyperparameters": {
                "hidden_size": HIDDEN_SIZE,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
                "batch_size": BATCH_SIZE,
                "lr": LR,
            },
        },
        model_path,
    )


def load_model_checkpoint(
    model_path: Path,
    device: torch.device,
    model_name: str | None = None,
) -> nn.Module:
    """Load either the new metadata checkpoint or the old raw state_dict."""
    checkpoint = torch.load(model_path, map_location=device)
    checkpoint_model_name = model_name
    state_dict = checkpoint

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        checkpoint_model_name = model_name or str(checkpoint.get("model_name", DEFAULT_MODEL_NAME))
        state_dict = checkpoint["model_state_dict"]

    if checkpoint_model_name is None:
        checkpoint_model_name = DEFAULT_MODEL_NAME

    model = build_model(checkpoint_model_name).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    training: bool,
) -> tuple[float, float]:
    """執行一個 epoch，回傳 (avg_loss, accuracy)。"""
    model.train() if training else model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss   = criterion(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * len(y)
            correct    += (logits.argmax(1) == y).sum().item()
            total      += len(y)

    return total_loss / total, correct / total


# ══════════════════════════════════════════════════════════════════════
# 主訓練流程
# ══════════════════════════════════════════════════════════════════════

def train(
    model_name: str = DEFAULT_MODEL_NAME,
    model_path: Path | None = None,
    max_epochs: int = MAX_EPOCHS,
    patience: int = PATIENCE,
) -> None:
    """主訓練流程：載入資料 → 訓練 → Early Stopping → 儲存最佳模型。"""
    if model_name not in MODEL_CHOICES:
        raise ValueError(f"不支援的模型：{model_name}")

    model_path = model_path or get_model_path(model_name)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("=" * 60)
    log.info("Phase 3 時序模型訓練開始")
    log.info(f"Model：{model_name}")
    log.info(f"Device：{device}")
    log.info(f"超參數：window={WINDOW_SIZE}, hidden={HIDDEN_SIZE}, "
             f"layers={NUM_LAYERS}, dropout={DROPOUT}, lr={LR}")
    log.info("=" * 60)

    # ── 資料 ──────────────────────────────────────────────────────────
    train_ds, val_ds, _ = load_all_splits()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # ── 模型、Loss、Optimizer ─────────────────────────────────────────
    model     = build_model(model_name).to(device)
    weights   = get_class_weights(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── 訓練迴圈 ──────────────────────────────────────────────────────
    best_val_loss = float("inf")
    patience_cnt  = 0
    history: list[dict] = []

    for epoch in range(1, max_epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer, device, training=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion, None,      device, training=False)
        scheduler.step(va_loss)

        history.append({"epoch": epoch, "tr_loss": tr_loss, "tr_acc": tr_acc,
                         "va_loss": va_loss, "va_acc": va_acc})

        improved = va_loss < best_val_loss
        marker   = " ★" if improved else ""
        log.info(
            f"Epoch {epoch:3d}/{max_epochs}  "
            f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:.3f}  "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.3f}{marker}"
        )

        if improved:
            best_val_loss = va_loss
            patience_cnt  = 0
            save_checkpoint(model, model_name, model_path, epoch, va_loss, va_acc)
        else:
            patience_cnt += 1
            if patience_cnt >= patience:
                log.info(f"Early Stopping 觸發（patience={patience}）")
                break

    # ── 儲存訓練歷程 ──────────────────────────────────────────────────
    history_path = MODEL_DIR / f"{model_name}_train_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    (MODEL_DIR / "train_history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    log.info(f"訓練歷程已儲存：{history_path.relative_to(ROOT_DIR)}")
    log.info(f"最佳驗證 loss：{best_val_loss:.4f}（模型：{model_path.relative_to(ROOT_DIR)}）")
    log.info("=" * 60)


# ══════════════════════════════════════════════════════════════════════
# 評估流程
# ══════════════════════════════════════════════════════════════════════

def evaluate(
    model_name: str = DEFAULT_MODEL_NAME,
    model_path: Path | None = None,
) -> None:
    """載入最佳模型，輸出測試集的分類報告與混淆矩陣。"""
    model_path = model_path or get_model_path(model_name)
    if not model_path.exists():
        log.error(f"找不到模型檔：{model_path}，請先執行訓練")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_ds = load_all_splits()
    test_loader   = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = load_model_checkpoint(model_path, device, model_name)

    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for X, y in test_loader:
            X = X.to(device)
            preds = model(X).argmax(1).cpu().tolist()
            all_preds  += preds
            all_labels += y.tolist()

    label_names = ["Sell(0)", "Hold(1)", "Buy(2)"]
    print("\n── 測試集分類報告 ──")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=label_names,
        digits=4,
        zero_division=0,
    ))
    print("── 混淆矩陣 ──")
    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=label_names, columns=label_names)
    print(cm_df.to_string())


# ══════════════════════════════════════════════════════════════════════
# 主程式
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 3 時序模型訓練")
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default=DEFAULT_MODEL_NAME,
        help="模型架構，預設使用 CNN + BiGRU + Attention",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="自訂模型 checkpoint 路徑",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=MAX_EPOCHS,
        help="最大訓練 epoch",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=PATIENCE,
        help="Early stopping patience",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="載入最佳模型，輸出測試集報告（不訓練）",
    )
    args = parser.parse_args()

    if args.evaluate:
        evaluate(args.model, args.model_path)
    else:
        train(args.model, args.model_path, args.epochs, args.patience)
