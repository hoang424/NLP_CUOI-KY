"""Kiến trúc Deep Learning PyTorch: Multi-Layer Perceptron (MLP) đa nhãn trên đặc trưng TF-IDF."""

from __future__ import annotations

import contextlib
import copy
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import f1_score

from src.config import DEFAULT_THRESHOLD, MODELS_DIR, RANDOM_STATE
from src.evaluation.metrics import _safe_macro_ap
from src.models.ml_models import THRESHOLD_GRID, apply_thresholds, tune_per_label_thresholds

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - chỉ yêu cầu khi chạy nhánh PyTorch
    torch = None
    nn = None


def _require_torch() -> None:
    if torch is None or nn is None:
        raise ImportError(
            "Cần cài đặt PyTorch để sử dụng TFIDFMLPClassifier: pip install torch"
        )


if nn is not None:

    class TFIDFMLPClassifier(nn.Module):
        """Mô hình MLP đa nhãn (Linear -> BatchNorm1d -> GELU -> Dropout) trên vector TF-IDF."""

        def __init__(
            self,
            input_dim: int,
            num_classes: int,
            hidden_dims: Sequence[int] = (512, 256),
            dropout: float = 0.4,
            input_dropout: float = 0.2,
        ) -> None:
            super().__init__()
            self.input_dim = int(input_dim)
            self.num_classes = int(num_classes)
            self.hidden_dims = tuple(int(h) for h in hidden_dims)
            self.dropout_rate = float(dropout)
            self.input_dropout_rate = float(input_dropout)

            layers: list[nn.Module] = []
            if self.input_dropout_rate > 0.0:
                layers.append(nn.Dropout(self.input_dropout_rate))

            prev_dim = self.input_dim
            for h_dim in self.hidden_dims:
                layers.extend(
                    [
                        nn.Linear(prev_dim, h_dim),
                        nn.BatchNorm1d(h_dim),
                        nn.GELU(),
                        nn.Dropout(self.dropout_rate),
                    ]
                )
                prev_dim = h_dim

            layers.append(nn.Linear(prev_dim, self.num_classes))
            self.net = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

else:

    class TFIDFMLPClassifier:  # pragma: no cover
        """Placeholder báo lỗi rõ ràng khi chưa cài PyTorch."""

        def __init__(self, *args, **kwargs) -> None:
            _require_torch()


def make_sparse_dataloader(
    x_matrix: Any,
    labels: np.ndarray | None = None,
    batch_size: int = 256,
    shuffle: bool = False,
    pin_memory: bool = False,
    seed: int = RANDOM_STATE,
) -> Any:
    """Tạo DataLoader PyTorch giải nén từng mini-batch từ ma trận thưa CSR hoặc numpy array."""
    _require_torch()
    from torch.utils.data import DataLoader, Dataset

    is_sparse = hasattr(x_matrix, "tocsr")
    x_data = x_matrix.tocsr() if is_sparse else np.asarray(x_matrix, dtype=np.float32)
    n_samples = int(x_data.shape[0])
    y_data = np.asarray(labels, dtype=np.float32) if labels is not None else None

    class _IndexDataset(Dataset):
        def __len__(self) -> int:
            return n_samples

        def __getitem__(self, idx: int) -> int:
            return idx

    def _collate(indices: list[int]):
        idx_arr = np.asarray(indices, dtype=np.int64)
        if is_sparse:
            x_batch = x_data[idx_arr].toarray().astype(np.float32, copy=False)
        else:
            x_batch = np.asarray(x_data[idx_arr], dtype=np.float32)
        x_tensor = torch.from_numpy(x_batch)
        if y_data is None:
            return (x_tensor,)
        y_batch = np.asarray(y_data[idx_arr], dtype=np.float32)
        return x_tensor, torch.from_numpy(y_batch)

    generator = None
    drop_last = False
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        if n_samples > batch_size and (n_samples % batch_size == 1):
            drop_last = True

    return DataLoader(
        _IndexDataset(),
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=drop_last,
        collate_fn=_collate,
        pin_memory=bool(pin_memory),
        generator=generator,
    )


def compute_pos_weights(
    y_train: np.ndarray,
    max_weight: float = 3.5,
    mode: str = "sqrt",
):
    """Tính vector pos_weight cho BCEWithLogitsLoss để cân bằng lớp đa nhãn."""
    _require_torch()
    y_arr = np.asarray(y_train, dtype=np.float32)
    pos_counts = np.clip(y_arr.sum(axis=0), 1.0, None)
    neg_counts = len(y_arr) - pos_counts
    ratio = neg_counts / pos_counts
    if mode in {"sqrt", "dampened"}:
        ratio = np.sqrt(np.clip(ratio, 1.0, None))
    raw_weights = np.clip(ratio, 1.0, max_weight)
    return torch.tensor(raw_weights, dtype=torch.float32)


def _autocast_ctx(amp_enabled: bool):
    if not amp_enabled:
        return contextlib.nullcontext()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast("cuda", enabled=True)
    return torch.cuda.amp.autocast(enabled=True)  # pragma: no cover


def _make_grad_scaler(amp_enabled: bool):
    if not amp_enabled:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)  # pragma: no cover


def predict_mlp_probs(
    model: Any,
    data_loader: Any,
    device: str = "cpu",
) -> np.ndarray:
    """Dự đoán xác suất sigmoid trên toàn bộ DataLoader."""
    _require_torch()
    model.eval()
    probs_batches = []
    with torch.no_grad():
        for batch in data_loader:
            x_batch = batch[0].to(device)
            logits = model(x_batch)
            probs = torch.sigmoid(logits.float()).cpu().numpy()
            probs_batches.append(probs)
    return np.vstack(probs_batches).astype(np.float32)


def train_mlp_multilabel(
    model: Any,
    train_loader: Any,
    val_loader: Any,
    y_val: np.ndarray,
    epochs: int = 15,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    pos_weight: Any = None,
    patience: int = 4,
    device: str = "cpu",
    use_scheduler: bool = True,
    scheduler_type: str = "onecycle",
    use_amp: bool = True,
    tune_val_thresholds_each_epoch: bool = True,
) -> tuple[Any, dict[str, list[float]]]:
    """Huấn luyện mô hình MLP đa nhãn với Early Stopping theo val Macro PR-AUC."""
    _require_torch()
    if str(device) == "cpu":
        torch.set_num_threads(max(4, os.cpu_count() or 4))
    torch.manual_seed(RANDOM_STATE)
    model = model.to(device)

    weight_tensor = pos_weight.to(device) if pos_weight is not None else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    amp_enabled = bool(use_amp and str(device).startswith("cuda") and torch.cuda.is_available())
    scaler = _make_grad_scaler(amp_enabled)

    scheduler: Any = None
    step_per_batch = False
    if use_scheduler and len(train_loader) > 0:
        sched_key = scheduler_type.lower()
        if sched_key == "onecycle":
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=lr,
                total_steps=max(1, epochs * len(train_loader)),
                pct_start=0.15,
            )
            step_per_batch = True
        elif sched_key == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
            )
        elif sched_key == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5
            )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_macro_f1": [],
        "val_micro_f1": [],
        "val_macro_ap": [],
    }
    best_monitor = -1.0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    y_val_int = np.asarray(y_val, dtype=int)

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        total_items = 0
        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(amp_enabled):
                logits = model(x_batch)
                loss = criterion(logits, y_batch)

            if scaler is not None:
                prev_scale = scaler.get_scale()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                scaler.step(optimizer)
                scaler.update()
                step_ok = scaler.get_scale() >= prev_scale
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                step_ok = True

            if scheduler is not None and step_per_batch and step_ok:
                scheduler.step()

            total_loss += float(loss.item()) * len(x_batch)
            total_items += len(x_batch)

        train_loss = total_loss / max(1, total_items)

        model.eval()
        val_loss_sum = 0.0
        val_items = 0
        val_probs_list = []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                with _autocast_ctx(amp_enabled):
                    logits = model(x_batch)
                    loss = criterion(logits, y_batch)
                val_loss_sum += float(loss.item()) * len(x_batch)
                val_items += len(x_batch)
                val_probs_list.append(torch.sigmoid(logits.float()).cpu().numpy())

        val_loss = val_loss_sum / max(1, val_items)
        val_probs = np.vstack(val_probs_list)
        val_macro_ap = _safe_macro_ap(y_val_int, val_probs)
        if tune_val_thresholds_each_epoch:
            epoch_thresh = tune_per_label_thresholds(y_val_int, val_probs, grid=THRESHOLD_GRID)
            val_preds = apply_thresholds(
                val_probs, thresholds=epoch_thresh, ensure_non_empty=True
            )
        else:
            val_preds = apply_thresholds(
                val_probs, thresholds=DEFAULT_THRESHOLD, ensure_non_empty=True
            )
        val_macro = float(f1_score(y_val_int, val_preds, average="macro", zero_division=0))
        val_micro = float(f1_score(y_val_int, val_preds, average="micro", zero_division=0))
        monitor_score = val_macro_ap if y_val_int.sum() > 0 else val_macro

        if scheduler is not None and not step_per_batch:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(monitor_score)
            else:
                scheduler.step()

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_macro_f1"].append(round(val_macro, 4))
        history["val_micro_f1"].append(round(val_micro, 4))
        history["val_macro_ap"].append(round(val_macro_ap, 4))

        if monitor_score > best_monitor:
            best_monitor = monitor_score
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, history


def save_mlp_checkpoint(
    model: TFIDFMLPClassifier,
    thresholds: list[float] | np.ndarray,
    path: Path = MODELS_DIR / "mlp.pt",
) -> Path:
    """Lưu trọng số và cấu hình MLP xuống đĩa."""
    _require_torch()
    path.parent.mkdir(parents=True, exist_ok=True)
    thresh_list = (
        thresholds.tolist() if isinstance(thresholds, np.ndarray) else list(thresholds)
    )
    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": int(model.input_dim),
            "num_classes": int(model.num_classes),
            "hidden_dims": list(model.hidden_dims),
            "dropout": float(model.dropout_rate),
            "input_dropout": float(model.input_dropout_rate),
            "thresholds": thresh_list,
        },
        path,
    )
    return path


def load_mlp_checkpoint(
    path: Path = MODELS_DIR / "mlp.pt",
    device: str = "cpu",
) -> dict[str, Any]:
    """Nạp mô hình MLP đã lưu cùng cấu hình kiến trúc và ngưỡng."""
    _require_torch()
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy checkpoint MLP tại {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TFIDFMLPClassifier(
        input_dim=int(ckpt["input_dim"]),
        num_classes=int(ckpt["num_classes"]),
        hidden_dims=tuple(int(h) for h in ckpt.get("hidden_dims", (512, 256))),
        dropout=float(ckpt.get("dropout", 0.4)),
        input_dropout=float(ckpt.get("input_dropout", 0.2)),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return {
        "model": model,
        "input_dim": int(ckpt["input_dim"]),
        "hidden_dims": tuple(int(h) for h in ckpt.get("hidden_dims", (512, 256))),
        "thresholds": ckpt.get("thresholds"),
    }
