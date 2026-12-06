"""Các mô hình Machine Learning truyền thống trên đặc trưng TF-IDF/BoW."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.config import MODELS_DIR, RANDOM_STATE

THRESHOLD_GRID: np.ndarray = np.round(np.linspace(0.05, 0.85, 81), 2)


def get_linear_svm(
    c: float = 0.25,
    use_calibration: bool = True,
    class_weight: str | None = None,
):
    """Mô hình ML #2: Linear SVM (hiệu chỉnh xác suất Platt) bọc OneVsRestClassifier."""
    base_svm = LinearSVC(
        C=c,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        dual="auto",
    )
    if use_calibration:
        base_svm = CalibratedClassifierCV(base_svm, cv=3)
    return OneVsRestClassifier(base_svm, n_jobs=-1)


def get_logistic_regression(
    c: float = 2.0,
    class_weight: str | None = "balanced",
):
    """Mô hình ML #3: Logistic Regression bọc OneVsRestClassifier."""
    return OneVsRestClassifier(
        LogisticRegression(
            C=c,
            max_iter=1000,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        ),
        n_jobs=-1,
    )


def get_naive_bayes(alpha: float = 0.05):
    """Mô hình ML #1: Multinomial Naive Bayes bọc OneVsRestClassifier."""
    return OneVsRestClassifier(MultinomialNB(alpha=alpha), n_jobs=-1)


def get_random_forest(n_estimators: int = 200):
    """Mô hình bổ sung: Random Forest hỗ trợ trực tiếp đầu ra đa nhãn."""
    return RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def get_all_tfidf_models() -> dict[str, tuple[str, object]]:
    """Trả về 3 mô hình ML truyền thống sử dụng chung đầu vào TF-IDF."""
    return {
        "multinomial_nb": ("Multinomial NB (TF-IDF)", get_naive_bayes(alpha=0.1)),
        "linear_svm": ("Linear SVM (TF-IDF)", get_linear_svm(c=0.1, use_calibration=True, class_weight=None)),
        "logistic_regression": (
            "Logistic Regression (TF-IDF)",
            get_logistic_regression(c=5.0, class_weight=None),
        ),
    }


def predict_probabilities(model: object, features) -> np.ndarray:
    """Trả về ma trận xác suất [0, 1] cho mỗi nhãn (hỗ trợ cả LinearSVC)."""
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(features), dtype=np.float32)
        if probs.ndim == 2:
            return probs
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(features), dtype=np.float32)
        if scores.ndim == 1:
            scores = scores[:, None]
        return 1.0 / (1.0 + np.exp(-np.clip(scores, -20.0, 20.0)))
    return np.asarray(model.predict(features), dtype=np.float32)


def tune_per_label_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> np.ndarray:
    """Tìm ngưỡng quyết định tối ưu theo từng nhãn trên tập val để tối đa hóa F1 (phá hòa về gần 0.5)."""
    y_true_arr = np.asarray(y_true, dtype=bool)
    y_prob_arr = np.asarray(y_prob, dtype=np.float32)
    candidates = (
        THRESHOLD_GRID.astype(np.float32)
        if grid is None
        else np.asarray(grid, dtype=np.float32)
    )

    n_labels = y_true_arr.shape[1]
    best_thresholds = np.full(n_labels, 0.5, dtype=np.float32)
    for col in range(n_labels):
        yt_col = y_true_arr[:, col]
        yp_col = y_prob_arr[:, col]
        base_pred = yp_col >= 0.5
        base_tp = int(np.logical_and(base_pred, yt_col).sum())
        base_denom = int(base_pred.sum() + yt_col.sum())
        base_score = (2.0 * base_tp / base_denom) if base_denom > 0 else 0.0

        preds_grid = yp_col[None, :] >= candidates[:, None]
        tp = np.logical_and(preds_grid, yt_col[None, :]).sum(axis=1).astype(np.float64)
        denom = (preds_grid.sum(axis=1) + int(yt_col.sum())).astype(np.float64)
        scores = np.where(denom > 0.0, 2.0 * tp / denom, 0.0)

        max_score = float(scores.max()) if len(scores) > 0 else 0.0
        if max_score > base_score + 1e-12:
            tied = candidates[scores >= max_score - 1e-12]
            best_thresholds[col] = float(tied[int(np.argmin(np.abs(tied - 0.5)))])
    return best_thresholds


def apply_thresholds(
    y_prob: np.ndarray,
    thresholds: float | np.ndarray = 0.5,
    ensure_non_empty: bool = True,
) -> np.ndarray:
    """Chuyển ma trận xác suất sang dự đoán nhị phân theo ngưỡng và bảo đảm có ít nhất 1 nhãn."""
    y_prob_arr = np.asarray(y_prob, dtype=np.float32)
    thresh_arr = np.asarray(thresholds, dtype=np.float32)
    preds = (y_prob_arr >= thresh_arr).astype(int)
    if ensure_non_empty:
        for row_idx in range(len(preds)):
            if preds[row_idx].sum() == 0:
                preds[row_idx, int(np.argmax(y_prob_arr[row_idx]))] = 1
    return preds


def save_model(model: object, name: str, models_dir: Path = MODELS_DIR) -> Path:
    """Lưu mô hình đã huấn luyện xuống thư mục models/."""
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.pkl"
    joblib.dump(model, path)
    return path


def load_model(name: str, models_dir: Path = MODELS_DIR) -> object:
    """Nạp mô hình đã lưu từ thư mục models/."""
    path = models_dir / f"{name}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy mô hình tại {path}")
    return joblib.load(path)
