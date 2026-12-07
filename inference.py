"""Modul inferensi dan evaluasi backend untuk Dashboard Final Deteksi Fraud."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from train_models import (
    MODEL_BUNDLE_PATH,
    convert_binary_labels,
    transform_with_preprocessor,
)


def load_model_bundle(bundle_path: Path = MODEL_BUNDLE_PATH) -> Dict[str, Any]:
    """Memuat artefak model dan preprocessor yang sudah dilatih di backend."""
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Artefak model belum tersedia di {bundle_path}. "
            "Jalankan `python train_models.py` terlebih dahulu."
        )
    return joblib.load(bundle_path)


def score_test_dataframe(
    df_test: pd.DataFrame,
    bundle: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, Optional[pd.Series]]:
    """Menghitung skor anomali IF dan LOF pada data uji tanpa melatih ulang model."""
    raw_features = bundle["raw_features"]
    missing_cols = [col for col in raw_features if col not in df_test.columns]
    if missing_cols:
        raise ValueError(
            "Kolom fitur berikut tidak ditemukan pada file uji: "
            + ", ".join(missing_cols)
        )

    X_raw = (
        df_test[raw_features]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .to_numpy(dtype=np.float64)
    )
    X_imp = bundle["imputer"].transform(X_raw)

    # Skor lebih tinggi = lebih anomali (konsisten dengan eksperimen)
    X_if = transform_with_preprocessor(X_imp, bundle["if_preprocessor"])
    scores_if = -bundle["if_model"].decision_function(X_if)

    X_lof = transform_with_preprocessor(X_imp, bundle["lof_preprocessor"])
    scores_lof = -bundle["lof_model"].decision_function(X_lof)

    y_true: Optional[pd.Series] = None
    if "Class" in df_test.columns:
        parsed = convert_binary_labels(df_test["Class"])
        if parsed.notna().any():
            y_true = parsed

    return scores_if, scores_lof, y_true


def predict_by_rate(scores: np.ndarray, rate_pct: float) -> Tuple[np.ndarray, float]:
    """Menandai top-k% transaksi dengan skor tertinggi sebagai fraud."""
    n = len(scores)
    if n == 0:
        return np.array([], dtype=int), 0.0
    k = max(1, min(n, int(np.ceil(n * float(rate_pct) / 100.0))))
    order = np.argsort(scores, kind="mergesort")
    selected = order[-k:]
    preds = np.zeros(n, dtype=int)
    preds[selected] = 1
    effective_threshold = float(scores[selected[0]])
    return preds, effective_threshold


def predict_by_score(scores: np.ndarray, threshold_score: float) -> np.ndarray:
    """Menandai transaksi dengan skor >= threshold_score sebagai fraud."""
    return (scores >= float(threshold_score)).astype(int)


def compute_method_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, Any]:
    """Menghitung akurasi, precision, recall, F1, PR-AUC, dan confusion matrix."""
    valid_mask = y_true.notna().to_numpy()
    yt = y_true.loc[valid_mask].astype(int).to_numpy()
    yp = y_pred[valid_mask]
    sc = scores[valid_mask]

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    pr_auc = (
        float(average_precision_score(yt, sc))
        if len(yt) > 0 and int((yt == 1).sum()) > 0
        else 0.0
    )

    return {
        "Accuracy": float(accuracy_score(yt, yp)),
        "Precision": float(precision_score(yt, yp, zero_division=0)),
        "Recall": float(recall_score(yt, yp, zero_division=0)),
        "F1-Score": float(f1_score(yt, yp, zero_division=0)),
        "PR-AUC": pr_auc,
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "cm": cm,
    }
