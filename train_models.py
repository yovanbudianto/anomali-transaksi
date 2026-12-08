"""Backend training script untuk model final Deteksi Fraud (IF & LOF).

Melatih model Isolation Forest (IF-1631) dan Local Outlier Factor (LOF-1101)
menggunakan konfigurasi terbaik dari hasil eksperimen, lalu menyimpan artefak
preprocessing + model ke folder `artifacts/` agar dashboard tinggal melakukan
inferensi pada file data uji.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "creditcard_train.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "fraud_models.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
SAMPLE_TEST_PATH = BASE_DIR / "sample_test_data.csv"

# Konfigurasi terbaik dari laporan eksperimen terbaru (2026-12-05)
BEST_CONFIG: Dict[str, Any] = {
    "random_state": 42,
    "train_ratio": 0.80,
    "val_ratio": 0.20,
    "default_sample_limit": None,
    "isolation_forest": {
        "experiment_id": "IF-1631",
        "preprocessing": "P3_DropTime_LogAmount_Selective",
        "n_estimators": 100,
        "max_samples": 4096,
        "max_features": 0.75,
        "contamination": "auto",
        "random_state": 42,
        "default_anomaly_rate_pct": 0.10,
    },
    "lof": {
        "experiment_id": "LOF-1101",
        "preprocessing": "P4_DropTime_LogAmount_StandardScaler",
        "n_neighbors": 200,
        "metric": "cosine",
        "novelty": True,
        "default_anomaly_rate_pct": 0.15,
    },
}


def convert_binary_labels(series: pd.Series) -> pd.Series:
    """Mengonversi kolom label Class ke format biner 0 (Normal) dan 1 (Fraud)."""
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce")
        if set(vals.dropna().unique()).issubset({0, 1}):
            return vals
    return series.astype(str).str.strip().str.lower().map(
        {
            "0": 0,
            "0.0": 0,
            "normal": 0,
            "legitimate": 0,
            "legit": 0,
            "1": 1,
            "1.0": 1,
            "fraud": 1,
            "anomaly": 1,
            "anomalous": 1,
        }
    )


def get_numeric_features(df: pd.DataFrame) -> List[str]:
    """Mengambil seluruh kolom numerik kecuali kolom Class."""
    return [
        col
        for col in df.select_dtypes(include=np.number).columns
        if col.lower() != "class"
    ]


def compute_rate_threshold(scores: np.ndarray, rate_pct: float) -> float:
    """Menghitung threshold skor berdasarkan top-k persentase anomali."""
    n = len(scores)
    k = max(1, min(n, int(np.ceil(n * float(rate_pct) / 100.0))))
    order = np.argsort(scores, kind="mergesort")
    selected_idx = order[-k:]
    return float(scores[selected_idx[0]])


def _fit_p3_preprocessor(
    X_train_imp: np.ndarray,
    features: List[str],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """P3: Drop Time + log1p(Amount) + StandardScaler selektif hanya pada Amount."""
    keep_indices = [i for i, col in enumerate(features) if col.lower() != "time"]
    if not keep_indices:
        keep_indices = list(range(len(features)))
    used_features = [features[i] for i in keep_indices]
    X_tr = X_train_imp[:, keep_indices].copy()

    amount_indices = [i for i, col in enumerate(used_features) if col.lower() == "amount"]
    for idx in amount_indices:
        X_tr[:, idx] = np.log1p(np.maximum(X_tr[:, idx], 0.0))

    amount_scaler = None
    if amount_indices:
        amount_scaler = StandardScaler()
        X_tr[:, amount_indices] = amount_scaler.fit_transform(X_tr[:, amount_indices])

    preprocessor = {
        "variant": "P3_DropTime_LogAmount_Selective",
        "keep_indices": keep_indices,
        "used_features": used_features,
        "amount_indices": amount_indices,
        "amount_scaler": amount_scaler,
        "global_scaler": None,
    }
    return X_tr, preprocessor


def _fit_p4_preprocessor(
    X_train_imp: np.ndarray,
    features: List[str],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """P4: Drop Time + log1p(Amount) + StandardScaler global."""
    keep_indices = [i for i, col in enumerate(features) if col.lower() != "time"]
    if not keep_indices:
        keep_indices = list(range(len(features)))
    used_features = [features[i] for i in keep_indices]
    X_tr = X_train_imp[:, keep_indices].copy()

    amount_indices = [i for i, col in enumerate(used_features) if col.lower() == "amount"]
    for idx in amount_indices:
        X_tr[:, idx] = np.log1p(np.maximum(X_tr[:, idx], 0.0))

    global_scaler = StandardScaler()
    X_tr = global_scaler.fit_transform(X_tr)

    preprocessor = {
        "variant": "P4_DropTime_LogAmount_StandardScaler",
        "keep_indices": keep_indices,
        "used_features": used_features,
        "amount_indices": amount_indices,
        "amount_scaler": None,
        "global_scaler": global_scaler,
    }
    return X_tr, preprocessor


def transform_with_preprocessor(
    X_imp: np.ndarray,
    preprocessor: Dict[str, Any],
) -> np.ndarray:
    """Menerapkan transformasi P3 atau P4 yang sudah di-fit ke data baru."""
    X_out = X_imp[:, preprocessor["keep_indices"]].copy()
    for idx in preprocessor["amount_indices"]:
        X_out[:, idx] = np.log1p(np.maximum(X_out[:, idx], 0.0))

    if preprocessor["amount_scaler"] is not None and preprocessor["amount_indices"]:
        X_out[:, preprocessor["amount_indices"]] = preprocessor["amount_scaler"].transform(
            X_out[:, preprocessor["amount_indices"]]
        )
    if preprocessor["global_scaler"] is not None:
        X_out = preprocessor["global_scaler"].transform(X_out)
    return X_out


def train_and_save_models(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    sample_limit: int | None = None,
    export_sample_test: bool = False,
) -> Dict[str, Any]:
    """Melatih model IF & LOF terbaik secara backend dan menyimpan artefaknya."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")

    t0 = time.perf_counter()
    print(f"[1/5] Membaca dataset: {dataset_path}")
    df = pd.read_csv(dataset_path)
    if "Class" not in df.columns:
        raise ValueError("Kolom 'Class' wajib ada pada dataset pelatihan untuk stratified split.")

    y_all = convert_binary_labels(df["Class"])
    valid_mask = y_all.notna()
    df_valid = df.loc[valid_mask].copy()
    y_valid = y_all.loc[valid_mask].astype(int).to_numpy()
    features = get_numeric_features(df_valid)

    seed = int(BEST_CONFIG["random_state"])
    if sample_limit is not None and len(df_valid) > sample_limit:
        df_valid, _, y_valid, _ = train_test_split(
            df_valid,
            y_valid,
            train_size=int(sample_limit),
            random_state=seed,
            stratify=y_valid,
        )
        df_valid = df_valid.reset_index(drop=True)

    # Split 80% train / 20% val (karena file input sudah khusus data training)
    val_ratio = float(BEST_CONFIG["val_ratio"])
    df_train, df_val, y_train, y_val = train_test_split(
        df_valid,
        y_valid,
        test_size=val_ratio,
        random_state=seed,
        stratify=y_valid,
    )

    print(
        f"[2/5] Split selesai — Train: {len(df_train):,} | Val (threshold): {len(df_val):,}"
    )

    # Imputasi median fit HANYA pada data latih
    X_train_raw = df_train[features].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    X_val_raw = df_val[features].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)

    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train_raw)
    X_val_imp = imputer.transform(X_val_raw)

    # --- Isolation Forest (IF-1631) ---
    print("[3/5] Melatih Isolation Forest (konfigurasi terbaik IF-1631)...")
    if_cfg = BEST_CONFIG["isolation_forest"]
    X_train_if, if_prep = _fit_p3_preprocessor(X_train_imp, features)
    X_val_if = transform_with_preprocessor(X_val_imp, if_prep)

    effective_max_samples = min(int(if_cfg["max_samples"]), len(X_train_if))
    if_model = IsolationForest(
        n_estimators=int(if_cfg["n_estimators"]),
        max_samples=effective_max_samples,
        max_features=float(if_cfg["max_features"]),
        contamination=str(if_cfg["contamination"]),
        random_state=int(if_cfg["random_state"]),
        n_jobs=-1,
    )
    if_model.fit(X_train_if)
    val_scores_if = -if_model.decision_function(X_val_if)
    if_val_threshold = compute_rate_threshold(val_scores_if, float(if_cfg["default_anomaly_rate_pct"]))

    # --- Local Outlier Factor (LOF-1101) ---
    print("[4/5] Melatih Local Outlier Factor (konfigurasi terbaik LOF-1101)...")
    lof_cfg = BEST_CONFIG["lof"]
    X_train_lof, lof_prep = _fit_p4_preprocessor(X_train_imp, features)
    X_val_lof = transform_with_preprocessor(X_val_imp, lof_prep)

    lof_model = LocalOutlierFactor(
        n_neighbors=min(int(lof_cfg["n_neighbors"]), max(1, len(X_train_lof) - 1)),
        metric=str(lof_cfg["metric"]),
        novelty=True,
        n_jobs=-1,
    )
    lof_model.fit(X_train_lof)
    val_scores_lof = -lof_model.decision_function(X_val_lof)
    lof_val_threshold = compute_rate_threshold(val_scores_lof, float(lof_cfg["default_anomaly_rate_pct"]))

    # Simpan artefak
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    duration_sec = round(time.perf_counter() - t0, 2)
    trained_at = time.strftime("%Y-%m-%d %H:%M:%S")

    metadata: Dict[str, Any] = {
        "trained_at": trained_at,
        "training_duration_sec": duration_sec,
        "dataset_source": str(dataset_path.name),
        "sample_limit": sample_limit,
        "total_rows": int(len(df_valid)),
        "train_rows": int(len(df_train)),
        "val_rows": int(len(df_val)),
        "raw_features": features,
        "isolation_forest": {
            **if_cfg,
            "default_threshold_score": float(if_val_threshold),
            "val_score_min": float(np.min(val_scores_if)),
            "val_score_max": float(np.max(val_scores_if)),
        },
        "lof": {
            **lof_cfg,
            "default_threshold_score": float(lof_val_threshold),
            "val_score_min": float(np.min(val_scores_lof)),
            "val_score_max": float(np.max(val_scores_lof)),
        },
    }

    bundle = {
        "metadata": metadata,
        "raw_features": features,
        "imputer": imputer,
        "if_preprocessor": if_prep,
        "if_model": if_model,
        "lof_preprocessor": lof_prep,
        "lof_model": lof_model,
    }

    print(f"[5/5] Menyimpan model backend ke: {MODEL_BUNDLE_PATH}")
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    if export_sample_test and not SAMPLE_TEST_PATH.exists():
        df_val.to_csv(SAMPLE_TEST_PATH, index=False)
        print(f"      Contoh file data uji diekspor ke: {SAMPLE_TEST_PATH}")

    print(
        f"Selesai dalam {duration_sec:.2f} detik.\n"
        f"  - IF default threshold  : rate={if_cfg['default_anomaly_rate_pct']}% | score={if_val_threshold:.6f}\n"
        f"  - LOF default threshold : rate={lof_cfg['default_anomaly_rate_pct']}% | score={lof_val_threshold:.6f}"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Latih model backend Isolation Forest & LOF dengan konfigurasi terbaik."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path ke file dataset CSV pelatihan (default: creditcard_train.csv).",
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=0,
        help="Jumlah sampel stratified (default: 0 = seluruh dataset creditcard_train.csv).",
    )
    parser.add_argument(
        "--export-sample-test",
        action="store_true",
        help="Ekspor split validasi ke sample_test_data.csv (opsional, default tidak diekspor).",
    )
    args = parser.parse_args()
    limit = None if args.sample_limit <= 0 else int(args.sample_limit)
    train_and_save_models(
        dataset_path=args.data,
        sample_limit=limit,
        export_sample_test=bool(args.export_sample_test),
    )


if __name__ == "__main__":
    main()
