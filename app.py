"""Dashboard Final Deteksi Fraud — Isolation Forest & Local Outlier Factor (LOF).

Model dilatih secara backend (`train_models.py`) menggunakan konfigurasi terbaik
hasil eksperimen. Pengguna cukup mengunggah file data uji (CSV) dan dapat
menyesuaikan threshold masing-masing metode sesuai kebutuhan operasional.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from inference import (
    compute_method_metrics,
    load_model_bundle,
    predict_by_rate,
    predict_by_score,
    score_test_dataframe,
)
from train_models import (
    DEFAULT_DATASET_PATH,
    MODEL_BUNDLE_PATH,
    SAMPLE_TEST_PATH,
    train_and_save_models,
)


st.set_page_config(
    page_title="Dashboard Deteksi Fraud — Final",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model backend (Isolation Forest & LOF)...")
def get_trained_bundle() -> Dict[str, Any]:
    return load_model_bundle(MODEL_BUNDLE_PATH)


@st.cache_data(show_spinner="Membaca file uji...")
def read_uploaded_csv(file_bytes: bytes, file_hash: str) -> pd.DataFrame:
    _ = file_hash
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner="Membaca contoh data uji...")
def read_local_csv(path_str: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    return pd.read_csv(path_str)


@st.cache_data(show_spinner="Menghitung skor anomali (IF & LOF) pada data uji...")
def compute_scores_cached(
    file_key: str,
    df_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, pd.Series | None]:
    _ = file_key
    bundle = get_trained_bundle()
    return score_test_dataframe(df_test, bundle)


def render_confusion_matrix_figure(cm: np.ndarray, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.4, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_xticks([0, 1], ["Normal (0)", "Fraud (1)"])
    ax.set_yticks([0, 1], ["Normal (0)", "Fraud (1)"])

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for r in range(2):
        for c in range(2):
            val = int(cm[r, c])
            color = "white" if val > thresh else "black"
            ax.text(
                c,
                r,
                f"{val:,}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def build_cm_dataframe(cm: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        cm,
        index=["Aktual Normal (0)", "Aktual Fraud (1)"],
        columns=["Prediksi Normal (0)", "Prediksi Fraud (1)"],
    )


def render_metrics_chart(comparison_df: pd.DataFrame) -> plt.Figure:
    metric_cols = ["Precision", "Recall", "F1-Score", "PR-AUC"]
    x = np.arange(len(metric_cols))
    width = 0.34

    if_vals = [float(comparison_df.loc[0, m]) for m in metric_cols]
    lof_vals = [float(comparison_df.loc[1, m]) for m in metric_cols]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars_if = ax.bar(x - width / 2, if_vals, width, label="Isolation Forest", color="#2563eb")
    bars_lof = ax.bar(x + width / 2, lof_vals, width, label="Local Outlier Factor (LOF)", color="#0f766e")

    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan Performa Model pada Data Uji")
    ax.set_xticks(x, metric_cols)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    for bars in (bars_if, bars_lof):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    fig.tight_layout()
    return fig


# =====================================================
# 1. MUAT MODEL BACKEND
# =====================================================

st.title("🛡️ Dashboard Deteksi Fraud Transaksi Keuangan")
st.caption(
    "Aplikasi Final — Model Isolation Forest & Local Outlier Factor (LOF) telah dilatih di backend dengan setingan terbaik. "
    "Unggah file data uji (CSV) untuk langsung mendeteksi transaksi fraud."
)

if not MODEL_BUNDLE_PATH.exists():
    if DEFAULT_DATASET_PATH.exists():
        with st.spinner(
            f"Melatih model backend menggunakan seluruh data `{DEFAULT_DATASET_PATH.name}`..."
        ):
            train_and_save_models(
                dataset_path=DEFAULT_DATASET_PATH,
                sample_limit=None,
                export_sample_test=False,
            )
    else:
        st.error(
            f"Artefak model (`{MODEL_BUNDLE_PATH.name}`) dan dataset pelatihan "
            f"(`{DEFAULT_DATASET_PATH.name}`) tidak ditemukan."
        )
        st.stop()

bundle = get_trained_bundle()
meta = bundle["metadata"]
if_meta = meta["isolation_forest"]
lof_meta = meta["lof"]

DEFAULT_IF_RATE = float(if_meta["default_anomaly_rate_pct"])
DEFAULT_LOF_RATE = float(lof_meta["default_anomaly_rate_pct"])
DEFAULT_IF_SCORE = float(if_meta["default_threshold_score"])
DEFAULT_LOF_SCORE = float(lof_meta["default_threshold_score"])


# =====================================================
# 2. SIDEBAR — HANYA PENGATURAN THRESHOLD
# =====================================================

st.sidebar.header("⚙️ Pengaturan Threshold")
st.sidebar.caption(
    "Seluruh parameter model & preprocessing dikunci pada setingan terbaik hasil eksperimen. "
    "Hanya threshold tiap metode yang dapat disesuaikan."
)

if "threshold_mode" not in st.session_state:
    st.session_state.threshold_mode = "Persentase Anomali (%)"
if "if_rate_pct" not in st.session_state:
    st.session_state.if_rate_pct = DEFAULT_IF_RATE
if "lof_rate_pct" not in st.session_state:
    st.session_state.lof_rate_pct = DEFAULT_LOF_RATE
if "if_score_thresh" not in st.session_state:
    st.session_state.if_score_thresh = DEFAULT_IF_SCORE
if "lof_score_thresh" not in st.session_state:
    st.session_state.lof_score_thresh = DEFAULT_LOF_SCORE


def reset_thresholds() -> None:
    st.session_state.if_rate_pct = DEFAULT_IF_RATE
    st.session_state.lof_rate_pct = DEFAULT_LOF_RATE
    st.session_state.if_score_thresh = DEFAULT_IF_SCORE
    st.session_state.lof_score_thresh = DEFAULT_LOF_SCORE


threshold_mode = st.sidebar.radio(
    "Mode Threshold",
    ["Persentase Anomali (%)", "Skor Ambang Batas (Score)"],
    key="threshold_mode",
    help=(
        "Persentase Anomali (%): menandai top-k% transaksi dengan skor tertinggi.\n"
        "Skor Ambang Batas (Score): menandai transaksi dengan skor >= ambang batas tetap."
    ),
)

st.sidebar.divider()

if threshold_mode == "Persentase Anomali (%)":
    st.sidebar.subheader("Isolation Forest")
    if_rate = st.sidebar.slider(
        "Threshold IF — Persentase Anomali (%)",
        min_value=0.01,
        max_value=5.00,
        step=0.01,
        format="%.2f%%",
        key="if_rate_pct",
        help=f"Default terbaik: {DEFAULT_IF_RATE:.2f}%",
    )

    st.sidebar.subheader("Local Outlier Factor (LOF)")
    lof_rate = st.sidebar.slider(
        "Threshold LOF — Persentase Anomali (%)",
        min_value=0.01,
        max_value=5.00,
        step=0.01,
        format="%.2f%%",
        key="lof_rate_pct",
        help=f"Default terbaik: {DEFAULT_LOF_RATE:.2f}%",
    )
else:
    st.sidebar.subheader("Isolation Forest")
    if_score_thresh = st.sidebar.number_input(
        "Threshold IF — Skor Minimum",
        min_value=-1.000000,
        max_value=5.000000,
        step=0.005000,
        format="%.6f",
        key="if_score_thresh",
        help=f"Default terbaik validasi: {DEFAULT_IF_SCORE:.6f}",
    )

    st.sidebar.subheader("Local Outlier Factor (LOF)")
    lof_score_thresh = st.sidebar.number_input(
        "Threshold LOF — Skor Minimum",
        min_value=-1.000000,
        max_value=50.000000,
        step=0.005000,
        format="%.6f",
        key="lof_score_thresh",
        help=f"Default terbaik validasi: {DEFAULT_LOF_SCORE:.6f}",
    )

st.sidebar.button(
    "↩️ Reset ke Setingan Terbaik",
    on_click=reset_thresholds,
    use_container_width=True,
)

st.sidebar.divider()
with st.sidebar.expander("📌 Info Model Backend (Terkunci)", expanded=False):
    total_rows = meta.get("total_rows", meta["train_rows"] + meta["val_rows"])
    st.markdown(
        f"**Dilatih pada:** `{meta['trained_at']}`  \n"
        f"**Sumber data:** `{meta['dataset_source']}` (`{total_rows:,}` baris)  \n"
        f"**Split:** `{meta['train_rows']:,}` train / `{meta['val_rows']:,}` validasi  \n\n"
        f"**Isolation Forest (`{if_meta['experiment_id']}`)**  \n"
        f"- Preprocessing: `{if_meta['preprocessing']}`  \n"
        f"- `n_estimators`: `{if_meta['n_estimators']}`  \n"
        f"- `max_samples`: `{if_meta['max_samples']}`  \n"
        f"- `max_features`: `{if_meta['max_features']}`  \n"
        f"- Default threshold: `{DEFAULT_IF_RATE:.2f}%` (skor `{DEFAULT_IF_SCORE:.6f}`)  \n\n"
        f"**LOF (`{lof_meta['experiment_id']}`)**  \n"
        f"- Preprocessing: `{lof_meta['preprocessing']}`  \n"
        f"- `n_neighbors`: `{lof_meta['n_neighbors']}`  \n"
        f"- `metric`: `{lof_meta['metric']}`  \n"
        f"- `novelty`: `{lof_meta['novelty']}`  \n"
        f"- Default threshold: `{DEFAULT_LOF_RATE:.2f}%` (skor `{DEFAULT_LOF_SCORE:.6f}`)"
    )


# =====================================================
# 3. UPLOAD FILE DATA UJI
# =====================================================

uploaded_file = st.file_uploader(
    "Upload File Data Uji (CSV)",
    type=["csv"],
    help="Unggah file CSV transaksi yang ingin dideteksi. Jika kolom `Class` tersedia, metrik akurasi & confusion matrix otomatis dihitung.",
)

use_sample = False
if uploaded_file is None and SAMPLE_TEST_PATH.exists():
    use_sample = st.checkbox(
        f"Gunakan contoh file data uji bawaan ({SAMPLE_TEST_PATH.name})",
        value=False,
    )

if uploaded_file is None and not use_sample:
    st.info(
        "Silakan unggah file CSV data uji di atas untuk memulai deteksi fraud secara instan "
        "(atau centang contoh file data uji bawaan untuk mencoba)."
    )
    st.stop()

try:
    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        file_hash = hashlib.md5(raw_bytes).hexdigest()
        df_test = read_uploaded_csv(raw_bytes, file_hash)
        file_key = f"upload:{uploaded_file.name}:{file_hash}"
        source_label = uploaded_file.name
    else:
        sample_mtime = SAMPLE_TEST_PATH.stat().st_mtime
        df_test = read_local_csv(str(SAMPLE_TEST_PATH), sample_mtime)
        file_key = f"sample:{SAMPLE_TEST_PATH}:{sample_mtime}"
        source_label = SAMPLE_TEST_PATH.name

    scores_if, scores_lof, y_true = compute_scores_cached(file_key, df_test)
except Exception as exc:
    st.error(f"Gagal memproses file data uji: {exc}")
    st.stop()


# =====================================================
# 4. PENERAPAN THRESHOLD MASING-MASING METODE
# =====================================================

if threshold_mode == "Persentase Anomali (%)":
    pred_if, eff_thresh_if = predict_by_rate(scores_if, st.session_state.if_rate_pct)
    pred_lof, eff_thresh_lof = predict_by_rate(scores_lof, st.session_state.lof_rate_pct)
    if_thresh_label = f"{st.session_state.if_rate_pct:.2f}% (skor ≥ {eff_thresh_if:.6f})"
    lof_thresh_label = f"{st.session_state.lof_rate_pct:.2f}% (skor ≥ {eff_thresh_lof:.6f})"
else:
    eff_thresh_if = float(st.session_state.if_score_thresh)
    eff_thresh_lof = float(st.session_state.lof_score_thresh)
    pred_if = predict_by_score(scores_if, eff_thresh_if)
    pred_lof = predict_by_score(scores_lof, eff_thresh_lof)
    if_thresh_label = f"skor ≥ {eff_thresh_if:.6f} ({100.0 * pred_if.mean():.3f}%)"
    lof_thresh_label = f"skor ≥ {eff_thresh_lof:.6f} ({100.0 * pred_lof.mean():.3f}%)"

both_pred = ((pred_if == 1) & (pred_lof == 1)).astype(int)
either_pred = ((pred_if == 1) | (pred_lof == 1)).astype(int)


# =====================================================
# 5. RINGKASAN EKSEKUTIF (KPI)
# =====================================================

st.success(f"File uji aktif: **{source_label}** ({len(df_test):,} transaksi)")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Transaksi Uji", f"{len(df_test):,}")
k2.metric("Fraud Terdeteksi (IF)", f"{int(pred_if.sum()):,}", f"{100.0 * pred_if.mean():.2f}%")
k3.metric("Fraud Terdeteksi (LOF)", f"{int(pred_lof.sum()):,}", f"{100.0 * pred_lof.mean():.2f}%")
k4.metric("Terdeteksi Keduanya", f"{int(both_pred.sum()):,}")

if y_true is not None:
    actual_fraud = int((y_true.dropna() == 1).sum())
    k5.metric("Fraud Aktual (Class=1)", f"{actual_fraud:,}")
else:
    k5.metric("Label Aktual (Class)", "Tidak Ada")

st.caption(
    f"Threshold aktif → **Isolation Forest:** `{if_thresh_label}` | **LOF:** `{lof_thresh_label}`"
)


# =====================================================
# 6. TABS UTAMA DASHBOARD
# =====================================================

tab_fraud, tab_metrics, tab_cm = st.tabs(
    [
        "🚨 Data Terdeteksi Fraud",
        "📊 Tingkat Akurasi & Perbandingan",
        "🧩 Confusion Matrix & Tabel",
    ]
)


# --- TAB 1: DATA YANG DIANGGAP SEBAGAI FRAUD ---
with tab_fraud:
    st.subheader("Daftar Transaksi yang Dianggap sebagai Fraud")

    result_df = df_test.copy()
    result_df.insert(0, "Row_Index", df_test.index)
    result_df.insert(1, "Pred_IF", pred_if)
    result_df.insert(2, "Score_IF", np.round(scores_if, 6))
    result_df.insert(3, "Pred_LOF", pred_lof)
    result_df.insert(4, "Score_LOF", np.round(scores_lof, 6))
    result_df.insert(5, "Detected_By", np.where(
        both_pred == 1,
        "IF & LOF",
        np.where(pred_if == 1, "Isolation Forest", np.where(pred_lof == 1, "LOF", "Normal")),
    ))

    f_col1, f_col2 = st.columns([2, 1])
    with f_col1:
        filter_opt = st.radio(
            "Filter transaksi fraud",
            [
                "Semua Terdeteksi (IF atau LOF)",
                "Isolation Forest",
                "Local Outlier Factor (LOF)",
                "Terdeteksi Keduanya (IF & LOF)",
            ],
            horizontal=True,
        )
    with f_col2:
        sort_by = st.selectbox(
            "Urutkan berdasarkan",
            ["Score_LOF (Tertinggi)", "Score_IF (Tertinggi)"],
        )

    if filter_opt == "Semua Terdeteksi (IF atau LOF)":
        fraud_df = result_df[either_pred == 1]
    elif filter_opt == "Isolation Forest":
        fraud_df = result_df[pred_if == 1]
    elif filter_opt == "Local Outlier Factor (LOF)":
        fraud_df = result_df[pred_lof == 1]
    else:
        fraud_df = result_df[both_pred == 1]

    sort_col = "Score_LOF" if "LOF" in sort_by else "Score_IF"
    fraud_df = fraud_df.sort_values(by=sort_col, ascending=False)

    st.write(f"Menampilkan **{len(fraud_df):,}** transaksi yang ditandai sebagai fraud.")

    if fraud_df.empty:
        st.warning("Tidak ada transaksi yang melewati threshold pada filter ini. Coba longgarkan threshold di sidebar.")
    else:
        st.dataframe(fraud_df, use_container_width=True, hide_index=True)
        csv_bytes = fraud_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Data Terdeteksi Fraud (CSV)",
            data=csv_bytes,
            file_name="hasil_deteksi_fraud.csv",
            mime="text/csv",
        )


# --- TAB 2: TINGKAT AKURASI MASING-MASING METHOD ---
with tab_metrics:
    st.subheader("Tingkat Akurasi & Metrik Evaluasi per Metode")

    if y_true is None:
        st.info(
            "Kolom `Class` (0 = Normal, 1 = Fraud) tidak ditemukan pada file uji. "
            "Deteksi fraud tetap berjalan, namun metrik akurasi/precision/recall/F1 hanya dapat dihitung jika label aktual tersedia."
        )
        summary_no_label = pd.DataFrame(
            {
                "Metode": ["Isolation Forest", "Local Outlier Factor (LOF)"],
                "Threshold Aktif": [if_thresh_label, lof_thresh_label],
                "Jumlah Terdeteksi Fraud": [int(pred_if.sum()), int(pred_lof.sum())],
                "Persentase Terdeteksi (%)": [
                    round(100.0 * float(pred_if.mean()), 4),
                    round(100.0 * float(pred_lof.mean()), 4),
                ],
                "Skor Maksimum": [float(np.max(scores_if)), float(np.max(scores_lof))],
            }
        )
        st.dataframe(summary_no_label, use_container_width=True, hide_index=True)
    else:
        m_if = compute_method_metrics(y_true, pred_if, scores_if)
        m_lof = compute_method_metrics(y_true, pred_lof, scores_lof)

        comparison_df = pd.DataFrame(
            [
                {
                    "Metode": "Isolation Forest",
                    "Anomali Terdeteksi": int(pred_if.sum()),
                    "Accuracy": m_if["Accuracy"],
                    "Precision": m_if["Precision"],
                    "Recall": m_if["Recall"],
                    "F1-Score": m_if["F1-Score"],
                    "PR-AUC": m_if["PR-AUC"],
                },
                {
                    "Metode": "Local Outlier Factor (LOF)",
                    "Anomali Terdeteksi": int(pred_lof.sum()),
                    "Accuracy": m_lof["Accuracy"],
                    "Precision": m_lof["Precision"],
                    "Recall": m_lof["Recall"],
                    "F1-Score": m_lof["F1-Score"],
                    "PR-AUC": m_lof["PR-AUC"],
                },
            ]
        )

        st.dataframe(
            comparison_df.style.format(
                {
                    "Anomali Terdeteksi": "{:,}",
                    "Accuracy": "{:.4f}",
                    "Precision": "{:.4f}",
                    "Recall": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "PR-AUC": "{:.4f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Visualisasi Perbandingan Metrik")
        fig_comp = render_metrics_chart(comparison_df)
        st.pyplot(fig_comp)
        plt.close(fig_comp)


# --- TAB 3: CONFUSION MATRIX & TABEL ---
with tab_cm:
    st.subheader("Confusion Matrix & Tabel Klasifikasi")

    if y_true is None:
        st.info(
            "Confusion Matrix membutuhkan kolom `Class` (0 = Normal, 1 = Fraud) pada file data uji."
        )
    else:
        m_if = compute_method_metrics(y_true, pred_if, scores_if)
        m_lof = compute_method_metrics(y_true, pred_lof, scores_lof)

        col_if, col_lof = st.columns(2)

        with col_if:
            st.markdown("#### Isolation Forest")
            fig_if = render_confusion_matrix_figure(m_if["cm"], "Confusion Matrix — Isolation Forest")
            st.pyplot(fig_if)
            plt.close(fig_if)

            st.dataframe(build_cm_dataframe(m_if["cm"]), use_container_width=True)
            st.caption(
                f"TP: **{m_if['TP']:,}** | FP: **{m_if['FP']:,}** | "
                f"TN: **{m_if['TN']:,}** | FN: **{m_if['FN']:,}**"
            )

        with col_lof:
            st.markdown("#### Local Outlier Factor (LOF)")
            fig_lof = render_confusion_matrix_figure(m_lof["cm"], "Confusion Matrix — LOF")
            st.pyplot(fig_lof)
            plt.close(fig_lof)

            st.dataframe(build_cm_dataframe(m_lof["cm"]), use_container_width=True)
            st.caption(
                f"TP: **{m_lof['TP']:,}** | FP: **{m_lof['FP']:,}** | "
                f"TN: **{m_lof['TN']:,}** | FN: **{m_lof['FN']:,}**"
            )
