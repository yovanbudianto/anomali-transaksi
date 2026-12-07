# Dashboard Final Deteksi Fraud (Isolation Forest & LOF)

Aplikasi produksi untuk mendeteksi transaksi fraud pada file data uji (CSV) menggunakan model **Isolation Forest** dan **Local Outlier Factor (LOF)** yang telah dilatih secara backend dengan konfigurasi terbaik dari hasil eksperimen.

## Konfigurasi Terbaik (Terkunci di Backend)

| Metode | ID Eksperimen | Preprocessing | Parameter Model | Default Threshold |
| --- | --- | --- | --- | --- |
| **Isolation Forest** | `IF-1631` | `P3_DropTime_LogAmount_Selective` | `n_estimators=100`, `max_samples=4096`, `max_features=0.75`, `random_state=42` | `0.10%` (skor validasi `~0.185219`) |
| **Local Outlier Factor (LOF)** | `LOF-1101` | `P4_DropTime_LogAmount_StandardScaler` | `n_neighbors=200`, `metric=cosine`, `novelty=True` | `0.15%` (skor validasi `~0.013781`) |

## Cara Menjalankan

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Training Model Backend (Cukup Sekali / Opsional jika artefak sudah ada)
```powershell
python train_models.py
```
Perintah ini akan menghasilkan:
- `artifacts/fraud_models.joblib` — model IF & LOF beserta imputer dan scaler yang sudah di-fit
- `artifacts/model_metadata.json` — ringkasan metadata dan threshold default
- `sample_test_data.csv` — contoh file uji (10.000 baris unseen dari split 20%)

*(Opsional: untuk melatih ulang menggunakan seluruh 284.807 baris dataset, tambahkan `--sample-limit 0`.)*

### 3. Menjalankan Dashboard Final
```powershell
streamlit run app.py
```

## Fitur Dashboard
1. **Upload File Data Uji (CSV)** — langsung melakukan inferensi tanpa melatih ulang model.
2. **Pengaturan Threshold per Metode** — hanya threshold IF dan LOF yang dapat disesuaikan (mode Persentase Anomali `%` atau Skor Ambang Batas), dengan tombol reset ke setingan terbaik.
3. **Data yang Dianggap sebagai Fraud** — tabel interaktif dengan filter (Semua, IF, LOF, atau Keduanya) dan tombol unduh CSV.
4. **Tingkat Akurasi per Metode** — menampilkan Accuracy, Precision, Recall, F1-Score, PR-AUC, dan grafik perbandingan (otomatis dihitung bila file uji memiliki kolom `Class`).
5. **Confusion Matrix & Tabel** — visualisasi heatmap dan tabel TP/FP/TN/FN untuk Isolation Forest dan LOF.
