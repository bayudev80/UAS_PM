# Klasifikasi Tingkat Pembelian Pelanggan (UAS Machine Learning)

Perbandingan performa **Logistic Regression berpenalti (L1 Lasso & L2 Ridge)** dan **HistGradientBoostingClassifier** untuk klasifikasi biner tingkat pengeluaran pelanggan (`0` = rendah, `1` = tinggi) sebagai kelanjutan dari proyek UTS.

- **Mata Kuliah:** Machine Learning (Ujian Akhir Semester)
- **Dosen Pengampu:** I Made Anom Mahartha Dinata, S.Kom., M.Kom.
- **Penyusun:** I Made Bayu Putra Yasa (2413231006)
- **Institusi:** Program Studi Informatika, Fakultas Sains dan Teknologi, Universitas Hindu Negeri I Gusti Bagus Sugriwa Denpasar

## Struktur Repository

- `uas_logreg_boosting.py` — Script utama training, tuning, evaluasi, dan penyimpanan artefak.
- `config_uas.json` — Konfigurasi seed (`random_state`), path data, dan parameter eksperimen.
- `requirements.txt` — Daftar dependensi Python.
- `python_practice_dataset.csv` — Dataset lokal yang digunakan pada eksperimen.
- `slide/` / file `.pptx` — Berkas presentasi UAS (`2413231006_IMadeBayuPutraYasa_PPT_UAS_...` sebagai presentasi utama).
- `output_uas/` — Berkas model tersimpan (`model_uas_logreg_boosting.joblib`), log evaluasi (`output_uas_log.txt`), dan grafik hasil evaluasi (`*.png`).

## Dataset & Preprocessing (Anti-Data Leakage)

- **Dataset:** `python_practice_dataset.csv` (500 baris; fitur yang dipakai: `Age`, `Gender`, `Country`, `Product_Category`, `Rating`; kolom `ID`, `Name`, `Join_Date` dibuang).
- **Tautan Sumber Data:** _Practice Dataset: Sales & Customer Data_ oleh Zuhairkhan13 (Kaggle) https://www.kaggle.com/datasets/zuhairkhan13/practice-dataset-sales-and-customer-data-
500-rows
- **Stratified Split:** 80:20 (`400` data train, `100` data test, `random_state=42`) dilakukan sebelum menghitung ambang target dan fitting fitur.
- **Target Binerisasi (Train-Only):** Median `Purchase_Amount` dihitung dari data train (`9684.00`), lalu dipakai untuk melabeli data train dan test.
- **Pipeline Terintegrasi (`ColumnTransformer` & `Pipeline`):**
  - Numerik (`Age`, `Rating`): `StandardScaler`
  - Kategorikal (`Gender`, `Country`, `Product_Category`): `OneHotEncoder(drop='first', handle_unknown='ignore')`

## Hyperparameter Tuning (5-Fold Stratified CV, Metrik: F1-Score)

| Model          | Pendekatan Algoritma                     | Parameter Terbaik                                               | Best CV F1-Score |
| :------------- | :--------------------------------------- | :-------------------------------------------------------------- | :--------------- |
| `LogReg_L1`    | Logistic Regression L1 / Lasso (`saga`)  | `C = 5.0`                                                       | 0,4696           |
| `LogReg_L2`    | Logistic Regression L2 / Ridge (`lbfgs`) | `C = 0.5`                                                       | 0,4699           |
| `Boosting_HGB` | `HistGradientBoostingClassifier`         | `learning_rate = 0.03`, `max_iter = 100`, `max_leaf_nodes = 15` | 0,5280           |

## Evaluasi pada Data Test

| Model          | Akurasi | Presisi | Recall | F1-Score | ROC-AUC | Confusion Matrix (TN, FP, FN, TP) |
| :------------- | :-----: | :-----: | :----: | :------: | :-----: | :-------------------------------: |
| `LogReg_L1`    | 47,00%  | 46,81%  | 44,00% |  0,4536  | 0,4644  |    TN=25, FP=25, FN=28, TP=22     |
| `LogReg_L2`    | 48,00%  | 47,83%  | 44,00% |  0,4583  | 0,4624  |    TN=26, FP=24, FN=28, TP=22     |
| `Boosting_HGB` | 54,00%  | 54,35%  | 50,00% |  0,5208  | 0,5464  |    TN=29, FP=21, FN=25, TP=25     |

## Cara Menjalankan

1. Clone repository dan masuk ke folder proyek:
   ```bash
   git clone <URL_REPOSITORY_KAMU>
   cd UAS_PM
   ```
2. Buat & aktifkan virtual environment (opsional), lalu instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Pastikan konfigurasi di `config_uas.json` sesuai (`random_state=42`, path ke `python_practice_dataset.csv`), lalu jalankan script utama:
   ```bash
   python uas_logreg_boosting.py
   ```

## Memuat Model & Preprocessing Tersimpan

Artefak tersimpan di `output_uas/model_uas_logreg_boosting.joblib` dalam bentuk `dict` berisi `best_pipeline`, `best_model_name`, `all_pipelines`, `median_threshold_train`, `feature_columns`, dan `random_state`.

```python
import joblib
import pandas as pd

bundle = joblib.load("output_uas/model_uas_logreg_boosting.joblib")
df = pd.read_csv("python_practice_dataset.csv")
preds = bundle["best_pipeline"].predict(df[bundle["feature_columns"]].head(5))
print("Model terbaik:", bundle["best_model_name"])
print("Prediksi:", preds)
```

## Ringkasan Hasil & Artefak

- **`Boosting_HGB`** unggul di seluruh metrik dibanding model linear UTS, menunjukkan interaksi fitur non-linear lebih mudah ditangkap oleh gradient boosting pada dataset berukuran kecil ini.
- Artefak hasil pelatihan dan evaluasi tersimpan lengkap di folder `output_uas/` (`model_uas_logreg_boosting.joblib`, `output_uas_log.txt`, serta grafik evaluasi `.png`).
- Dokumen laporan lengkap tersedia pada file laporan UAS (`UAS_MLpakanom.docx`) di repository ini.

## Akses Dosen & Reproduksibilitas

- Repository diatur agar dapat diakses oleh dosen pengampu (Public, atau Private dengan undangan collaborator aktif).
- Seluruh path menggunakan jalur relatif sehingga dapat langsung dijalankan lintas perangkat.
- Seed eksperimen dikunci pada `random_state=42` melalui `config_uas.json` dan tersimpan di dalam artefak model.

## Referensi

- Zuhairkhan13. (2024). _Practice Dataset: Sales & Customer Data_ (Kaggle).
- Yasa, I. M. B. P. (2026). _Laporan UTS Klasifikasi Tingkat Pembelian Pelanggan_ (Google Drive).
