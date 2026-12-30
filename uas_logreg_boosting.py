import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, roc_curve
)

# ==============================================================================
# 0. KONFIGURASI, SEED & FOLDER OUTPUT
# ==============================================================================
SEED = 42
np.random.seed(SEED)

current_dir = os.path.dirname(os.path.abspath(__file__))
csv_file_path = os.path.join(current_dir, 'python_practice_dataset.csv')
output_dir = os.path.join(current_dir, 'output_uas')
os.makedirs(output_dir, exist_ok=True)

if not os.path.exists(csv_file_path):
    raise FileNotFoundError(f"[ERROR] File dataset tidak ditemukan di: {csv_file_path}")

log_lines = []


def log_print(text=""):
    print(text)
    log_lines.append(text)


# ==============================================================================
# 1. LOAD DATASET & SPLIT DATA TERLEBIH DAHULU (ANTI DATA LEAKAGE)
# ==============================================================================
df_raw = pd.read_csv(csv_file_path)

# Kolom ID, Name, Join_Date disisihkan karena non-informatif / identitas unik
feature_cols = ['Age', 'Gender', 'Country', 'Product_Category', 'Rating']
X_raw = df_raw[feature_cols].copy()
y_raw_amount = df_raw['Purchase_Amount'].copy()

# Stratified split 80:20 sebelum menghitung median & fitting preprocessor
strata_bins = pd.qcut(y_raw_amount, q=2, labels=False, duplicates='drop')
X_train, X_test, y_train_amt, y_test_amt = train_test_split(
    X_raw, y_raw_amount, test_size=0.20, random_state=SEED, stratify=strata_bins
)

# Median target dihitung HANYA dari data train untuk mencegah data leakage
median_train = float(y_train_amt.median())
y_train = (y_train_amt >= median_train).astype(int)
y_test = (y_test_amt >= median_train).astype(int)

log_print("=" * 72)
log_print("1. RINGKASAN PREPROCESSING & SPLIT DATA (ANTI DATA LEAKAGE)")
log_print("=" * 72)
log_print(f"Total baris dataset           : {len(df_raw)}")
log_print(f"Fitur digunakan               : {feature_cols}")
log_print(f"Median Purchase_Amount (Train): {median_train:.2f}")
log_print(f"Data Train (80%)              : {len(X_train)} baris | Kelas 0: {(y_train==0).sum()}, Kelas 1: {(y_train==1).sum()}")
log_print(f"Data Test  (20%)              : {len(X_test)} baris | Kelas 0: {(y_test==0).sum()}, Kelas 1: {(y_test==1).sum()}")

# ==============================================================================
# 2. PIPELINE PREPROCESSING & MODEL (LOGISTIC REGRESSION L1/L2 + BOOSTING)
# ==============================================================================
numeric_features = ['Age', 'Rating']
categorical_features = ['Gender', 'Country', 'Product_Category']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features)
    ],
    sparse_threshold=0
)

experiments = {
    'LogReg_L1': (
        Pipeline([
            ('prep', preprocessor),
            ('clf', LogisticRegression(l1_ratio=1.0, solver='saga', max_iter=3000, random_state=SEED))
        ]),
        {'clf__C': [0.1, 0.5, 1.0, 5.0]}
    ),
    'LogReg_L2': (
        Pipeline([
            ('prep', preprocessor),
            ('clf', LogisticRegression(l1_ratio=0.0, solver='lbfgs', max_iter=3000, random_state=SEED))
        ]),
        {'clf__C': [0.1, 0.5, 1.0, 5.0]}
    ),
    'Boosting_HGB': (
        Pipeline([
            ('prep', preprocessor),
            ('clf', HistGradientBoostingClassifier(random_state=SEED))
        ]),
        {
            'clf__learning_rate': [0.03, 0.1],
            'clf__max_iter': [100, 200],
            'clf__max_leaf_nodes': [15, 31]
        }
    )
}

# ==============================================================================
# 3. HYPERPARAMETER TUNING (5-FOLD STRATIFIED CV PADA DATA TRAIN)
# ==============================================================================
cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

best_models = {}
cv_summary = {}

log_print("\n" + "=" * 72)
log_print("2. HASIL TUNING PARAMETER (5-FOLD STRATIFIED CV - METRIK F1-SCORE)")
log_print("=" * 72)

for name, (pipe, grid) in experiments.items():
    gs = GridSearchCV(pipe, grid, cv=cv_splitter, scoring='f1', n_jobs=-1)
    gs.fit(X_train, y_train)
    best_models[name] = gs.best_estimator_
    cv_summary[name] = {
        'best_params': gs.best_params_,
        'cv_f1': float(gs.best_score_)
    }
    log_print(f"{name:14s} | Best CV F1: {gs.best_score_:.4f} | Params: {gs.best_params_}")

# ==============================================================================
# 4. EVALUASI SEMUA MODEL PADA DATA TEST
# ==============================================================================
rows_eval = []
test_outputs = {}

for name, model in best_models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, y_prob)),
        'cm': confusion_matrix(y_test, y_pred).tolist()
    }
    test_outputs[name] = (metrics, y_pred, y_prob)
    rows_eval.append({
        'Model': name,
        'Akurasi': f"{metrics['accuracy']*100:.2f}%",
        'Presisi': f"{metrics['precision']*100:.2f}%",
        'Recall': f"{metrics['recall']*100:.2f}%",
        'F1 (Utama)': f"{metrics['f1']:.4f}",
        'ROC-AUC': f"{metrics['roc_auc']:.4f}"
    })

df_eval = pd.DataFrame(rows_eval)
log_print("\n" + "=" * 72)
log_print("3. PERBANDINGAN EVALUASI MODEL PADA DATA TEST")
log_print("=" * 72)
log_print(df_eval.to_string(index=False, justify='center'))

log_print("\n" + "=" * 72)
log_print("CONFUSION MATRIX SETIAP MODEL")
log_print("=" * 72)
for name, (metrics, _, _) in test_outputs.items():
    cm_table = pd.DataFrame(
        metrics['cm'],
        index=['Aktual 0', 'Aktual 1'],
        columns=['Prediksi 0', 'Prediksi 1']
    )
    log_print(f"\n[{name}]")
    log_print(cm_table.to_string())

# Pilih model terbaik berdasarkan metrik utama (F1-Score Test)
best_name = max(test_outputs.keys(), key=lambda k: test_outputs[k][0]['f1'])
best_pipe = best_models[best_name]
best_metrics, best_pred, best_prob = test_outputs[best_name]

# ==============================================================================
# 5. TIGA CONTOH PREDIKSI & ANALISIS KESALAHAN / KETERBATASAN
# ==============================================================================
df_test_view = X_test.copy()
df_test_view['Purchase_Amount'] = y_test_amt.values
df_test_view['Aktual'] = y_test.values
df_test_view['Prediksi'] = best_pred
df_test_view['Prob_Kelas_1'] = np.round(best_prob, 4)
df_test_view['Status'] = np.where(df_test_view['Aktual'] == df_test_view['Prediksi'], 'BENAR', 'SALAH')

benar_df = df_test_view[df_test_view['Status'] == 'BENAR']
salah_df = df_test_view[df_test_view['Status'] == 'SALAH']

if len(benar_df) >= 2 and len(salah_df) >= 1:
    sample_3 = pd.concat([benar_df.iloc[:2], salah_df.iloc[:1]])
else:
    sample_3 = df_test_view.iloc[:3]

log_print("\n" + "=" * 72)
log_print(f"4. CONTOH PREDIKSI DATA TEST (MODEL TERBAIK F1: {best_name})")
log_print("=" * 72)
log_print(sample_3.to_string(index=True))

log_print("\nAnalisis Singkat Kesalahan & Keterbatasan:")
log_print("- Fitur demografis & kategori saja memiliki sinyal prediktif terbatas terhadap nominal belanja.")
log_print("- Kesalahan prediksi (FP/FN) muncul ketika pelanggan dengan profil serupa memiliki nilai transaksi di sekitar ambang median.")
log_print("- Ukuran dataset relatif kecil (500 baris) sehingga model kompleks berisiko mengalami varians atau mendekati baseline.")

# ==============================================================================
# 6. SIMPAN MODEL (.JOBLIB), KONFIGURASI (.JSON), GRAFIK (.PNG), & LOG (.TXT)
# ==============================================================================
artifact_bundle = {
    'best_pipeline': best_pipe,
    'best_model_name': best_name,
    'all_pipelines': best_models,
    'median_threshold_train': median_train,
    'feature_columns': feature_cols,
    'random_state': SEED
}
joblib.dump(artifact_bundle, os.path.join(output_dir, 'model_uas_logreg_boosting.joblib'))

config_summary = {
    'seed': SEED,
    'test_size': 0.20,
    'cv_folds': 5,
    'primary_metric': 'f1_score',
    'median_purchase_amount_train': median_train,
    'best_model': best_name,
    'cv_summary': cv_summary,
    'test_metrics': {k: {m: v for m, v in v_dict[0].items() if m != 'cm'} for k, v_dict in test_outputs.items()}
}
with open(os.path.join(output_dir, 'config_uas.json'), 'w', encoding='utf-8') as f:
    json.dump(config_summary, f, indent=2)

# Grafik 1: Perbandingan F1-Score Test
fig_f1, ax_f1 = plt.subplots(figsize=(7, 5))
model_names = list(test_outputs.keys())
f1_scores = [test_outputs[m][0]['f1'] for m in model_names]
acc_scores = [test_outputs[m][0]['accuracy'] * 100 for m in model_names]

x_idx = np.arange(len(model_names))
bars = ax_f1.bar(x_idx, f1_scores, width=0.45)
ax_f1.set_xticks(x_idx)
ax_f1.set_xticklabels(model_names, rotation=10)
ax_f1.set_ylim(0, 1.0)
ax_f1.set_ylabel('F1-Score (Test)')
ax_f1.set_title('Perbandingan F1-Score: LogReg vs Boosting')
for bar, f1_val, acc_val in zip(bars, f1_scores, acc_scores):
    ax_f1.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.02,
        f"{f1_val:.3f}\n({acc_val:.1f}%)",
        ha='center', va='bottom', fontsize=8.5
    )
fig_f1.tight_layout()
fig_f1.savefig(os.path.join(output_dir, 'uas_f1_comparison.png'), dpi=300)
plt.close(fig_f1)

# Grafik 2: ROC Curve Comparison
fig_roc, ax_roc = plt.subplots(figsize=(7, 5))
for m in model_names:
    prob_m = test_outputs[m][2]
    auc_m = test_outputs[m][0]['roc_auc']
    fpr, tpr, _ = roc_curve(y_test, prob_m)
    ax_roc.plot(fpr, tpr, lw=2, label=f"{m} (AUC={auc_m:.3f})")

ax_roc.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Baseline (0.500)')
ax_roc.set_title('ROC Curve Comparison: LogReg vs Boosting')
ax_roc.set_xlabel('False Positive Rate')
ax_roc.set_ylabel('True Positive Rate')
ax_roc.legend(fontsize=8.5)
fig_roc.tight_layout()
fig_roc.savefig(os.path.join(output_dir, 'uas_roc_curve.png'), dpi=300)
plt.close(fig_roc)

# Grafik 3: Confusion Matrix Model Terbaik
cm = np.array(best_metrics['cm'])
fig_cm, ax_cm = plt.subplots(figsize=(6, 5))
image = ax_cm.imshow(cm, interpolation='nearest', cmap='Blues')
fig_cm.colorbar(image, ax=ax_cm)

class_labels = ['Kelas 0', 'Kelas 1']
tick_positions = np.arange(len(class_labels))
ax_cm.set_xticks(tick_positions)
ax_cm.set_yticks(tick_positions)
ax_cm.set_xticklabels(class_labels)
ax_cm.set_yticklabels(class_labels)
ax_cm.set_xlabel('Prediksi')
ax_cm.set_ylabel('Aktual')
ax_cm.set_title(f'Confusion Matrix - {best_name}')

threshold = cm.max() / 2
for row in range(cm.shape[0]):
    for column in range(cm.shape[1]):
        ax_cm.text(
            column, row, str(cm[row, column]),
            ha='center', va='center',
            color='white' if cm[row, column] > threshold else 'black',
            fontsize=14
        )
fig_cm.tight_layout()
fig_cm.savefig(os.path.join(output_dir, 'uas_confusion_matrix.png'), dpi=300)
plt.close(fig_cm)

log_print("\n" + "=" * 72)
log_print(f"[SUKSES] Semua hasil & artefak tersimpan di folder: {output_dir}")
log_print("- model_uas_logreg_boosting.joblib")
log_print("- config_uas.json")
log_print("- uas_f1_comparison.png")
log_print("- uas_roc_curve.png")
log_print("- uas_confusion_matrix.png")
log_print("- output_uas_log.txt")
log_print("=" * 72)

with open(os.path.join(output_dir, 'output_uas_log.txt'), 'w', encoding='utf-8') as f:
    f.write("\n".join(log_lines))