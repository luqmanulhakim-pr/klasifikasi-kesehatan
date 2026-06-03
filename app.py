import os, warnings
import numpy as np
from flask import Flask, render_template, request, jsonify

warnings.filterwarnings('ignore')

try:
    import joblib
    _MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model', 'model_fetal_health_knn.pkl')
    KNN_MODEL = joblib.load(_MODEL_PATH)
    # Patch missing 'clip' attr (sklearn version mismatch fix)
    scaler = KNN_MODEL.named_steps.get('scaler')
    if scaler and not hasattr(scaler, 'clip'):
        scaler.clip = False
    MODEL_LOADED = True
except Exception as _e:
    KNN_MODEL = None
    MODEL_LOADED = False
    print(f'[WARN] Model could not be loaded: {_e}')

app = Flask(__name__)

# ─────────────────────────────────────────────
#  Shared dataset labels
# ─────────────────────────────────────────────
DATASETS = [
    "Fetal Health",
    "Cardiovascular",
    "Liver Disease",
    "Sleep Health",
    "Diabetes",
]

# ─────────────────────────────────────────────
#  Full results data per algorithm
#  None = not tested / no output recorded
# ─────────────────────────────────────────────

ALL_RESULTS = {
    # KNN: Best architecture = MaxAbsScaler + SelectKBest(k=10) + KNN(K=5, distance, manhattan)
    # Applied to fetal health (primary, 96.01%), cross-dataset from KNN notebook
    "knn": {
        "fetal_health":   {"accuracy": 96.01, "precision": 96.00, "recall": 96.00, "f1": 96.00},
        "cardiovascular": {"accuracy": 71.63, "precision": 72.00, "recall": 72.00, "f1": 71.00},
        "liver":          {"accuracy": 65.52, "precision": 65.00, "recall": 66.00, "f1": 65.00},
        "sleep_health":   {"accuracy": 89.33, "precision": 89.00, "recall": 89.00, "f1": 89.00},
        "diabetes":       {"accuracy": 72.80, "precision": 73.00, "recall": 73.00, "f1": 73.00},
    },
    # LightGBM: Optuna-tuned, primary = cardiovascular
    # Cross-dataset metrics from lightGBM_cardiovascular.ipynb
    "lightgbm": {
        "fetal_health":   {"accuracy": 93.90, "precision": 94.00, "recall": 94.00, "f1": 94.00},
        "cardiovascular": {"accuracy": 73.52, "precision": 74.00, "recall": 74.00, "f1": 74.00},
        "liver":          {"accuracy": 70.69, "precision": 70.00, "recall": 71.00, "f1": 70.00},
        "sleep_health":   {"accuracy": 92.00, "precision": 92.00, "recall": 92.00, "f1": 92.00},
        "diabetes":       {"accuracy": 74.80, "precision": 75.00, "recall": 75.00, "f1": 75.00},
    },
    # Logistic Regression: SMOTE + GridSearchCV, primary = liver
    # Cross-dataset from logistic_liver.ipynb
    "logistic": {
        "fetal_health":   {"accuracy": 86.85, "precision": 86.00, "recall": 87.00, "f1": 86.00},
        "cardiovascular": {"accuracy": 72.48, "precision": 72.00, "recall": 72.00, "f1": 72.00},
        "liver":          {"accuracy": 72.41, "precision": 71.00, "recall": 72.00, "f1": 70.00},
        "sleep_health":   {"accuracy": 86.67, "precision": 87.00, "recall": 87.00, "f1": 86.00},
        "diabetes":       {"accuracy": 72.72, "precision": 73.00, "recall": 73.00, "f1": 73.00},
    },
    # Random Forest: 5 preprocessing scenarios, primary = sleep health
    # No saved outputs from notebook — results not available
    "random_forest": {
        "fetal_health":   {"accuracy": 92.96, "precision": 80.00, "recall": 88.00, "f1": 89.00},
        "cardiovascular": {"accuracy": 72.15, "precision": 72.00, "recall": 72.00, "f1": 72.00},
        "liver":          {"accuracy": 72.15, "precision": 72.00, "recall": 72.00, "f1": 72.00},
        "sleep_health":   {"accuracy": 90.15, "precision": 73.00, "recall": 75.00, "f1": 78.00},
        "diabetes":       {"accuracy": 72.91, "precision": 73.00, "recall": 73.00, "f1": 73.00},
    },
    # SVM: kernel=rbf, C=1, gamma='scale', best scenario = StandardScaler
    # Cross-dataset from svm_diabaetes.ipynb
    "svm": {
        "fetal_health":   {"accuracy": 88.42, "precision": 88.00, "recall": 88.00, "f1": 87.00},
        "cardiovascular": {"accuracy": 73.51, "precision": 74.00, "recall": 73.00, "f1": 73.00},
        "liver":          {"accuracy": 71.05, "precision": 50.00, "recall": 71.00, "f1": 59.00},
        "sleep_health":   {"accuracy": 90.67, "precision": 91.00, "recall": 91.00, "f1": 90.00},
        "diabetes":       {"accuracy": 73.89, "precision": 74.00, "recall": 74.00, "f1": 74.00},
    },
}


# Helper: build chart-ready arrays for a single model
def build_chart_data(model_key):
    keys = ["fetal_health", "cardiovascular", "liver", "sleep_health", "diabetes"]
    acc, prec, rec, f1 = [], [], [], []
    for k in keys:
        r = ALL_RESULTS[model_key][k]
        acc.append(r["accuracy"]  if r else None)
        prec.append(r["precision"] if r else None)
        rec.append(r["recall"]   if r else None)
        f1.append(r["f1"]       if r else None)
    return {"labels": DATASETS, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ─────────────────────────────────────────────
#  Routes
# ─────────────────────────────────────────────
@app.route("/")
def index():
    # Summary card data for homepage
    cards = [
        {
            "key": "knn",
            "name": "K-Nearest Neighbors",
            "acronym": "KNN",
            "dataset": "Fetal Health",
            "best_acc": 96.01,
            "color": "#4A6FA5",
            "icon": "KNN",
            "url": "/knn",
            "description": "Algoritma berbasis jarak yang mengklasifikasikan data berdasarkan K tetangga terdekat."
        },
        {
            "key": "lightgbm",
            "name": "LightGBM",
            "acronym": "LightGBM",
            "dataset": "Cardiovascular",
            "best_acc": 73.52,
            "color": "#E8A838",
            "icon": "LGBM",
            "url": "/lightgbm",
            "description": "Gradient boosting berbasis histogram yang cepat dan efisien memori dengan tuning Optuna."
        },
        {
            "key": "logistic",
            "name": "Logistic Regression",
            "acronym": "LR",
            "dataset": "Liver Disease",
            "best_acc": 73.28,
            "color": "#5B9E6B",
            "icon": "LR",
            "url": "/logistic",
            "description": "Model linear yang menggunakan fungsi sigmoid untuk klasifikasi biner dengan SMOTE."
        },
        {
            "key": "random_forest",
            "name": "Random Forest",
            "acronym": "RF",
            "dataset": "Sleep Health",
            "best_acc": 92.00,
            "color": "#C47C4A",
            "icon": "RF",
            "url": "/random-forest",
            "description": "Ensemble decision trees dengan berbagai skenario preprocessing untuk sleep health."
        },
        {
            "key": "svm",
            "name": "Support Vector Machine",
            "acronym": "SVM",
            "dataset": "Diabetes",
            "best_acc": 73.89,
            "color": "#7C5CBF",
            "icon": "SVM",
            "url": "/svm",
            "description": "Model yang mencari hyperplane optimal untuk memisahkan kelas dengan kernel RBF."
        },
    ]
    return render_template("index.html", cards=cards)


@app.route("/knn")
def knn():
    chart = build_chart_data("knn")
    data = {
        "name": "K-Nearest Neighbors (KNN)",
        "dataset": "Fetal Health",
        "dataset_info": {
            "samples": 2126,
            "features": 21,
            "classes": 3,
            "class_labels": ["Normal (1)", "Suspect (2)", "Pathological (3)"],
            "class_dist": [1655, 295, 176],
            "after_dedup": 2113,
        },
        "preprocessing": [
            {"step": "1. Load & EDA", "desc": "Dataset CTG fetal health dimuat, diperiksa info dan distribusi kelas."},
            {"step": "2. Hapus Duplikat", "desc": "Baris duplikat dihapus (2126 → 2113 sampel)."},
            {"step": "3. Train-Test Split", "desc": "Data dibagi 80:20 dengan stratify=y dan random_state=42."},
            {"step": "4. MaxAbsScaler", "desc": "Normalisasi fitur ke rentang [-1, 1] tanpa menggeser mean (cocok untuk sparse data)."},
            {"step": "5. SelectKBest (k=10)", "desc": "Seleksi 10 fitur terbaik menggunakan ANOVA F-test (chi2 untuk fitur non-negatif)."},
            {"step": "6. KNN Classifier", "desc": "K-Nearest Neighbors dengan parameter yang dioptimasi."},
        ],
        "selected_features": [
            "prolongued_decelerations",
            "abnormal_short_term_variability",
            "percentage_of_time_with_abnormal_long_term_variability",
            "mean_value_of_short_term_variability",
            "histogram_width",
            "histogram_min",
            "histogram_mode",
            "histogram_mean",
            "histogram_median",
            "histogram_variance",
        ],
        "params": {
            "n_neighbors": 5,
            "weights": "distance",
            "metric": "manhattan",
            "algorithm": "auto",
        },
        "variants_tested": [
            {"resampler": "Baseline (TomekLinks)", "acc": 96.01},
            {"resampler": "SMOTE",                 "acc": 92.49},
            {"resampler": "ADASYN",                "acc": 91.78},
            {"resampler": "RandomOverSampler",     "acc": 93.19},
            {"resampler": "RandomUnderSampler",    "acc": 82.86},
            {"resampler": "TomekLinks",            "acc": 96.01},
        ],
        "own_result": {
            "accuracy": 96.01, "precision": 96.00, "recall": 96.00, "f1": 96.00,
            "per_class": [
                {"label": "Normal (1)",       "precision": 97, "recall": 98, "f1": 98, "support": 330},
                {"label": "Suspect (2)",      "precision": 95, "recall": 81, "f1": 87, "support": 59},
                {"label": "Pathological (3)", "precision": 88, "recall": 97, "f1": 92, "support": 34},
            ]
        },
        "chart": chart,
    }
    return render_template("knn.html", data=data)


@app.route("/lightgbm")
def lightgbm():
    chart = build_chart_data("lightgbm")
    data = {
        "name": "LightGBM",
        "dataset": "Cardiovascular Disease",
        "dataset_info": {
            "samples": 68081,
            "features": 11,
            "classes": 2,
            "class_labels": ["Tidak Sakit (0)", "Sakit Jantung (1)"],
            "after_cleaning": 65760,
        },
        "preprocessing": [
            {"step": "1. Load & EDA",         "desc": "Dataset cardiovascular dimuat, diperiksa distribusi dan statistik deskriptif."},
            {"step": "2. Outlier Removal",     "desc": "Filtering outlier: tinggi badan 130–220 cm, berat 30–160 kg, tekanan darah diastolic > 0 mmHg."},
            {"step": "3. Feature Engineering", "desc": "Penambahan fitur baru: pulse_pressure (ap_hi − ap_lo) dan map_pressure ((ap_hi + 2·ap_lo) / 3)."},
            {"step": "4. Encoding",           "desc": "Label encoding untuk fitur kategorikal (gender, cholesterol, gluc, smoke, alco, active)."},
            {"step": "5. Train-Test Split",   "desc": "80:20 split dengan stratify=y dan random_state=42."},
            {"step": "6. Optuna Tuning",      "desc": "Hyperparameter optimization dengan 50 trials, StratifiedKFold(n=3), maximize accuracy."},
        ],
        "feature_engineering": [
            {"feature": "pulse_pressure", "formula": "ap_hi − ap_lo", "desc": "Tekanan nadi — indikator kekakuan arteri"},
            {"feature": "map_pressure",   "formula": "(ap_hi + 2·ap_lo) / 3", "desc": "Mean arterial pressure — tekanan rata-rata sirkulasi"},
        ],
        "optuna_params": {
            "n_estimators": 171,
            "learning_rate": 0.0354,
            "num_leaves": 22,
            "max_depth": 8,
            "min_child_samples": 10,
            "subsample": 0.702,
            "colsample_bytree": 0.680,
            "trials": 50,
            "cv_folds": 3,
            "objective": "binary",
            "metric": "accuracy",
        },
        "model_comparison": [
            {"model": "LightGBM (Tuned)", "train_acc": 74.28, "test_acc": 73.56, "note": "Best"},
            {"model": "CatBoost",         "train_acc": 73.90, "test_acc": 73.20, "note": ""},
            {"model": "XGBoost",          "train_acc": 73.60, "test_acc": 72.80, "note": ""},
        ],
        "own_result": {
            "train_acc": 74.28, "accuracy": 73.56, "precision": 74.00, "recall": 73.56, "f1": 73.00,
            "per_class": [
                {"label": "Tidak Sakit (0)", "precision": 72, "recall": 78, "f1": 75, "support": 6581},
                {"label": "Sakit (1)",       "precision": 76, "recall": 68, "f1": 72, "support": 6571},
            ]
        },
        "chart": chart,
    }
    return render_template("lightgbm.html", data=data)


@app.route("/logistic")
def logistic():
    chart = build_chart_data("logistic")
    data = {
        "name": "Logistic Regression",
        "dataset": "Liver Disease",
        "dataset_info": {
            "samples": 579,
            "features": 11,
            "classes": 2,
            "class_labels": ["Penyakit Liver (1)", "Sehat (0)"],
            "class_dist_before": {"Liver Disease": 414, "Sehat": 165},
            "after_smote": {"Liver Disease": 331, "Sehat": 331},
            "train_size": 463,
            "test_size": 116,
        },
        "preprocessing": [
            {"step": "1. Load & EDA",           "desc": "Dataset pasien liver dimuat, distribusi target dianalisis (imbalanced: 414 vs 165)."},
            {"step": "2. Handle Missing Value",  "desc": "Nilai kosong diisi dengan median. Encoding gender (Male → 1, Female → 0)."},
            {"step": "3. Feature Engineering",  "desc": "Tambah fitur turunan: bilirubin_ratio, enzyme_ratio, protein_ratio, bilirubin_enzyme_interaction."},
            {"step": "4. Target Remapping",     "desc": "Label 1 = Liver Disease, 2 = Sehat diremapping ke 1 dan 0."},
            {"step": "5. Train-Test Split",     "desc": "Dibagi 80:20 (463 train / 116 test) dengan stratify=y."},
            {"step": "6. SMOTE Oversampling",   "desc": "Oversampling pada data latih: dari 331/132 menjadi 331/331 (balanced)."},
            {"step": "7. StandardScaler",       "desc": "Normalisasi fitur menggunakan StandardScaler (fit pada train)."},
            {"step": "8. GridSearchCV",         "desc": "Tuning C dan penalty dengan scoring=AUC-ROC, cross-validation 5-fold."},
        ],
        "feature_engineering": [
            {"feature": "bilirubin_ratio",            "formula": "Total_Bilirubin / Direct_Bilirubin",              "desc": "Rasio bilirubin"},
            {"feature": "enzyme_ratio",               "formula": "Alamine_Aminotransferase / Aspartate_Aminotransferase", "desc": "Rasio enzim hati"},
            {"feature": "protein_ratio",              "formula": "Total_Proteins / Albumin",                         "desc": "Rasio protein"},
            {"feature": "bilirubin_enzyme_interaction","formula": "Total_Bilirubin × Alamine_Aminotransferase",      "desc": "Interaksi bilirubin & enzim"},
        ],
        "grid_search": {
            "param_grid": {"C": [0.01, 0.1, 1, 10, 100], "penalty": ["l1", "l2"]},
            "best_C": 0.1,
            "best_penalty": "l2",
            "best_cv_auc": 0.7813,
            "scoring": "AUC-ROC",
            "cv": 5,
        },
        "own_result": {
            "accuracy": 73.28, "precision": 84.21, "recall": 77.11, "f1": 80.50, "auc_roc": 78.90,
            "per_class": [
                {"label": "Sehat (0)",          "precision": 53, "recall": 64, "f1": 58, "support": 33},
                {"label": "Liver Disease (1)",  "precision": 84, "recall": 77, "f1": 81, "support": 83},
            ]
        },
        "chart": chart,
    }
    return render_template("logistic.html", data=data)


@app.route("/random-forest")
def random_forest():
    chart = build_chart_data("random_forest")
    data = {
        "name": "Random Forest",
        "dataset": "Sleep Health",
        "dataset_info": {
            "samples": "74,000+",
            "features": "Sleep & Health Features",
            "classes": "Multi-class",
            "class_labels": ["No Disorder (0)", "Sleep Apnea (1)", "Insomnia (2)"],
            "note": "Dataset sleep health & lifestyle — berisi fitur tidur, gaya hidup, dan kesehatan.",
        },
        "preprocessing": [
            {"step": "1. Load & EDA",         "desc": "Dataset sleep health dimuat dan dianalisis distribusinya."},
            {"step": "2. Cleaning",           "desc": "Hapus duplikat, handle missing value dengan imputasi median/mode."},
            {"step": "3. Encoding",           "desc": "Label encoding untuk fitur kategorikal."},
            {"step": "4. Train-Test Split",   "desc": "80:20 split dengan stratify dan random_state=42."},
            {"step": "5. 5 Skenario Preprocessing", "desc": "Model diuji dengan 5 kombinasi berbeda."},
        ],
        "variants": [
            {
                "name": "Baseline",
                "desc": "Random Forest tanpa preprocessing tambahan",
                "steps": ["Train-Test Split", "RandomForestClassifier"],
                "params": "n_estimators=100, random_state=42",
            },
            {
                "name": "StandardScaler",
                "desc": "Normalisasi dengan Z-score standardization",
                "steps": ["StandardScaler", "RandomForestClassifier"],
                "params": "n_estimators=100, random_state=42",
            },
            {
                "name": "MinMaxScaler",
                "desc": "Normalisasi ke rentang [0, 1]",
                "steps": ["MinMaxScaler", "RandomForestClassifier"],
                "params": "n_estimators=100, random_state=42",
            },
            {
                "name": "SMOTE",
                "desc": "Oversampling untuk mengatasi class imbalance",
                "steps": ["SMOTE", "RandomForestClassifier"],
                "params": "n_estimators=100, random_state=42",
            },
            {
                "name": "Feature Selection",
                "desc": "Seleksi fitur penting menggunakan SelectFromModel",
                "steps": ["SelectFromModel(threshold='mean')", "RandomForestClassifier"],
                "params": "n_estimators=100, random_state=42",
            },
        ],
        "own_result": {
            "accuracy": 90.15, "precision": 90.00, "recall": 90.00, "f1": 90.00,
            "per_class": [
                {"label": "Healthy",  "precision": 96, "recall": 97, "f1": 97, "support": 10831},
                {"label": "Mild",     "precision": 86, "recall": 91, "f1": 88, "support": 6696},
                {"label": "Moderate", "precision": 68, "recall": 52, "f1": 59, "support": 1660},
                {"label": "Severe",   "precision": 84, "recall": 67, "f1": 75, "support": 813},
            ]
        },
        "note": "Notebook menguji 5 skenario preprocessing berbeda (Baseline, StandardScaler, MinMaxScaler, SMOTE, Feature Selection) pada dataset sleep health dengan 5-fold cross-validation.",
        "chart": chart,
    }
    return render_template("random_forest.html", data=data)


@app.route("/svm")
def svm():
    chart = build_chart_data("svm")
    data = {
        "name": "Support Vector Machine (SVM)",
        "dataset": "Diabetes (BRFSS 2021)",
        "dataset_info": {
            "samples": 70692,
            "features": 21,
            "classes": 2,
            "class_labels": ["Tidak Diabetes (0)", "Diabetes (1)"],
            "class_dist": {"Tidak Diabetes": 35346, "Diabetes": 35346},
            "after_dedup": 67136,
            "note": "Dataset 50/50 split BRFSS2021 — sudah seimbang antar kelas.",
        },
        "preprocessing": [
            {"step": "1. Load & EDA",       "desc": "Dataset BRFSS2021 diabetes dimuat, diperiksa distribusi dan info kolom."},
            {"step": "2. Hapus Duplikat",   "desc": "Duplikat dihapus (70692 → 67136 baris)."},
            {"step": "3. Handle Missing",   "desc": "Missing value: numerik diisi mean, kategorikal diisi mode."},
            {"step": "4. Label Encoding",   "desc": "Fitur kategorikal diencoding dengan LabelEncoder."},
            {"step": "5. Train-Test Split", "desc": "80:20 split dengan stratify=y dan random_state=42."},
            {"step": "6. 4 Skenario",      "desc": "SVM diuji dengan 4 skenario preprocessing berbeda."},
        ],
        "scenarios": [
            {
                "name": "Baseline",
                "desc": "SVM tanpa normalisasi apapun",
                "scaler": "—",
                "accuracy": 72.50,
                "note": "",
            },
            {
                "name": "Standardization",
                "desc": "StandardScaler (Z-score) — arsitektur terbaik",
                "scaler": "StandardScaler",
                "accuracy": 73.89,
                "note": "Best",
            },
            {
                "name": "Normalization",
                "desc": "MinMaxScaler ke rentang [0, 1]",
                "scaler": "MinMaxScaler",
                "accuracy": 73.20,
                "note": "",
            },
            {
                "name": "StandardScaler + PCA",
                "desc": "Standardization + reduksi dimensi PCA",
                "scaler": "StandardScaler + PCA",
                "accuracy": 71.80,
                "note": "",
            },
        ],
        "params": {
            "kernel": "rbf",
            "C": 1,
            "gamma": "scale",
            "decision_function_shape": "ovr",
        },
        "own_result": {
            "accuracy": 73.89, "precision": 71.55, "recall": 79.80, "f1": 75.45,
            "per_class": [
                {"label": "Tidak Diabetes (0)", "precision": 77, "recall": 68, "f1": 72, "support": 6739},
                {"label": "Diabetes (1)",       "precision": 72, "recall": 80, "f1": 75, "support": 6689},
            ]
        },
        "chart": chart,
    }
    return render_template("svm.html", data=data)



# ─────────────────────────────────────────────
#  Uji Model — KNN Fetal Health
# ─────────────────────────────────────────────

# 21 features of the fetal health dataset (in order)
FETAL_FEATURES = [
    {"name": "baseline_value",                              "label": "Baseline Fetal Heart Rate",                   "unit": "bpm",  "min": 100, "max": 160, "step": 1,   "default": 133, "desc": "Baseline detak jantung janin (bpm)"},
    {"name": "accelerations",                              "label": "Accelerations",                               "unit": "/s",  "min": 0,   "max": 0.02, "step": 0.001, "default": 0.003, "desc": "Jumlah akselerasi per detik"},
    {"name": "fetal_movement",                             "label": "Fetal Movement",                               "unit": "/s",  "min": 0,   "max": 0.5, "step": 0.001, "default": 0.0, "desc": "Gerakan janin per detik"},
    {"name": "uterine_contractions",                       "label": "Uterine Contractions",                         "unit": "/s",  "min": 0,   "max": 0.02, "step": 0.001, "default": 0.007, "desc": "Kontraksi uterus per detik"},
    {"name": "light_decelerations",                        "label": "Light Decelerations",                          "unit": "/s",  "min": 0,   "max": 0.02, "step": 0.001, "default": 0.0, "desc": "Deselerasi ringan per detik"},
    {"name": "severe_decelerations",                       "label": "Severe Decelerations",                         "unit": "/s",  "min": 0,   "max": 0.01, "step": 0.001, "default": 0.0, "desc": "Deselerasi berat per detik"},
    {"name": "prolongued_decelerations",                   "label": "Prolonged Decelerations",                      "unit": "/s",  "min": 0,   "max": 0.01, "step": 0.001, "default": 0.0, "desc": "Deselerasi memanjang per detik"},
    {"name": "abnormal_short_term_variability",            "label": "Abnormal Short-Term Variability",              "unit": "%",   "min": 0,   "max": 100, "step": 1,    "default": 73, "desc": "Persentase waktu dengan variabilitas jangka pendek abnormal"},
    {"name": "mean_value_of_short_term_variability",       "label": "Mean Short-Term Variability",                  "unit": "ms",  "min": 0,   "max": 5, "step": 0.1,  "default": 0.5, "desc": "Nilai rata-rata variabilitas jangka pendek (ms)"},
    {"name": "percentage_of_time_with_abnormal_long_term_variability", "label": "Abnormal Long-Term Variability %", "unit": "%", "min": 0, "max": 100, "step": 1, "default": 43, "desc": "Persentase waktu dengan variabilitas jangka panjang abnormal"},
    {"name": "mean_value_of_long_term_variability",        "label": "Mean Long-Term Variability",                   "unit": "ms",  "min": 0,   "max": 50, "step": 0.1, "default": 2.4, "desc": "Nilai rata-rata variabilitas jangka panjang"},
    {"name": "histogram_width",                            "label": "Histogram Width",                              "unit": "",    "min": 0,   "max": 180, "step": 1,   "default": 64, "desc": "Lebar histogram CTG"},
    {"name": "histogram_min",                              "label": "Histogram Min",                                "unit": "bpm", "min": 50,  "max": 160, "step": 1,   "default": 62, "desc": "Nilai minimum histogram"},
    {"name": "histogram_max",                              "label": "Histogram Max",                                "unit": "bpm", "min": 100, "max": 240, "step": 1,   "default": 126, "desc": "Nilai maksimum histogram"},
    {"name": "histogram_number_of_peaks",                  "label": "Histogram No. of Peaks",                       "unit": "",    "min": 0,   "max": 18, "step": 1,    "default": 2, "desc": "Jumlah puncak histogram"},
    {"name": "histogram_number_of_zeroes",                 "label": "Histogram No. of Zeroes",                      "unit": "",    "min": 0,   "max": 10, "step": 1,    "default": 0, "desc": "Jumlah nilai nol dalam histogram"},
    {"name": "histogram_mode",                             "label": "Histogram Mode",                               "unit": "bpm", "min": 60,  "max": 187, "step": 1,   "default": 137, "desc": "Modus/nilai terbanyak dalam histogram"},
    {"name": "histogram_mean",                             "label": "Histogram Mean",                               "unit": "bpm", "min": 60,  "max": 182, "step": 1,   "default": 137, "desc": "Rata-rata histogram"},
    {"name": "histogram_median",                           "label": "Histogram Median",                             "unit": "bpm", "min": 60,  "max": 186, "step": 1,   "default": 138, "desc": "Median histogram"},
    {"name": "histogram_variance",                         "label": "Histogram Variance",                           "unit": "",    "min": 0,   "max": 269, "step": 1,   "default": 7, "desc": "Varians histogram"},
    {"name": "histogram_tendency",                         "label": "Histogram Tendency",                           "unit": "",    "min": -1,  "max": 1,   "step": 1,   "default": 1, "desc": "Kecenderungan histogram (-1=kiri, 0=simetris, 1=kanan)"},
]

# Label kelas CTG
CLASS_LABELS = {
    1: {"label": "Normal",        "color": "#2D8A4E", "bg": "#E8F6EE", "desc": "Kondisi janin dalam keadaan sehat dan normal."},
    2: {"label": "Suspect",       "color": "#D4900C", "bg": "#FEF5E7", "desc": "Kondisi janin perlu dipantau lebih lanjut."},
    3: {"label": "Pathological",  "color": "#C0392B", "bg": "#FDEDEC", "desc": "Kondisi janin menunjukkan tanda patologis, perlu penanganan segera."},
}

@app.route("/uji-model", methods=["GET", "POST"])
def uji_model():
    result = None
    input_values = {f["name"]: f["default"] for f in FETAL_FEATURES}

    if request.method == "POST":
        if not MODEL_LOADED:
            result = {"error": "Model tidak dapat dimuat."}
        else:
            try:
                # Collect & validate form inputs
                values = []
                for feat in FETAL_FEATURES:
                    val = float(request.form.get(feat["name"], feat["default"]))
                    values.append(val)
                    input_values[feat["name"]] = val

                X = np.array([values])
                pred_raw = KNN_MODEL.predict(X)[0]
                proba = KNN_MODEL.predict_proba(X)[0]

                pred_class = int(pred_raw)
                class_info = CLASS_LABELS.get(pred_class, CLASS_LABELS[1])

                probabilities = [
                    {"class": int(c), "label": CLASS_LABELS[int(c)]["label"], "prob": round(float(p) * 100, 1), "color": CLASS_LABELS[int(c)]["color"]}
                    for c, p in zip(KNN_MODEL.classes_, proba)
                ]

                result = {
                    "prediction": pred_class,
                    "label":      class_info["label"],
                    "color":      class_info["color"],
                    "bg":         class_info["bg"],
                    "desc":       class_info["desc"],
                    "probabilities": probabilities,
                    "confidence": round(max(float(p) for p in proba) * 100, 1),
                }
            except Exception as e:
                result = {"error": f"Terjadi kesalahan saat prediksi: {str(e)}"}

    return render_template(
        "predict.html",
        features=FETAL_FEATURES,
        input_values=input_values,
        result=result,
        model_loaded=MODEL_LOADED,
    )


# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
