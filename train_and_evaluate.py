"""
Training, Evaluasi, dan Penyimpanan Model Backpropagation Neural Network (BPNN)
untuk Klasifikasi Kualitas Air (mssmartypants/water-quality).
"""

import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATASET_PATH = os.path.join("dataset", "waterQuality1.csv")
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

FEATURE_METADATA = {
    "aluminium": {"label": "Aluminium (Al)", "unit": "mg/L", "threshold": 2.8, "ref": "Dataset Threshold (>2.8 mg/L); WHO Operational Goal <=0.2 mg/L"},
    "ammonia": {"label": "Ammonia (NH3)", "unit": "mg/L", "threshold": 32.5, "ref": "Dataset Threshold (>32.5 mg/L); US EPA Chloramine Precursor"},
    "arsenic": {"label": "Arsenic (As)", "unit": "mg/L", "threshold": 0.01, "ref": "WHO GDWQ & US EPA MCL (0.01 mg/L)"},
    "barium": {"label": "Barium (Ba)", "unit": "mg/L", "threshold": 2.0, "ref": "US EPA MCL (2.0 mg/L)"},
    "cadmium": {"label": "Cadmium (Cd)", "unit": "mg/L", "threshold": 0.005, "ref": "US EPA MCL (0.005 mg/L); WHO GDWQ (0.003 mg/L)"},
    "chloramine": {"label": "Chloramine", "unit": "mg/L", "threshold": 4.0, "ref": "US EPA MRDL (4.0 mg/L)"},
    "chromium": {"label": "Chromium (Cr)", "unit": "mg/L", "threshold": 0.1, "ref": "US EPA MCL (0.1 mg/L); WHO GDWQ (0.05 mg/L)"},
    "copper": {"label": "Copper (Cu)", "unit": "mg/L", "threshold": 1.3, "ref": "US EPA Action Level (1.3 mg/L); WHO GDWQ (2.0 mg/L)"},
    "flouride": {"label": "Fluoride (F-)", "unit": "mg/L", "threshold": 1.5, "ref": "WHO GDWQ (1.5 mg/L)"},
    "bacteria": {"label": "Bacteria", "unit": "CFU/mL (norm.)", "threshold": 0.0, "ref": "US EPA Revised Total Coliform Rule / Zero Pathogen Goal"},
    "viruses": {"label": "Viruses", "unit": "PFU/mL (norm.)", "threshold": 0.0, "ref": "US EPA Surface Water Treatment Rule (MCLG = 0)"},
    "lead": {"label": "Lead (Pb)", "unit": "mg/L", "threshold": 0.015, "ref": "US EPA Action Level (0.015 mg/L); WHO GDWQ (0.01 mg/L)"},
    "nitrates": {"label": "Nitrates (NO3-)", "unit": "mg/L", "threshold": 10.0, "ref": "US EPA MCL (10 mg/L as N); WHO GDWQ (50 mg/L as NO3-)"},
    "nitrites": {"label": "Nitrites (NO2-)", "unit": "mg/L", "threshold": 1.0, "ref": "US EPA MCL (1.0 mg/L as N); WHO GDWQ (3.0 mg/L as NO2-)"},
    "mercury": {"label": "Mercury (Hg)", "unit": "mg/L", "threshold": 0.002, "ref": "US EPA MCL (0.002 mg/L); WHO GDWQ (0.006 mg/L)"},
    "perchlorate": {"label": "Perchlorate (ClO4-)", "unit": "ug/L", "threshold": 56.0, "ref": "Dataset Threshold (>56); US EPA Regulatory Determination"},
    "radium": {"label": "Radium (Ra)", "unit": "pCi/L", "threshold": 5.0, "ref": "US EPA MCL Combined Ra-226/Ra-228 (5 pCi/L)"},
    "selenium": {"label": "Selenium (Se)", "unit": "mg/L", "threshold": 0.5, "ref": "Dataset Threshold (>0.5); US EPA MCL (0.05 mg/L); WHO (0.04 mg/L)"},
    "silver": {"label": "Silver (Ag)", "unit": "mg/L", "threshold": 0.1, "ref": "US EPA Secondary Standard NSDWR (0.10 mg/L)"},
    "uranium": {"label": "Uranium (U)", "unit": "mg/L", "threshold": 0.3, "ref": "Dataset Threshold (>0.3); US EPA MCL & WHO (0.03 mg/L)"},
}


def load_and_preprocess(path: str):
    df_raw = pd.read_csv(path)
    raw_rows = len(df_raw)
    invalid_rows = int((df_raw["ammonia"] == "#NUM!").sum())

    df = df_raw.replace("#NUM!", np.nan).dropna().copy()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col])
    df["is_safe"] = df["is_safe"].astype(int)

    neg_ammonia = int((df["ammonia"] < 0).sum())
    df["ammonia"] = df["ammonia"].clip(lower=0.0)
    duplicates = int(df.duplicated().sum())
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    X = df.drop(columns=["is_safe"])
    y = df["is_safe"]

    # Evaluasi outlier dengan metode 1.5 x IQR (dipertahankan karena nilai polusi valid)
    q1 = X.quantile(0.25)
    q3 = X.quantile(0.75)
    iqr = q3 - q1
    iqr_outlier_rows = int(((X < (q1 - 1.5 * iqr)) | (X > (q3 + 1.5 * iqr))).any(axis=1).sum())

    # Split: 70% Train, 15% Validation, 15% Test (Stratified)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    prep_summary = {
        "raw_rows": raw_rows,
        "invalid_num_rows_removed": invalid_rows,
        "negative_ammonia_clipped": neg_ammonia,
        "duplicates_found": duplicates,
        "categorical_columns": categorical_cols,
        "iqr_outlier_rows_retained": iqr_outlier_rows,
        "clean_rows": len(df),
        "safe_count": int((y == 1).sum()),
        "unsafe_count": int((y == 0).sum()),
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
        "features": X.columns.tolist(),
    }
    return df, X_train, X_val, X_test, X_train_s, X_val_s, X_test_s, y_train, y_val, y_test, scaler, prep_summary


def build_bpnn(input_dim: int, hidden_layers: list[int], lr: float, activation: str = "relu"):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for units in hidden_layers:
        model.add(tf.keras.layers.Dense(units, activation=activation))
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_eda(df: pd.DataFrame):
    sns.set_theme(style="whitegrid")

    # 1. Class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["is_safe"].value_counts().sort_index()
    bars = ax.bar(
        ["Tidak Aman (0)", "Aman (1)"],
        counts.values,
        color=["#e74c3c", "#2ecc71"],
        edgecolor="black",
        alpha=0.88,
    )
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 120,
            f"{val} ({pct:.2f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_title("Distribusi Kelas Target (is_safe)", fontsize=13, fontweight="bold")
    ax.set_ylabel("Jumlah Sampel")
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "class_distribution.png"), dpi=150)
    plt.close()

    # 2. Correlation heatmap
    fig, ax = plt.subplots(figsize=(13, 10))
    corr = df.corr()
    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0,
        annot=False,
        linewidths=0.4,
        ax=ax,
    )
    ax.set_title("Matriks Korelasi Antar Fitur Kualitas Air dan Target (is_safe)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()


def main():
    (
        df,
        X_train,
        X_val,
        X_test,
        X_train_s,
        X_val_s,
        X_test_s,
        y_train,
        y_val,
        y_test,
        scaler,
        prep_summary,
    ) = load_and_preprocess(DATASET_PATH)

    plot_eda(df)

    cw_vals = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    class_weight = {0: float(cw_vals[0]), 1: float(cw_vals[1])}

    experiments = [
        {
            "id": "Model 1",
            "description": "1 Hidden Layer (16)",
            "hidden_layers": [16],
            "lr": 0.01,
            "epochs": 100,
            "batch_size": 32,
            "class_weight": None,
        },
        {
            "id": "Model 2",
            "description": "2 Hidden Layers (32-16)",
            "hidden_layers": [32, 16],
            "lr": 0.01,
            "epochs": 100,
            "batch_size": 32,
            "class_weight": None,
        },
        {
            "id": "Model 3",
            "description": "3 Hidden Layers (64-32-16)",
            "hidden_layers": [64, 32, 16],
            "lr": 0.001,
            "epochs": 100,
            "batch_size": 32,
            "class_weight": None,
        },
        {
            "id": "Model 4",
            "description": "3 Hidden Layers (64-32-16) + Class Weight",
            "hidden_layers": [64, 32, 16],
            "lr": 0.001,
            "epochs": 100,
            "batch_size": 32,
            "class_weight": class_weight,
        },
    ]

    results = []
    histories = {}
    roc_data = {}
    cms = {}
    trained_models = {}

    for exp in experiments:
        model = build_bpnn(X_train_s.shape[1], exp["hidden_layers"], exp["lr"])
        hist = model.fit(
            X_train_s,
            y_train,
            validation_data=(X_val_s, y_val),
            epochs=exp["epochs"],
            batch_size=exp["batch_size"],
            class_weight=exp["class_weight"],
            verbose=0,
        )

        y_prob = model.predict(X_test_s, verbose=0).ravel()
        y_pred = (y_prob >= 0.5).astype(int)

        acc = float(accuracy_score(y_test, y_pred))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_prob))
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        epochs_run = len(hist.history["loss"])
        results.append(
            {
                "id": exp["id"],
                "description": exp["description"],
                "architecture": "20 - " + " - ".join(map(str, exp["hidden_layers"])) + " - 1",
                "hidden_layers": "-".join(map(str, exp["hidden_layers"])),
                "num_hidden_layers": len(exp["hidden_layers"]),
                "total_hidden_nodes": sum(exp["hidden_layers"]),
                "learning_rate": exp["lr"],
                "max_epochs": exp["epochs"],
                "epochs_run": epochs_run,
                "batch_size": exp["batch_size"],
                "class_weight": "Balanced" if exp["class_weight"] else "None",
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(auc, 4),
                "confusion_matrix": cm.tolist(),
                "classification_report": classification_report(y_test, y_pred, output_dict=True),
            }
        )
        histories[exp["id"]] = hist.history
        roc_data[exp["id"]] = (fpr, tpr, auc)
        cms[exp["id"]] = cm
        trained_models[exp["id"]] = model

    # Best model selected based on highest F1-Score & Accuracy balance
    best_res = max(results, key=lambda r: (r["f1_score"], r["accuracy"]))
    best_id = best_res["id"]
    best_model = trained_models[best_id]

    best_model.save(os.path.join(MODELS_DIR, "best_bpnn_model.keras"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    # Save sample test rows for Streamlit quick demo
    test_samples = X_test.copy()
    test_samples["is_safe"] = y_test.values
    test_samples.to_csv(os.path.join(MODELS_DIR, "test_samples.csv"), index=False)

    metadata_out = {
        "preprocessing": prep_summary,
        "feature_metadata": FEATURE_METADATA,
        "experiments": results,
        "best_model_id": best_id,
    }
    with open(os.path.join(MODELS_DIR, "experiment_results.json"), "w", encoding="utf-8") as f:
        json.dump(metadata_out, f, indent=2)

    # Plot 3: Training History for Best Model
    best_hist = histories[best_id]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(best_hist["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(best_hist["val_loss"], label="Validation Loss", linewidth=2)
    axes[0].set_title(f"Kurva Loss ({best_id})", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary Crossentropy Loss")
    axes[0].legend()

    axes[1].plot(best_hist["accuracy"], label="Train Accuracy", linewidth=2)
    axes[1].plot(best_hist["val_accuracy"], label="Validation Accuracy", linewidth=2)
    axes[1].set_title(f"Kurva Akurasi ({best_id})", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "training_history.png"), dpi=150)
    plt.close()

    # Plot 4: Confusion Matrices (2x2 grid)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, res in zip(axes.ravel(), results):
        cm = cms[res["id"]]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Tidak Aman (0)", "Aman (1)"],
            yticklabels=["Tidak Aman (0)", "Aman (1)"],
            ax=ax,
        )
        ax.set_title(f"{res['id']} ({res['hidden_layers']})\nAcc={res['accuracy']:.4f} | F1={res['f1_score']:.4f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()

    # Plot 5: ROC Curves
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for exp_id, (fpr, tpr, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{exp_id} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Baseline")
    ax.set_title("Perbandingan Kurva ROC pada Data Uji", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "roc_curves.png"), dpi=150)
    plt.close()

    # Plot 6: Metric comparison bar chart
    df_res = pd.DataFrame(results)
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ax = df_res.set_index("id")[metrics_to_plot].plot(kind="bar", figsize=(10, 5), rot=0)
    ax.set_title("Perbandingan Kinerja Eksperimen Model BPNN", fontsize=13, fontweight="bold")
    ax.set_ylabel("Skor")
    ax.set_ylim(0.55, 1.03)
    ax.legend(["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"], loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    print("Best model:", best_id)
    print(pd.DataFrame(results)[["id", "hidden_layers", "learning_rate", "epochs_run", "batch_size", "accuracy", "precision", "recall", "f1_score", "roc_auc"]].to_string(index=False))


if __name__ == "__main__":
    main()
