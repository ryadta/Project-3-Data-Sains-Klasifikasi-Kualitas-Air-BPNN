import json
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(
    page_title="Klasifikasi Kualitas Air - BPNN",
    page_icon="💧",
    layout="wide",
)

MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"


@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model(os.path.join(MODELS_DIR, "best_bpnn_model.keras"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    with open(os.path.join(MODELS_DIR, "experiment_results.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    test_samples = pd.read_csv(os.path.join(MODELS_DIR, "test_samples.csv"))
    return model, scaler, meta, test_samples


model, scaler, meta, test_samples = load_artifacts()
feature_meta = meta["feature_metadata"]
features = meta["preprocessing"]["features"]
experiments = meta["experiments"]
best_id = meta["best_model_id"]
best_exp = next(e for e in experiments if e["id"] == best_id)

st.title("💧 Aplikasi Klasifikasi Kelayakan Kualitas Air (BPNN)")
st.markdown(
    "Aplikasi ini mengklasifikasikan apakah sampel air **Aman (`is_safe = 1`)** atau **Tidak Aman (`is_safe = 0`)** "
    "menggunakan model **Backpropagation Neural Network (BPNN)** terbaik dari hasil eksperimen pada dataset "
    "`mssmartypants/water-quality`."
)

# Sidebar ringkasan model
with st.sidebar:
    st.header("ℹ️ Informasi Model Aktif")
    st.success(f"**Model Terbaik:** {best_exp['id']}")
    st.markdown(
        f"""
        - **Metode:** Backpropagation Neural Network (MLP)
        - **Arsitektur:** `{best_exp['architecture']}`
        - **Aktivasi Hidden:** `ReLU`
        - **Aktivasi Output:** `Sigmoid`
        - **Optimizer:** `Adam (lr={best_exp['learning_rate']})`
        - **Batch Size:** `{best_exp['batch_size']}`
        - **Epoch Berjalan:** `{best_exp['epochs_run']} / {best_exp['max_epochs']}`
        """
    )
    col_m1, col_m2 = st.columns(2)
    col_m1.metric("Accuracy", f"{best_exp['accuracy']*100:.2f}%")
    col_m2.metric("Precision", f"{best_exp['precision']*100:.2f}%")
    col_m3, col_m4 = st.columns(2)
    col_m3.metric("F1-Score", f"{best_exp['f1_score']*100:.2f}%")
    col_m4.metric("ROC-AUC", f"{best_exp['roc_auc']:.4f}")

tab_pred, tab_batch, tab_eval, tab_ref = st.tabs(
    [
        "🔍 Klasifikasi Tunggal",
        "📂 Klasifikasi Batch (CSV)",
        "📊 Evaluasi & Eksperimen Model",
        "📚 Referensi Fitur (20 Parameter)",
    ]
)

# ---------------- TAB 1: SINGLE PREDICTION ----------------
with tab_pred:
    st.subheader("Input Parameter Kualitas Air")

    # Precompute prediction probs on test samples for reliable demo presets
    if "safe_demo_pool" not in st.session_state:
        probs_all = model.predict(scaler.transform(test_samples[features]), verbose=0).ravel()
        safe_mask = (test_samples["is_safe"] == 1) & (probs_all >= 0.85)
        unsafe_mask = (test_samples["is_safe"] == 0) & (probs_all <= 0.15)
        st.session_state.safe_demo_pool = test_samples[safe_mask] if safe_mask.any() else test_samples[test_samples["is_safe"] == 1]
        st.session_state.unsafe_demo_pool = test_samples[unsafe_mask] if unsafe_mask.any() else test_samples[test_samples["is_safe"] == 0]

    # Preset buttons - bind directly to widget keys for reliable updates
    if f"input_{features[0]}" not in st.session_state:
        safe_row = st.session_state.safe_demo_pool.iloc[0]
        for f in features:
            st.session_state[f"input_{f}"] = float(safe_row[f])

    c_btn1, c_btn2, c_btn3 = st.columns(3)
    if c_btn1.button("✅ Muat Contoh Air Aman (Data Uji)", width="stretch"):
        row = st.session_state.safe_demo_pool.sample(1).iloc[0]
        for f in features:
            st.session_state[f"input_{f}"] = float(row[f])
    if c_btn2.button("⚠️ Muat Contoh Air Tidak Aman (Data Uji)", width="stretch"):
        row = st.session_state.unsafe_demo_pool.sample(1).iloc[0]
        for f in features:
            st.session_state[f"input_{f}"] = float(row[f])
    if c_btn3.button("🔄 Reset ke Nilai Nol", width="stretch"):
        for f in features:
            st.session_state[f"input_{f}"] = 0.0

    with st.form("prediction_form"):
        cols = st.columns(4)
        user_inputs = {}
        for idx, feat in enumerate(features):
            finfo = feature_meta[feat]
            with cols[idx % 4]:
                user_inputs[feat] = st.number_input(
                    f"{finfo['label']} ({finfo['unit']})",
                    min_value=0.0,
                    step=0.001,
                    format="%.4f",
                    key=f"input_{feat}",
                    help=f"Ambang aman dataset: <= {finfo['threshold']} {finfo['unit']} | {finfo['ref']}",
                )
        submitted = st.form_submit_button("🚀 Jalankan Klasifikasi BPNN", type="primary", width="stretch")

    if submitted:
        input_df = pd.DataFrame([user_inputs])[features]
        input_scaled = scaler.transform(input_df)
        prob_safe = float(model.predict(input_scaled, verbose=0)[0][0])
        pred_class = 1 if prob_safe >= 0.5 else 0

        st.divider()
        res_col1, res_col2 = st.columns([1.2, 1])
        with res_col1:
            if pred_class == 1:
                st.success(f"### Hasil Klasifikasi: **AMAN DIKONSUMSI (`is_safe = 1`)**")
            else:
                st.error(f"### Hasil Klasifikasi: **TIDAK AMAN (`is_safe = 0`)**")
            st.write(f"**Probabilitas Aman (Kelas 1):** `{prob_safe * 100:.2f}%`")
            st.write(f"**Probabilitas Tidak Aman (Kelas 0):** `{(1 - prob_safe) * 100:.2f}%`")
            st.progress(min(max(prob_safe, 0.0), 1.0))

        with res_col2:
            exceeded = []
            for feat in features:
                thr = feature_meta[feat]["threshold"]
                val = user_inputs[feat]
                if val > thr:
                    exceeded.append(
                        {
                            "Parameter": feature_meta[feat]["label"],
                            "Nilai Input": val,
                            "Ambang Batas": thr,
                            "Satuan": feature_meta[feat]["unit"],
                        }
                    )
            if exceeded:
                st.warning(f"Ditemukan **{len(exceeded)} parameter** di atas ambang batas referensi:")
                st.dataframe(pd.DataFrame(exceeded), width="stretch", hide_index=True)
            else:
                st.info("Seluruh 20 parameter berada di bawah atau sama dengan ambang batas referensi dataset.")

# ---------------- TAB 2: BATCH PREDICTION ----------------
with tab_batch:
    st.subheader("Klasifikasi Data Sampel Secara Massal (Upload CSV)")
    st.markdown(
        "Unggah file CSV yang memiliki kolom 20 fitur kualitas air. "
        "Anda dapat menguji fitur ini dengan file contoh dari data uji."
    )
    sample_csv = test_samples.drop(columns=["is_safe"]).head(25).to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Unduh Contoh Template CSV (25 Sampel)",
        data=sample_csv,
        file_name="contoh_sampel_uji.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        missing_cols = [c for c in features if c not in df_up.columns]
        if missing_cols:
            st.error(f"Kolom berikut tidak ditemukan pada file CSV: {missing_cols}")
        else:
            df_clean = df_up[features].replace("#NUM!", np.nan).apply(pd.to_numeric, errors="coerce")
            valid_mask = ~df_clean.isna().any(axis=1)
            df_valid = df_clean[valid_mask].clip(lower=0.0)
            probs = model.predict(scaler.transform(df_valid), verbose=0).ravel()
            preds = (probs >= 0.5).astype(int)

            df_out = df_up.loc[valid_mask].copy()
            df_out["Probabilitas_Aman"] = np.round(probs, 4)
            df_out["Prediksi_is_safe"] = preds
            df_out["Status_Kelayakan"] = np.where(preds == 1, "Aman", "Tidak Aman")

            st.success(f"Berhasil memprediksi {len(df_out)} baris valid.")
            st.dataframe(df_out, width="stretch")
            st.download_button(
                "⬇️ Unduh Hasil Prediksi CSV",
                data=df_out.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_bpnn.csv",
                mime="text/csv",
            )

# ---------------- TAB 3: MODEL EVALUATION ----------------
with tab_eval:
    st.subheader("Perbandingan 4 Skenario Eksperimen BPNN")
    df_exp = pd.DataFrame(experiments)[
        [
            "id",
            "architecture",
            "learning_rate",
            "epochs_run",
            "batch_size",
            "class_weight",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
        ]
    ]
    df_exp.columns = [
        "Eksperimen",
        "Arsitektur",
        "Learning Rate",
        "Epoch Berjalan",
        "Batch Size",
        "Class Weight",
        "Accuracy",
        "Precision",
        "Recall",
        "F1-Score",
        "ROC-AUC",
    ]
    st.dataframe(df_exp, width="stretch", hide_index=True)

    st.divider()
    st.subheader("🧠 Gambaran Arsitektur Tiap Model BPNN")
    st.image(
        os.path.join(OUTPUTS_DIR, "bpnn_architectures.png"),
        caption="Diagram Arsitektur Neural Network Keempat Eksperimen BPNN",
        width="stretch",
    )
    arch_cols = st.columns(4)
    for col, exp in zip(arch_cols, experiments):
        with col:
            badge = " ⭐ (Terbaik)" if exp["id"] == best_id else ""
            st.markdown(f"**{exp['id']}{badge}**")
            st.caption(f"Arsitektur: `{exp['architecture']}`")
            st.markdown(
                f"""
                - **Input:** `20` neuron
                - **Hidden Layer:** `{exp['hidden_layers']}` (`ReLU`)
                - **Output:** `1` neuron (`Sigmoid`)
                - **LR / Batch:** `{exp['learning_rate']}` / `{exp['batch_size']}`
                - **Class Weight:** `{exp['class_weight']}`
                - **Accuracy / F1:** `{exp['accuracy']*100:.2f}%` / `{exp['f1_score']*100:.2f}%`
                """
            )

    selected_arch_id = st.selectbox(
        "Pilih model untuk melihat diagram arsitektur:",
        [e["id"] for e in experiments],
        index=[e["id"] for e in experiments].index(best_id),
    )
    sel_exp = next(e for e in experiments if e["id"] == selected_arch_id)
    hidden_nodes = [h.strip() for h in sel_exp["hidden_layers"].split("-")]

    dot_lines = [
        "digraph BPNN {",
        '  rankdir=LR;',
        '  node [shape=box, style="rounded,filled", fontname="Arial"];',
        '  input [label="Input Layer\\n20 Neuron\\n(20 Fitur Standar)", fillcolor="#E3F2FD", color="#1E88E5"];',
    ]
    prev_node = "input"
    for i, nodes in enumerate(hidden_nodes, start=1):
        node_id = f"h{i}"
        dot_lines.append(
            f'  {node_id} [label="Hidden Layer {i}\\n{nodes} Neuron\\n(Aktivasi: ReLU)", fillcolor="#FFF3E0", color="#FB8C00"];'
        )
        dot_lines.append(f"  {prev_node} -> {node_id};")
        prev_node = node_id
    dot_lines.append(
        '  output [label="Output Layer\\n1 Neuron\\n(Aktivasi: Sigmoid)\\nis_safe (0 / 1)", fillcolor="#E8F5E9", color="#43A047"];'
    )
    dot_lines.append(f"  {prev_node} -> output;")
    dot_lines.append("}")
    st.graphviz_chart("\n".join(dot_lines))

    st.divider()
    c1, c2 = st.columns(2)
    with c1:
        st.image(os.path.join(OUTPUTS_DIR, "training_history.png"), caption=f"Kurva Training & Validation ({best_id})")
        st.image(os.path.join(OUTPUTS_DIR, "roc_curves.png"), caption="Perbandingan Kurva ROC pada Data Uji")
    with c2:
        st.image(os.path.join(OUTPUTS_DIR, "confusion_matrices.png"), caption="Confusion Matrix Seluruh Eksperimen")
        st.image(os.path.join(OUTPUTS_DIR, "model_comparison.png"), caption="Perbandingan Metrik Evaluasi")

# ---------------- TAB 4: FEATURE REFERENCES ----------------
with tab_ref:
    st.subheader("Dokumentasi 20 Fitur Kualitas Air & Referensi Pendukung")
    ref_rows = []
    for i, feat in enumerate(features, start=1):
        info = feature_meta[feat]
        ref_rows.append(
            {
                "No": i,
                "Nama Kolom": feat,
                "Parameter": info["label"],
                "Satuan": info["unit"],
                "Ambang Aman Dataset": info["threshold"],
                "Referensi Ilmiah / Standar Resmi": info["ref"],
            }
        )
    st.dataframe(pd.DataFrame(ref_rows), width="stretch", hide_index=True)
