"""Streamlit application for ECG Heartbeat Classification."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.ecg_schema import (
    AAMI_CLASSES,
    CLASS_ORDER,
    DATASET_LIMITATIONS,
    SIGNAL_COLS,
    SIGNAL_LEN,
    ValidationError,
    parse_manual_signal,
    validate_heartbeat_df,
)
from src.model_adapter import BaseHeartbeatModel, PredictionResult, load_model

SAMPLE_DATA_PATH = Path(__file__).parent / "data" / "sample_test.csv"


@st.cache_resource
def get_model() -> BaseHeartbeatModel:
    return load_model()


@st.cache_data
def load_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO

    return pd.read_csv(BytesIO(file_bytes))


@st.cache_data
def load_sample_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def plot_ecg_waveform(signal: np.ndarray, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(SIGNAL_LEN)
    ax.plot(x, signal, color="#0f766e", linewidth=1.6, label="ECG Signal")
    ax.axhline(0.0, color="#94a3b8", linestyle="--", linewidth=0.9)

    max_idx = int(np.argmax(signal))
    min_idx = int(np.argmin(signal))
    ax.scatter([max_idx], [signal[max_idx]], color="#dc2626", zorder=4, s=35, label=f"Max ({signal[max_idx]:.2f})")
    ax.scatter([min_idx], [signal[min_idx]], color="#2563eb", zorder=4, s=35, label=f"Min ({signal[min_idx]:.2f})")

    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Sample Index (0 - 215)")
    ax.set_ylabel("Amplitude (Preprocessed)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def render_prediction_card(
    pred: PredictionResult,
    ground_truth: Optional[str] = None,
) -> None:
    cls_desc = AAMI_CLASSES.get(pred.predicted_class, "Unknown")
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Class", f"{pred.predicted_class}", delta=cls_desc)
    col2.metric("Confidence", f"{pred.confidence * 100:.1f}%")
    if ground_truth is not None and pd.notna(ground_truth):
        gt_str = str(ground_truth)
        match_label = "Cocok" if gt_str == pred.predicted_class else "Berbeda"
        col3.metric("Ground Truth (CSV)", gt_str, delta=match_label)
    else:
        col3.metric("Ground Truth", "N/A")

    prob_df = pd.DataFrame(
        {
            "Class": CLASS_ORDER,
            "Deskripsi": [AAMI_CLASSES[c] for c in CLASS_ORDER],
            "Probability": [pred.probabilities[c] for c in CLASS_ORDER],
        }
    ).set_index("Class")
    st.bar_chart(prob_df["Probability"], height=200)
    st.dataframe(
        prob_df.style.format({"Probability": "{:.2%}"}),
        width="stretch",
    )


def render_single_inspector(
    signals: np.ndarray,
    metadata: pd.DataFrame,
    model: BaseHeartbeatModel,
) -> None:
    st.subheader("Single Heartbeat Inspector")

    n_rows = signals.shape[0]
    if n_rows == 1:
        selected_idx = 0
    else:
        labels = []
        for idx in range(n_rows):
            if not metadata.empty:
                rec = metadata.iloc[idx].get("Record", "-")
                lead = metadata.iloc[idx].get("Lead", "-")
                cls = metadata.iloc[idx].get("Class", "-")
                labels.append(f"Row {idx} | Record {rec} | Lead {lead} | Class {cls}")
            else:
                labels.append(f"Row {idx}")

        selected_idx = st.selectbox(
            "Pilih sampel heartbeat:",
            options=list(range(n_rows)),
            format_func=lambda i: labels[i],
        )

    beat = signals[selected_idx]
    pred = model.predict_batch(beat.reshape(1, SIGNAL_LEN))[0]

    gt_class = None
    if not metadata.empty:
        meta_row = metadata.iloc[selected_idx]
        gt_class = meta_row.get("Class")
        meta_cols = st.columns(max(len(meta_row), 1))
        for c, (key, val) in zip(meta_cols, meta_row.items()):
            c.caption(f"**{key}**: `{val}`")

    fig = plot_ecg_waveform(beat, title=f"ECG Waveform - Sample #{selected_idx}")
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)

    stat_cols = st.columns(4)
    stat_cols[0].metric("Min", f"{np.min(beat):.3f}")
    stat_cols[1].metric("Max", f"{np.max(beat):.3f}")
    stat_cols[2].metric("Mean", f"{np.mean(beat):.3f}")
    stat_cols[3].metric("Std Dev", f"{np.std(beat):.3f}")

    st.divider()
    render_prediction_card(pred, ground_truth=gt_class)


def render_batch_tab(
    signals: np.ndarray,
    metadata: pd.DataFrame,
    model: BaseHeartbeatModel,
) -> None:
    st.subheader("Batch Inference & Export")
    total_rows = signals.shape[0]
    if total_rows == 1:
        max_rows = 1
        st.caption("Dataset aktif berisi 1 baris heartbeat.")
    else:
        max_rows = st.slider(
            "Jumlah baris untuk batch inference:",
            min_value=1,
            max_value=total_rows,
            value=min(total_rows, 200),
        )

    if st.button("Jalankan Batch Prediction", type="primary"):
        subset_signals = signals[:max_rows]
        subset_meta = metadata.iloc[:max_rows].reset_index(drop=True)
        preds = model.predict_batch(subset_signals)

        out_df = subset_meta.copy() if not subset_meta.empty else pd.DataFrame(index=range(max_rows))
        out_df["Predicted_Class"] = [p.predicted_class for p in preds]
        out_df["Confidence"] = [round(p.confidence, 4) for p in preds]

        if "Class" in out_df.columns:
            acc = (out_df["Class"].astype(str) == out_df["Predicted_Class"]).mean()
            st.info(f"Agreement terhadap kolom `Class` pada {max_rows} sampel: **{acc:.2%}**")

        st.write("**Distribusi Prediksi:**")
        dist = out_df["Predicted_Class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        st.bar_chart(dist, height=180)
        st.dataframe(out_df, width="stretch")

        csv_out = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Hasil Prediksi (CSV)",
            data=csv_out,
            file_name="ecg_predictions.csv",
            mime="text/csv",
        )


def load_active_dataset(mode: str) -> Optional[Tuple[np.ndarray, pd.DataFrame]]:
    if mode == "Sample Dataset (sample_test.csv)":
        if not SAMPLE_DATA_PATH.exists():
            st.error(f"File sample tidak ditemukan di `{SAMPLE_DATA_PATH}`.")
            return None
        df = load_sample_csv(str(SAMPLE_DATA_PATH))
        if "Class" in df.columns:
            selected_classes = st.sidebar.multiselect(
                "Filter Class (opsional):",
                options=sorted(df["Class"].dropna().unique().tolist()),
                default=sorted(df["Class"].dropna().unique().tolist()),
            )
            if selected_classes:
                df = df[df["Class"].isin(selected_classes)].reset_index(drop=True)
        return validate_heartbeat_df(df)

    if mode == "Upload CSV":
        uploaded = st.sidebar.file_uploader(
            "Upload CSV heartbeat (216 kolom Signal_000..Signal_215):",
            type=["csv"],
        )
        if uploaded is None:
            st.info("Silakan upload file CSV (mis. subset `test.csv`) di sidebar sebelah kiri.")
            return None
        df = load_csv_bytes(uploaded.getvalue())
        return validate_heartbeat_df(df)

    st.subheader("Input Manual 216 Titik Sinyal")
    default_example = ""
    if SAMPLE_DATA_PATH.exists():
        first_row = load_sample_csv(str(SAMPLE_DATA_PATH)).iloc[0][SIGNAL_COLS].to_numpy()
        default_example = ", ".join(f"{v:.4f}" for v in first_row)

    raw_text = st.text_area(
        "Tempel 216 nilai angka dipisahkan koma atau spasi:",
        value=default_example,
        height=140,
    )
    signals = parse_manual_signal(raw_text)
    return signals, pd.DataFrame()


def main() -> None:
    st.set_page_config(
        page_title="ECG Heartbeat Classifier",
        page_icon="🫀",
        layout="wide",
    )

    model = get_model()

    st.title("ECG Heartbeat Classification App")
    st.caption("Klasifikasi Sinyal ECG 5 Kelas AAMI (216-sample Preprocessed Beat)")

    if model.is_mock:
        st.warning(
            f"Mode aktif: **{model.name}**. Hasil prediksi masih placeholder sampai model "
            "terlatih diintegrasikan di `src/model_adapter.py`."
        )
    else:
        st.success(f"Model aktif: **{model.name}**")

    with st.sidebar:
        st.header("Konfigurasi Input")
        input_mode = st.radio(
            "Sumber Data:",
            options=[
                "Sample Dataset (sample_test.csv)",
                "Upload CSV",
                "Input Manual (216 titik)",
            ],
        )
        st.divider()
        st.markdown("**Kontrak Input Model**")
        st.code(f"Shape: (N, {SIGNAL_LEN})\nKelas: {', '.join(CLASS_ORDER)}", language="text")

    try:
        loaded = load_active_dataset(input_mode)
    except ValidationError as err:
        st.error(f"Validasi input gagal: {err}")
        return

    if loaded is None:
        return

    signals, metadata = loaded

    tab1, tab2, tab3 = st.tabs(
        ["Single Beat Inspector", "Batch Inference", "System & Limitations"]
    )
    with tab1:
        render_single_inspector(signals, metadata, model)
    with tab2:
        render_batch_tab(signals, metadata, model)
    with tab3:
        st.subheader("Arsitektur & Kontrak Integrasi Model")
        st.markdown(
            """
            1. **Input Layer**: Validasi skema CSV (`Signal_000`–`Signal_215`) atau input manual 216 titik via `src/ecg_schema.py`.
            2. **Model Adapter**: Semua inferensi melewati `BaseHeartbeatModel.predict_batch(signals)` di `src/model_adapter.py`.
            3. **Integrasi Model Terlatih**: Ganti isi `load_model()` dengan loader model asli (`.pt`, `.keras`, `.onnx`, atau `.joblib`) beserta scaler tambahan jika ada.
            """
        )
        st.subheader("Catatan Limitasi Dataset (dari requirements.txt)")
        for idx, note in enumerate(DATASET_LIMITATIONS, start=1):
            st.markdown(f"{idx}. {note}")


if __name__ == "__main__":
    main()
