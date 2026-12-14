"""Streamlit application for ECG Heartbeat Classification."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.ecg_schema import (
    CLASS_ORDER,
    DATASET_LIMITATIONS,
    SIGNAL_COLS,
    SIGNAL_LEN,
    ValidationError,
    parse_manual_signal,
    validate_heartbeat_df,
)
from src.model_adapter import BaseHeartbeatModel, load_model
from src.ui_theme import (
    inject_theme,
    render_diagnosis_card,
    render_meta_pills,
    render_navbar,
    render_stat_grid,
)

SAMPLE_DATA_PATH = Path(__file__).parent / "data" / "sample_test.csv"


@st.cache_resource
def get_model() -> BaseHeartbeatModel:
    return load_model()


@st.cache_data
def load_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(file_bytes))


@st.cache_data
def load_sample_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def plot_ecg_waveform(signal: np.ndarray, title: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.6, 3.6), facecolor="#0a173b")
    ax.set_facecolor("#071436")

    x = np.arange(SIGNAL_LEN)
    ax.plot(x, signal, color="#6be4ff", linewidth=1.8, alpha=0.95, label="ECG Signal")
    ax.fill_between(x, signal, 0.0, color="#2563eb", alpha=0.14)
    ax.axhline(0.0, color="#4767a8", linestyle="--", linewidth=0.9, alpha=0.75)

    max_idx = int(np.argmax(signal))
    min_idx = int(np.argmin(signal))
    ax.scatter(
        [max_idx],
        [signal[max_idx]],
        color="#ffd65a",
        edgecolors="#2b1d00",
        linewidths=0.8,
        zorder=4,
        s=50,
        label=f"Max ({signal[max_idx]:.2f})",
    )
    ax.scatter(
        [min_idx],
        [signal[min_idx]],
        color="#ff5c7c",
        edgecolors="#2b0912",
        linewidths=0.8,
        zorder=4,
        s=50,
        label=f"Min ({signal[min_idx]:.2f})",
    )

    ax.set_title(title, fontsize=11, fontweight="bold", color="#f3f7ff", pad=10)
    ax.set_xlabel("Sample Index (0 - 215)", color="#aec6e7", fontsize=9)
    ax.set_ylabel("Amplitude", color="#aec6e7", fontsize=9)
    ax.tick_params(colors="#aec6e7", labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_color("#23438a")
    ax.grid(True, color="#1a3673", linestyle="-", linewidth=0.6, alpha=0.7)

    legend = ax.legend(loc="upper right", fontsize=8, frameon=True)
    legend.get_frame().set_facecolor("#051330")
    legend.get_frame().set_edgecolor("#2d58b8")
    for text in legend.get_texts():
        text.set_color("#e6f2ff")

    fig.tight_layout()
    return fig


def render_single_inspector(
    signals: np.ndarray,
    metadata: pd.DataFrame,
    model: BaseHeartbeatModel,
) -> None:
    n_rows = signals.shape[0]
    left_col, right_col = st.columns([1.35, 1.0], gap="large")

    with left_col:
        st.markdown(
            '<div class="ecg-eyebrow">Waveform Monitor</div>'
            '<div class="ecg-card-title">Inspeksi Gelombang Detak Jantung</div>',
            unsafe_allow_html=True,
        )

        if n_rows == 1:
            selected_idx = 0
        else:
            labels = []
            for idx in range(n_rows):
                if not metadata.empty:
                    rec = metadata.iloc[idx].get("Record", "-")
                    lead = metadata.iloc[idx].get("Lead", "-")
                    cls = metadata.iloc[idx].get("Class", "-")
                    labels.append(f"Row {idx} · Record {rec} · Lead {lead} · Class {cls}")
                else:
                    labels.append(f"Row {idx}")

            selected_idx = st.selectbox(
                "Pilih sampel heartbeat:",
                options=list(range(n_rows)),
                format_func=lambda i: labels[i],
            )

        beat = signals[selected_idx]
        gt_class: Optional[str] = None

        if not metadata.empty:
            meta_row = metadata.iloc[selected_idx]
            raw_gt = meta_row.get("Class")
            if raw_gt is not None and pd.notna(raw_gt):
                gt_class = str(raw_gt)
            render_meta_pills(meta_row.to_dict())

        fig = plot_ecg_waveform(beat, title=f"ECG Waveform — Sample #{selected_idx}")
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        render_stat_grid(
            float(np.min(beat)),
            float(np.max(beat)),
            float(np.mean(beat)),
            float(np.std(beat)),
        )

    with right_col:
        pred = model.predict_batch(beat.reshape(1, SIGNAL_LEN))[0]
        render_diagnosis_card(pred, ground_truth=gt_class)


def render_batch_tab(
    signals: np.ndarray,
    metadata: pd.DataFrame,
    model: BaseHeartbeatModel,
) -> None:
    st.markdown(
        '<div class="ecg-card">'
        '<div class="ecg-eyebrow">Batch Processing</div>'
        '<div class="ecg-card-title">Prediksi Massal &amp; Export Hasil CSV</div>'
        "</div>",
        unsafe_allow_html=True,
    )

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
            st.info(f"Kecocokan dengan kolom `Class` pada {max_rows} sampel: **{acc:.2%}**")

        dist = out_df["Predicted_Class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
        st.bar_chart(dist, height=200, color="#ffd65a")
        st.dataframe(out_df, width="stretch")

        csv_out = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Hasil Prediksi (CSV)",
            data=csv_out,
            file_name="ecg_predictions.csv",
            mime="text/csv",
        )


def render_system_tab() -> None:
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            '\n'.join(
                [
                    '<div class="ecg-royal-card">',
                    '<div class="ecg-eyebrow">Arsitektur Sistem</div>',
                    '<div class="ecg-card-title">Alur &amp; Kontrak Integrasi Model</div>',
                    '<div class="lim-card"><span class="lim-num">1</span><strong>Input Layer</strong>: Validasi 216 titik sinyal (<code>Signal_000</code>–<code>Signal_215</code>) lewat <code>src/ecg_schema.py</code>.</div>',
                    '<div class="lim-card"><span class="lim-num">2</span><strong>Model Adapter</strong>: Semua inferensi dipanggil seragam melalui <code>BaseHeartbeatModel.predict_batch()</code> di <code>src/model_adapter.py</code>.</div>',
                    '<div class="lim-card"><span class="lim-num">3</span><strong>Integrasi Model</strong>: Ganti isi <code>load_model()</code> dengan file model terlatih (<code>.pt</code>, <code>.keras</code>, <code>.onnx</code>, atau <code>.joblib</code>) beserta scaler jika digunakan.</div>',
                    '</div>',
                ]
            ),
            unsafe_allow_html=True,
        )
    with col_b:
        lim_items = "".join(
            f'<div class="lim-card"><span class="lim-num">{i}</span>{note}</div>'
            for i, note in enumerate(DATASET_LIMITATIONS, start=1)
        )
        st.markdown(
            '\n'.join(
                [
                    '<div class="ecg-card">',
                    '<div class="ecg-eyebrow">Dataset Notes</div>',
                    '<div class="ecg-card-title">Catatan Limitasi Dataset</div>',
                    lim_items,
                    '</div>',
                ]
            ),
            unsafe_allow_html=True,
        )


def load_active_dataset() -> Optional[Tuple[np.ndarray, pd.DataFrame]]:
    col_mode, col_extra = st.columns([1.2, 1.3], gap="medium")
    with col_mode:
        input_mode = st.radio(
            "Sumber Data Input:",
            options=[
                "Sample Dataset (sample_test.csv)",
                "Upload CSV",
                "Input Manual (216 titik)",
            ],
            horizontal=True,
        )

    if input_mode == "Sample Dataset (sample_test.csv)":
        if not SAMPLE_DATA_PATH.exists():
            st.error(f"File sample tidak ditemukan di `{SAMPLE_DATA_PATH}`.")
            return None
        df = load_sample_csv(str(SAMPLE_DATA_PATH))
        with col_extra:
            if "Class" in df.columns:
                classes = sorted(df["Class"].dropna().unique().tolist())
                selected_classes = st.multiselect(
                    "Filter Kelas AAMI:",
                    options=classes,
                    default=classes,
                )
                if selected_classes:
                    df = df[df["Class"].isin(selected_classes)].reset_index(drop=True)
        return validate_heartbeat_df(df)

    if input_mode == "Upload CSV":
        with col_extra:
            uploaded = st.file_uploader(
                "Upload CSV heartbeat (216 kolom Signal_000..Signal_215):",
                type=["csv"],
            )
        if uploaded is None:
            st.info("Upload file CSV dengan kolom `Signal_000`–`Signal_215` untuk mulai inspeksi.")
            return None
        df = load_csv_bytes(uploaded.getvalue())
        return validate_heartbeat_df(df)

    default_example = ""
    if SAMPLE_DATA_PATH.exists():
        first_row = load_sample_csv(str(SAMPLE_DATA_PATH)).iloc[0][SIGNAL_COLS].to_numpy()
        default_example = ", ".join(f"{v:.4f}" for v in first_row)

    raw_text = st.text_area(
        "Tempel 216 nilai angka dipisahkan koma atau spasi:",
        value=default_example,
        height=120,
    )
    signals = parse_manual_signal(raw_text)
    return signals, pd.DataFrame()


def main() -> None:
    st.set_page_config(
        page_title="ECGPulse — Heartbeat Classifier",
        page_icon="🫀",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_theme()

    model = get_model()
    nav_slot = st.empty()

    try:
        loaded = load_active_dataset()
    except ValidationError as err:
        with nav_slot:
            render_navbar(model.name, model.is_mock, 0)
        st.error(f"Validasi input gagal: {err}")
        return

    n_rows = loaded[0].shape[0] if loaded is not None else 0
    with nav_slot:
        render_navbar(model.name, model.is_mock, n_rows)

    if model.is_mock:
        st.caption(
            "Catatan: Saat ini berjalan dengan Mock Placeholder. Hasil prediksi masih simulasi sampai model terlatih diintegrasikan di `src/model_adapter.py`."
        )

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
        render_system_tab()


if __name__ == "__main__":
    main()
