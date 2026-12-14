"""Streamlit application for ECG Heartbeat Classification."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import time
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.ecg_schema import (
    SIGNAL_COLS,
    SIGNAL_LEN,
    ValidationError,
    parse_manual_signal,
    validate_heartbeat_df,
)
from src.model_adapter import BaseHeartbeatModel, load_model
from src.ui_theme import (
    inject_theme,
    render_animated_classification_card,
    render_batch_kpis_and_analytics,
    render_meta_pills,
    render_navbar,
    render_stat_grid,
    render_system_cards,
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
    fig, ax = plt.subplots(figsize=(8.6, 3.65), facecolor="#071436")
    ax.set_facecolor("#071436")

    x = np.arange(SIGNAL_LEN)
    ax.plot(x, signal, color="#6be4ff", linewidth=1.9, alpha=0.98, label="ECG Signal")
    ax.fill_between(x, signal, np.min(signal), color="#2563eb", alpha=0.14)
    ax.axhline(0.0, color="#4767a8", linestyle="--", linewidth=0.85, alpha=0.7)

    max_idx = int(np.argmax(signal))
    min_idx = int(np.argmin(signal))
    ax.scatter(
        [max_idx],
        [signal[max_idx]],
        color="#ffd65a",
        edgecolors="#2b1d00",
        linewidths=0.9,
        zorder=4,
        s=58,
        label=f"Max ({signal[max_idx]:.2f})",
    )
    ax.scatter(
        [min_idx],
        [signal[min_idx]],
        color="#ff5c7c",
        edgecolors="#2b0912",
        linewidths=0.9,
        zorder=4,
        s=58,
        label=f"Min ({signal[min_idx]:.2f})",
    )

    ax.set_title(
        f"AMPLITUDE · 216-POINT SIGNAL  ({title})",
        fontsize=9.5,
        fontweight="bold",
        color="#aec6e7",
        loc="left",
        pad=10,
    )
    ax.set_xlabel("Sample Index (0 - 215)", color="#aec6e7", fontsize=8.5)
    ax.set_ylabel("Amplitude", color="#aec6e7", fontsize=8.5)
    ax.tick_params(colors="#aec6e7", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#203d77")
    ax.grid(True, color="#1a3673", linestyle="-", linewidth=0.65, alpha=0.6)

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
        if n_rows == 1:
            selected_idx = 0
        else:
            current_idx = int(st.session_state.get("selected_beat_idx", 0))
            if current_idx >= n_rows or current_idx < 0:
                st.session_state["selected_beat_idx"] = 0

            labels = []
            for idx in range(n_rows):
                if not metadata.empty:
                    rec = metadata.iloc[idx].get("Record", "-")
                    lead = metadata.iloc[idx].get("Lead", "-")
                    cls = metadata.iloc[idx].get("Class", "-")
                    labels.append(f"BEAT {idx:03d} · Record {rec} · Lead {lead} · Class {cls}")
                else:
                    labels.append(f"BEAT {idx:03d}")

            sel_col, next_col, rand_col = st.columns([1.75, 0.95, 1.25], gap="small")
            with next_col:
                st.markdown('<div style="height:1.68rem;"></div>', unsafe_allow_html=True)
                if st.button("→ Next Beat", width="stretch"):
                    st.session_state["selected_beat_idx"] = (
                        int(st.session_state.get("selected_beat_idx", 0)) + 1
                    ) % n_rows
            with rand_col:
                st.markdown('<div style="height:1.68rem;"></div>', unsafe_allow_html=True)
                if st.button("✦ Random Sample", type="primary", width="stretch"):
                    rng = np.random.default_rng()
                    cur = int(st.session_state.get("selected_beat_idx", 0))
                    choices = [i for i in range(n_rows) if i != cur]
                    st.session_state["selected_beat_idx"] = int(rng.choice(choices))
            with sel_col:
                selected_idx = st.selectbox(
                    "Pilih sampel heartbeat:",
                    options=list(range(n_rows)),
                    key="selected_beat_idx",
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

        fig = plot_ecg_waveform(beat, title=f"BEAT {selected_idx:03d}")
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

        render_stat_grid(
            float(np.min(beat)),
            float(np.max(beat)),
            float(np.mean(beat)),
            float(np.std(beat)),
        )

    with right_col:
        t0 = time.perf_counter()
        pred = model.predict_batch(beat.reshape(1, SIGNAL_LEN))[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        anim_key = f"{selected_idx}-{pred.predicted_class}-{int(pred.confidence * 10000)}"
        render_animated_classification_card(
            pred,
            ground_truth=gt_class,
            latency_ms=latency_ms,
            anim_key=anim_key,
        )


def render_batch_tab(
    signals: np.ndarray,
    metadata: pd.DataFrame,
    model: BaseHeartbeatModel,
) -> None:
    top_left, top_right = st.columns([1.6, 1.0], gap="medium")
    with top_left:
        st.markdown(
            '<div style="font-size:1.55rem;font-weight:800;color:#183b54;line-height:1.15;">Batch inference</div>'
            '<div style="font-size:0.84rem;font-weight:600;color:#56738d;margin-top:4px;">'
            "Run ECGPulse across a labeled dataset and inspect class balance."
            "</div>",
            unsafe_allow_html=True,
        )

    total_rows = signals.shape[0]
    with top_right:
        c_lim, c_btn = st.columns([1.15, 1.0], gap="small")
        with c_lim:
            if total_rows == 1:
                max_rows = 1
                st.caption("1 baris aktif")
            else:
                max_rows = st.slider(
                    "Row limit:",
                    min_value=1,
                    max_value=total_rows,
                    value=min(total_rows, 200),
                )
        with c_btn:
            st.markdown('<div style="height:1.45rem;"></div>', unsafe_allow_html=True)
            run_clicked = st.button("▶ Run Batch Prediction", type="primary", width="stretch")

    if run_clicked:
        t0 = time.perf_counter()
        subset_signals = signals[:max_rows]
        subset_meta = metadata.iloc[:max_rows].reset_index(drop=True)
        preds = model.predict_batch(subset_signals)
        elapsed_s = time.perf_counter() - t0

        out_df = subset_meta.copy() if not subset_meta.empty else pd.DataFrame(index=range(max_rows))
        out_df["Predicted_Class"] = [p.predicted_class for p in preds]
        out_df["Confidence"] = [round(p.confidence, 4) for p in preds]

        acc: Optional[float] = None
        if "Class" in out_df.columns:
            acc = float((out_df["Class"].astype(str) == out_df["Predicted_Class"]).mean())
        avg_conf = float(out_df["Confidence"].mean()) if len(out_df) else 0.0

        st.session_state["batch_result"] = {
            "out_df": out_df,
            "elapsed_s": elapsed_s,
            "acc": acc,
            "avg_conf": avg_conf,
        }

    batch_state = st.session_state.get("batch_result")
    if batch_state is not None:
        out_df = batch_state["out_df"]
        if batch_state["acc"] is not None:
            st.info(f"Ground-truth agreement ({len(out_df)} samples): **{batch_state['acc']:.2%}**")
        render_batch_kpis_and_analytics(
            out_df=out_df,
            elapsed_s=batch_state["elapsed_s"],
            acc=batch_state["acc"],
            avg_conf=batch_state["avg_conf"],
        )
        with st.expander("Lihat Tabel Lengkap Hasil Prediksi"):
            st.dataframe(out_df, width="stretch")

        csv_out = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "↓ Download CSV",
            data=csv_out,
            file_name="ecg_predictions.csv",
            mime="text/csv",
        )
    else:
        st.info("Klik **▶ Run Batch Prediction** di kanan atas untuk menjalankan prediksi batch.")


def load_active_dataset() -> Optional[Tuple[np.ndarray, pd.DataFrame]]:
    col_mode, col_extra = st.columns([1.25, 1.25], gap="medium")
    with col_mode:
        input_mode = st.radio(
            "Sumber Data Input:",
            options=[
                "Sample Dataset",
                "Upload CSV",
                "Manual 216-Point Input",
            ],
            horizontal=True,
        )

    if input_mode == "Sample Dataset":
        if not SAMPLE_DATA_PATH.exists():
            st.error(f"File sample tidak ditemukan di `{SAMPLE_DATA_PATH}`.")
            return None
        df = load_sample_csv(str(SAMPLE_DATA_PATH))
        with col_extra:
            if "Class" in df.columns:
                classes = sorted(df["Class"].dropna().unique().tolist())
                selected_classes = st.multiselect(
                    "Filter AAMI Class:",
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
        height=110,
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
        render_system_cards()


if __name__ == "__main__":
    main()
