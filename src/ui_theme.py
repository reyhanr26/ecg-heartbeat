"""Tokodl-inspired Royal Navy & Gold UI theme helpers for Streamlit."""

from __future__ import annotations

import html
from typing import Dict, Optional

import streamlit as st

from src.ecg_schema import AAMI_CLASSES, CLASS_ORDER
from src.model_adapter import PredictionResult

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-base: #081230;
    --bg-header: #051330;
    --bg-card: #0e1e48;
    --bg-royal: #0b2f86;
    --bg-royal-dark: #072368;
    --border-cool: rgba(160, 190, 255, 0.24);
    --border-royal: #2d58b8;
    --gold: #ffd65a;
    --gold-shadow: #b38900;
    --blue: #2563eb;
    --blue-bright: #3b82f6;
    --blue-shadow: #1d4ed8;
    --emerald: #12b76a;
    --cyan: #6be4ff;
    --text-main: #f3f7ff;
    --text-muted: #aec6e7;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'Manrope', system-ui, -apple-system, sans-serif;
}

.stApp {
    background: radial-gradient(circle at 18% 0%, #102a6b 0%, #081230 48%, #050d24 100%);
    color: var(--text-main);
}

/* Tighten top spacing & hide default Streamlit chrome clutter */
header[data-testid="stHeader"] {
    background: rgba(5, 19, 48, 0.85);
    backdrop-filter: blur(8px);
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1220px;
}

/* Top Navbar / Hero Strip */
.ecg-navbar {
    background: rgba(5, 19, 48, 0.96);
    border: 1px solid var(--border-cool);
    border-radius: 16px;
    padding: 0.95rem 1.35rem;
    margin-bottom: 1rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.85rem;
}

.ecg-brand {
    display: flex;
    align-items: center;
    gap: 0.75rem;
}

.ecg-brand-icon {
    width: 40px;
    height: 40px;
    border-radius: 11px;
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    box-shadow: 0 3px 0 #143699;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1.05rem;
    color: #fff;
    letter-spacing: -0.02em;
}

.ecg-brand-title {
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 1.28rem;
    line-height: 1.15;
    color: #ffffff;
}

.ecg-brand-title span {
    color: var(--gold);
}

.ecg-brand-sub {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin-top: 2px;
}

.ecg-pill-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.5rem;
}

.ecg-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.35rem 0.78rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
    border: 1px solid var(--border-cool);
    background: rgba(255, 255, 255, 0.06);
    color: #e6f2ff;
}

.ecg-pill-live {
    background: rgba(18, 183, 106, 0.16);
    border-color: rgba(18, 183, 106, 0.45);
    color: #7ef2b6;
}

.ecg-pill-mock {
    background: rgba(255, 214, 90, 0.14);
    border-color: rgba(255, 214, 90, 0.45);
    color: var(--gold);
}

.ecg-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}

/* Segmented Pill Tabs */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 0.55rem;
    background: rgba(5, 19, 48, 0.85);
    padding: 0.45rem;
    border-radius: 14px;
    border: 1px solid var(--border-cool);
    margin-bottom: 1rem;
}

div[data-testid="stTabs"] button[role="tab"] {
    border-radius: 10px !important;
    padding: 0.5rem 1.1rem !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    color: var(--text-muted) !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    outline: none !important;
    box-shadow: none !important;
    transition: all 0.15s ease;
}

div[data-testid="stTabs"] button[role="tab"]:hover {
    color: #ffffff !important;
    background: rgba(255, 255, 255, 0.06) !important;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: var(--blue) !important;
    color: #ffffff !important;
    box-shadow: 0 3px 0 var(--blue-shadow) !important;
    border-color: rgba(147, 197, 253, 0.35) !important;
}

div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
    display: none;
}

/* Control Strip & Cards */
.ecg-card {
    background: linear-gradient(180deg, #0f214f 0%, #0a173b 100%);
    border: 1px solid var(--border-cool);
    border-radius: 16px;
    padding: 1.1rem 1.2rem;
    margin-bottom: 0.9rem;
}

.ecg-royal-card {
    background: linear-gradient(160deg, #0e379c 0%, #09266d 100%);
    border: 1.5px solid var(--border-royal);
    border-radius: 16px;
    padding: 1.15rem 1.25rem;
    margin-bottom: 0.9rem;
}

.ecg-eyebrow {
    font-size: 0.72rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--gold);
    margin-bottom: 0.35rem;
}

.ecg-card-title {
    font-family: 'Manrope', sans-serif;
    font-size: 1.12rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0.6rem;
}

/* Prediction Hero */
.pred-class-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    margin: 0.5rem 0 0.85rem 0;
}

.pred-badge-big {
    display: inline-flex;
    align-items: center;
    gap: 0.7rem;
}

.pred-letter {
    width: 52px;
    height: 52px;
    border-radius: 14px;
    background: var(--gold);
    color: #2b1d00;
    box-shadow: 0 3px 0 var(--gold-shadow);
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 1.55rem;
}

.pred-label-name {
    font-weight: 800;
    font-size: 1.05rem;
    color: #ffffff;
    line-height: 1.25;
}

.pred-label-sub {
    font-size: 0.8rem;
    color: #c6dcf6;
}

.pred-conf-pill {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    border-radius: 12px;
    padding: 0.45rem 0.8rem;
    text-align: right;
}

.pred-conf-val {
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 1.25rem;
    color: var(--gold);
    line-height: 1.1;
}

.pred-conf-lbl {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #dbeafe;
}

.gt-banner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 0.8rem;
    border-radius: 10px;
    font-size: 0.84rem;
    font-weight: 700;
    margin-bottom: 0.9rem;
}

.gt-match {
    background: rgba(18, 183, 106, 0.2);
    border: 1px solid rgba(18, 183, 106, 0.55);
    color: #86efac;
}

.gt-diff {
    background: rgba(255, 92, 124, 0.16);
    border: 1px solid rgba(255, 92, 124, 0.48);
    color: #fda4af;
}

.gt-na {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: #cbd5e1;
}

/* Probability Bars */
.prob-item {
    margin-bottom: 0.58rem;
}

.prob-item-head {
    display: flex;
    justify-content: space-between;
    font-size: 0.81rem;
    font-weight: 600;
    color: #e6f2ff;
    margin-bottom: 0.22rem;
}

.prob-track {
    width: 100%;
    height: 9px;
    background: rgba(5, 19, 48, 0.65);
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid rgba(255, 255, 255, 0.12);
}

.prob-fill {
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #3b82f6 0%, #6be4ff 100%);
}

.prob-fill-top {
    background: linear-gradient(90deg, #ffd23f 0%, #ffe680 100%);
}

/* Stat Grid */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.6rem;
    margin-top: 0.65rem;
}

.stat-box {
    background: rgba(5, 19, 48, 0.72);
    border: 1px solid var(--border-cool);
    border-radius: 12px;
    padding: 0.6rem 0.75rem;
}

.stat-box-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--text-muted);
}

.stat-box-val {
    font-family: 'Manrope', sans-serif;
    font-size: 1.05rem;
    font-weight: 800;
    color: #ffffff;
    margin-top: 2px;
}

/* Tactile Buttons (Tokodl style) */
.stButton > button[kind="primary"],
.stDownloadButton > button {
    background: var(--gold) !important;
    color: #2b1d00 !important;
    border: 1px solid #e6b800 !important;
    box-shadow: 0 3px 0 var(--gold-shadow) !important;
    border-radius: 10px !important;
    font-weight: 800 !important;
    padding: 0.5rem 1.1rem !important;
    transition: transform 0.1s ease !important;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button:hover {
    filter: brightness(1.04);
    transform: translateY(-1px);
}

.stButton > button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #ffffff !important;
    border: 1px solid var(--border-cool) !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
}

/* Inputs & Containers */
div[data-testid="stSelectbox"] > div > div,
div[data-testid="stMultiSelect"] > div > div,
div[data-testid="stTextArea"] textarea {
    background-color: #071436 !important;
    border: 1px solid var(--border-cool) !important;
    border-radius: 10px !important;
    color: #f3f7ff !important;
}

div[data-testid="stFileUploader"] section {
    background-color: #071436 !important;
    border: 1.5px dashed var(--border-royal) !important;
    border-radius: 12px !important;
}

/* Limitation List Cards */
.lim-card {
    background: rgba(5, 19, 48, 0.72);
    border: 1px solid var(--border-cool);
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.55rem;
    font-size: 0.88rem;
    color: #dbeafe;
}

.lim-num {
    display: inline-block;
    min-width: 22px;
    height: 22px;
    line-height: 22px;
    text-align: center;
    border-radius: 6px;
    background: var(--blue);
    color: #fff;
    font-weight: 800;
    font-size: 0.75rem;
    margin-right: 0.5rem;
}

@media (max-width: 768px) {
    .stat-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""


def _clean_html(raw: str) -> str:
    """Strip line indentation so Streamlit Markdown never treats HTML as code blocks."""
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def inject_theme() -> None:
    """Inject the custom Royal Navy & Gold stylesheet."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_navbar(model_name: str, is_mock: bool, n_rows: int) -> None:
    """Render the top header bar with live model & dataset status pills."""
    safe_model = html.escape(model_name)
    if is_mock:
        status_pill = (
            '<span class="ecg-pill ecg-pill-mock">'
            '<span class="ecg-dot" style="background:#ffd65a;"></span>'
            f"{safe_model}</span>"
        )
    else:
        status_pill = (
            '<span class="ecg-pill ecg-pill-live">'
            '<span class="ecg-dot" style="background:#12b76a;"></span>'
            f"{safe_model}</span>"
        )

    st.markdown(
        _clean_html(
            f"""
            <div class="ecg-navbar">
                <div class="ecg-brand">
                    <div class="ecg-brand-icon">ECG</div>
                    <div>
                        <div class="ecg-brand-title">ECG<span>Pulse</span></div>
                        <div class="ecg-brand-sub">Klasifikasi Detak Jantung 5 Kelas AAMI · 216-Sample Beat</div>
                    </div>
                </div>
                <div class="ecg-pill-row">
                    {status_pill}
                    <span class="ecg-pill">216 Titik Sinyal</span>
                    <span class="ecg-pill">{n_rows:,} Sampel Aktif</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_meta_pills(meta_dict: Dict[str, object]) -> None:
    """Render metadata fields (Record, Lead, Sample, Type, Class) as compact pills."""
    pills = []
    for key, val in meta_dict.items():
        safe_k = html.escape(str(key))
        safe_v = html.escape(str(val))
        pills.append(f'<span class="ecg-pill">{safe_k}: <strong>{safe_v}</strong></span>')
    st.markdown(
        f'<div class="ecg-pill-row" style="margin-bottom:0.7rem;">{"".join(pills)}</div>',
        unsafe_allow_html=True,
    )


def render_stat_grid(min_v: float, max_v: float, mean_v: float, std_v: float) -> None:
    """Render 4 compact signal statistics tiles."""
    st.markdown(
        _clean_html(
            f"""
            <div class="stat-grid">
                <div class="stat-box">
                    <div class="stat-box-label">Min</div>
                    <div class="stat-box-val">{min_v:.3f}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-box-label">Max</div>
                    <div class="stat-box-val">{max_v:.3f}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-box-label">Mean</div>
                    <div class="stat-box-val">{mean_v:.3f}</div>
                </div>
                <div class="stat-box">
                    <div class="stat-box-label">Std Dev</div>
                    <div class="stat-box-val">{std_v:.3f}</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_diagnosis_card(pred: PredictionResult, ground_truth: Optional[str]) -> None:
    """Render the Royal Blue diagnosis card with confidence & probability bars."""
    cls = html.escape(pred.predicted_class)
    cls_desc = html.escape(AAMI_CLASSES.get(pred.predicted_class, "Unknown"))
    conf_pct = pred.confidence * 100.0

    if ground_truth is not None:
        gt_str = html.escape(str(ground_truth))
        if str(ground_truth) == pred.predicted_class:
            gt_html = f'<div class="gt-banner gt-match"><span>Ground Truth (CSV): {gt_str}</span><span>Cocok</span></div>'
        else:
            gt_html = f'<div class="gt-banner gt-diff"><span>Ground Truth (CSV): {gt_str}</span><span>Berbeda</span></div>'
    else:
        gt_html = '<div class="gt-banner gt-na"><span>Ground Truth (CSV)</span><span>Tidak tersedia</span></div>'

    bars_html = []
    for code in CLASS_ORDER:
        prob_val = pred.probabilities.get(code, 0.0) * 100.0
        desc = html.escape(AAMI_CLASSES[code])
        fill_cls = "prob-fill prob-fill-top" if code == pred.predicted_class else "prob-fill"
        bars_html.append(
            f'<div class="prob-item">'
            f'<div class="prob-item-head"><span><strong>{html.escape(code)}</strong> · {desc}</span><span>{prob_val:.1f}%</span></div>'
            f'<div class="prob-track"><div class="{fill_cls}" style="width:{min(max(prob_val, 1.5), 100.0):.1f}%;"></div></div>'
            f"</div>"
        )

    st.markdown(
        _clean_html(
            f"""
            <div class="ecg-royal-card">
                <div class="ecg-eyebrow">Hasil Klasifikasi Beat</div>
                <div class="pred-class-row">
                    <div class="pred-badge-big">
                        <div class="pred-letter">{cls}</div>
                        <div>
                            <div class="pred-label-name">{cls_desc}</div>
                            <div class="pred-label-sub">Kelas AAMI Terprediksi</div>
                        </div>
                    </div>
                    <div class="pred-conf-pill">
                        <div class="pred-conf-val">{conf_pct:.1f}%</div>
                        <div class="pred-conf-lbl">Confidence</div>
                    </div>
                </div>
                {gt_html}
                <div class="ecg-eyebrow" style="margin-top:0.4rem; margin-bottom:0.55rem;">Distribusi Probabilitas</div>
                {"".join(bars_html)}
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
