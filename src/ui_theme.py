"""Figma-matched ECGPulse UI theme, interactive ECG oscilloscope, and festive transitions."""

from __future__ import annotations

import html
import json
from typing import Dict, Optional

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.ecg_schema import AAMI_CLASSES, CLASS_ORDER, DATASET_LIMITATIONS
from src.model_adapter import PredictionResult

CLASS_PALETTE: Dict[str, Dict[str, str]] = {
    "N": {"text": "#b72f47", "bar": "#e75468", "short": "N · Normal"},
    "S": {"text": "#08764a", "bar": "#1baa70", "short": "S · Supraventricular"},
    "V": {"text": "#205faf", "bar": "#347fe2", "short": "V · Ventricular"},
    "F": {"text": "#7650a9", "bar": "#b184e6", "short": "F · Fusion"},
    "Q": {"text": "#22799f", "bar": "#58bce5", "short": "Q · Unknown / Paced"},
}

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --ice-bg-top: #e3f6fc;
    --ice-bg-bot: #bfe6f6;
    --header-bg: #f0faff;
    --input-bar-bg: #d5eff9;
    --card-bg: #ffffff;
    --border-ice: #a8d0e3;
    --border-card: #9fc9df;
    --navy-text: #15364f;
    --navy-sub: #56738d;
    --blue-brand: #2563eb;
    --blue-shadow: #143bb5;
    --crimson: #b51f36;
    --crimson-border: #f36d7d;
    --crimson-shadow: #640d1a;
    --emerald: #0b8051;
}

@keyframes pulseGreen {
    0%, 100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(27, 170, 112, 0.55); }
    50% { transform: scale(1.18); box-shadow: 0 0 0 6px rgba(27, 170, 112, 0); }
}

@keyframes pulseAmber {
    0%, 100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(217, 119, 6, 0.5); }
    50% { transform: scale(1.18); box-shadow: 0 0 0 6px rgba(217, 119, 6, 0); }
}

@keyframes ecgSheen {
    0% { transform: translateX(-140%) skewX(-20deg); }
    60%, 100% { transform: translateX(240%) skewX(-20deg); }
}

@keyframes tabFadeIn {
    0% { opacity: 0; transform: translateY(10px) scale(0.992); }
    100% { opacity: 1; transform: translateY(0) scale(1); }
}

@keyframes snowFall {
    0% {
        transform: translate3d(0, -10vh, 0) rotate(0deg);
        opacity: 0;
    }
    10% { opacity: 0.85; }
    90% { opacity: 0.75; }
    100% {
        transform: translate3d(var(--drift, 28px), 108vh, 0) rotate(360deg);
        opacity: 0;
    }
}

@keyframes festiveSparkle {
    0%, 100% { opacity: 0.55; transform: scale(0.95); }
    50% { opacity: 1; transform: scale(1.12); }
}

@keyframes holidayRibbon {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', 'Manrope', system-ui, -apple-system, sans-serif;
    color: var(--navy-text);
}

.stApp {
    background: linear-gradient(150deg, #d9f2fc 0%, #bfe6f6 75%);
    overflow-x: hidden;
}

header[data-testid="stHeader"] {
    background: rgba(240, 250, 255, 0.9);
    backdrop-filter: blur(8px);
}

.block-container {
    padding-top: 3.65rem;
    padding-bottom: 2.5rem;
    max-width: 1420px;
}

/* Snowfall Overlay */
.snow-overlay {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 9999;
    overflow: hidden;
}

.snowflake {
    position: absolute;
    top: -5vh;
    color: rgba(255, 255, 255, 0.88);
    text-shadow: 0 0 8px rgba(40, 124, 173, 0.38);
    user-select: none;
    animation-name: snowFall;
    animation-timing-function: linear;
    animation-iteration-count: infinite;
}

/* Header & Brand */
.ecg-header-wrap {
    position: relative;
    overflow: hidden;
    background: var(--header-bg);
    border: 1px solid var(--border-ice);
    border-radius: 16px;
    padding: 0.9rem 1.4rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 6px 20px rgba(21, 54, 79, 0.06);
    animation: tabFadeIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.ecg-holiday-strip {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3px;
    background: linear-gradient(90deg, #b51f36, #ffd65a, #0b8051, #347fe2, #b51f36);
    background-size: 200% 100%;
    animation: holidayRibbon 6s linear infinite;
}

.ecg-header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 0.85rem;
}

.ecg-brand {
    display: flex;
    align-items: center;
    gap: 0.65rem;
}

.ecg-tile {
    width: 42px;
    height: 42px;
    border-radius: 11px;
    background: #2563eb;
    border: 1px solid #3b82f6;
    box-shadow: 0 4px 0 #143bb5;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 0.72rem;
    letter-spacing: 0.02em;
    transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1);
}

.ecg-brand:hover .ecg-tile {
    transform: translateY(-2px) rotate(-3deg);
}

.ecg-wordmark {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
    font-size: 1.35rem;
    line-height: 1.1;
}

.ecg-wordmark .w1 { color: #15364f; }
.ecg-wordmark .w2 { color: #287cad; }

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
    height: 28px;
    padding: 0 0.72rem;
    border-radius: 14px;
    font-family: 'Manrope', sans-serif;
    font-size: 0.74rem;
    font-weight: 700;
    background: #f5fbff;
    border: 1px solid #254574;
    color: #56738d;
    white-space: nowrap;
    transition: transform 0.16s ease;
}

.ecg-pill:hover {
    transform: translateY(-1px);
}

.ecg-pill-ready {
    background: #e8f5fc;
    border-color: #254c68;
    color: #183b54;
}

.ecg-pill-holiday {
    background: linear-gradient(135deg, #fff1f3 0%, #e1f6eb 100%);
    border-color: #b51f36;
    color: #8f182a;
}

.holiday-star {
    display: inline-block;
    animation: festiveSparkle 2.2s infinite ease-in-out;
}

.ecg-dot-green {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #1baa70;
    animation: pulseGreen 2s infinite ease-in-out;
}

.ecg-dot-amber {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #d97706;
    animation: pulseAmber 2s infinite ease-in-out;
}

.ecg-sub-eyebrow {
    font-family: 'Manrope', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: #607a91;
    text-transform: uppercase;
}

/* Figma-styled Navigation Tabs */
div[data-testid="stTabs"] [role="tablist"] {
    gap: 0.65rem;
    background: var(--header-bg);
    padding: 0.5rem 0.75rem;
    border-radius: 14px;
    border: 1px solid var(--border-ice);
    margin-bottom: 0.85rem;
}

div[data-testid="stTabs"] button[role="tab"] {
    position: relative;
    overflow: hidden;
    display: inline-flex !important;
    align-items: center !important;
    gap: 0.5rem !important;
    height: 38px !important;
    border-radius: 12px !important;
    padding: 0 1rem !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.84rem !important;
    color: #15364f !important;
    background: #ffffff !important;
    border: 1px solid #b8d9e8 !important;
    box-shadow: 0 2px 0 rgba(168, 208, 227, 0.5) !important;
    outline: none !important;
    transition: transform 0.15s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.15s cubic-bezier(0.22, 1, 0.36, 1),
                background 0.15s ease,
                border-color 0.15s ease !important;
}

div[data-testid="stTabs"] button[role="tab"]::before {
    content: "";
    width: 15px;
    height: 15px;
    display: inline-block;
    background-size: contain;
    background-repeat: no-repeat;
    background-position: center;
}

div[data-testid="stTabs"] button[role="tab"]:nth-of-type(1)::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2315364f' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='22 12 18 12 15 21 9 3 6 12 2 12'/%3E%3C/svg%3E");
}

div[data-testid="stTabs"] button[role="tab"]:nth-of-type(2)::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2315364f' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='3' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='3' width='7' height='7' rx='1.5'/%3E%3Crect x='14' y='14' width='7' height='7' rx='1.5'/%3E%3Crect x='3' y='14' width='7' height='7' rx='1.5'/%3E%3C/svg%3E");
}

div[data-testid="stTabs"] button[role="tab"]:nth-of-type(3)::before {
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2315364f' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='9'/%3E%3Cpath d='M12 16v-4'/%3E%3Cpath d='M12 8h.01'/%3E%3C/svg%3E");
}

div[data-testid="stTabs"] button[role="tab"]::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 45%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(79, 167, 208, 0.28), transparent);
    transform: translateX(-140%) skewX(-20deg);
    pointer-events: none;
}

div[data-testid="stTabs"] button[role="tab"]:hover {
    transform: translateY(-2px) !important;
    border-color: #4fa7d0 !important;
    background: #f1faff !important;
    box-shadow: 0 4px 0 rgba(132, 189, 216, 0.55) !important;
}

div[data-testid="stTabs"] button[role="tab"]:hover::after {
    animation: ecgSheen 0.8s ease;
}

div[data-testid="stTabs"] button[role="tab"]:active {
    transform: translateY(2px) scale(0.98) !important;
    box-shadow: 0 1px 0 rgba(132, 189, 216, 0.55) !important;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: #f1faff !important;
    border: 1.5px solid #4fa7d0 !important;
    box-shadow: 0 3px 0 rgba(132, 189, 216, 0.65) !important;
    color: #15364f !important;
}

div[data-testid="stTabs"] div[role="tabpanel"] {
    animation: tabFadeIn 0.32s cubic-bezier(0.22, 1, 0.36, 1);
}

div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
    display: none;
}

div[data-testid="stRadio"] label[data-baseweb="radio"] {
    background: #f8fcff;
    border: 1px solid #b0d5e6;
    border-radius: 10px;
    padding: 0.32rem 0.72rem;
    transition: transform 0.15s ease, border-color 0.15s ease, background 0.15s ease;
}

div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
    transform: translateY(-1px);
    border-color: #4fa7d0;
    background: #e5f5fc;
}

/* Stat Grid */
.stat-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.65rem;
    margin-top: 0.55rem;
}

.stat-box {
    background: #ffffff;
    border: 1px solid #2a4578;
    border-radius: 12px;
    padding: 0.65rem 0.85rem;
    transition: transform 0.18s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.18s ease;
}

.stat-box:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 14px rgba(21, 54, 79, 0.08);
}

.stat-label {
    font-family: 'Manrope', sans-serif;
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.11em;
    color: #56738d;
    text-transform: uppercase;
}

.stat-val {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.15rem;
    font-weight: 800;
    color: #183b54;
    margin-top: 2px;
}

.stat-unit {
    font-family: 'Manrope', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    color: #56738d;
    margin-left: 3px;
}

.signal-footer-bar {
    margin-top: 0.6rem;
    background: #ffffff;
    border: 1px solid #274376;
    border-radius: 10px;
    padding: 0.5rem 0.85rem;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.75rem;
    font-family: 'Manrope', sans-serif;
    font-size: 0.72rem;
    font-weight: 700;
    color: #56738d;
}

.signal-footer-bar strong {
    color: #0b8051;
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Tactile 3D Buttons */
.stButton > button,
.stDownloadButton > button {
    position: relative !important;
    overflow: hidden !important;
    white-space: nowrap !important;
    border-radius: 12px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 800 !important;
    font-size: 0.84rem !important;
    min-height: 42px !important;
    cursor: pointer !important;
    transition: transform 0.14s cubic-bezier(0.22, 1, 0.36, 1),
                box-shadow 0.14s cubic-bezier(0.22, 1, 0.36, 1),
                filter 0.14s ease !important;
}

.stButton > button::after,
.stDownloadButton > button::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 45%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.45), transparent);
    transform: translateX(-140%) skewX(-20deg);
    pointer-events: none;
}

.stButton > button:hover::after,
.stDownloadButton > button:hover::after {
    animation: ecgSheen 0.8s ease;
}

.stButton > button[kind="primary"],
.stDownloadButton > button {
    background: #b51f36 !important;
    color: #fff1f3 !important;
    border: 1.5px solid #f36d7d !important;
    box-shadow: 0 4px 0 #640d1a !important;
}

.stButton > button[kind="primary"]:hover,
.stDownloadButton > button:hover {
    filter: brightness(1.06);
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 0 #640d1a !important;
}

.stButton > button[kind="primary"]:active,
.stDownloadButton > button:active {
    transform: translateY(3px) scale(0.98) !important;
    box-shadow: 0 1px 0 #640d1a !important;
}

.stButton > button[kind="secondary"] {
    background: #e8f5fc !important;
    color: #183b54 !important;
    border: 1.5px solid #284979 !important;
    box-shadow: 0 4px 0 #020b21 !important;
}

.stButton > button[kind="secondary"]:hover {
    background: #d9effb !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 0 #020b21 !important;
}

.stButton > button[kind="secondary"]:active {
    transform: translateY(3px) scale(0.98) !important;
    box-shadow: 0 1px 0 #020b21 !important;
}

/* Metadata Pills */
.meta-pill {
    display: inline-flex;
    align-items: center;
    height: 27px;
    padding: 0 0.68rem;
    border-radius: 14px;
    background: #f1f9fd;
    border: 1px solid #a3cbe0;
    font-family: 'Manrope', sans-serif;
    font-size: 0.74rem;
    font-weight: 700;
    color: #56738d;
    transition: transform 0.15s ease;
}

.meta-pill:hover {
    transform: translateY(-1px);
}

.meta-pill-accent {
    color: #7650a9;
}

/* System & Limitations Cards */
.sys-card {
    background: #ffffff;
    border: 1px solid #9fc9df;
    border-radius: 16px;
    padding: 1.25rem;
    height: 100%;
    animation: tabFadeIn 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.sys-eyebrow {
    font-family: 'Manrope', sans-serif;
    font-size: 0.66rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #56738d;
    text-transform: uppercase;
}

.sys-heading {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.38rem;
    font-weight: 800;
    color: #183b54;
    margin: 0.2rem 0 0.25rem 0;
}

.sys-sub {
    font-family: 'Manrope', sans-serif;
    font-size: 0.78rem;
    font-weight: 600;
    color: #56738d;
    margin-bottom: 0.9rem;
}

.arch-step {
    background: #e6f4fb;
    border: 1px solid #a8d0e3;
    border-radius: 13px;
    padding: 0.85rem;
    display: flex;
    align-items: center;
    gap: 0.85rem;
    margin-bottom: 0.7rem;
    transition: transform 0.16s ease, box-shadow 0.16s ease;
}

.arch-step:hover {
    transform: translateX(4px);
    box-shadow: 0 6px 14px rgba(21, 54, 79, 0.06);
}

.arch-num {
    width: 42px;
    height: 42px;
    flex-shrink: 0;
    border-radius: 11px;
    background: #2563eb;
    border: 1px solid #3b82f6;
    box-shadow: 0 4px 0 #143bb5;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #f3f7ff;
    font-weight: 800;
    font-size: 0.9rem;
}

.arch-title {
    font-weight: 800;
    font-size: 0.95rem;
    color: #183b54;
}

.arch-mid {
    font-family: 'Manrope', sans-serif;
    font-weight: 700;
    font-size: 0.76rem;
    color: #19789e;
    margin: 2px 0;
}

.arch-desc {
    font-family: 'Manrope', sans-serif;
    font-weight: 600;
    font-size: 0.74rem;
    color: #56738d;
}

.contract-box {
    background: #e7f5fc;
    border: 1px solid #82bdda;
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    margin-top: 0.5rem;
}

.lim-row {
    background: #ffffff;
    border: 1px solid #a8d0e3;
    border-radius: 12px;
    padding: 0.65rem 0.85rem;
    display: flex;
    align-items: center;
    gap: 0.75rem;
    margin-bottom: 0.55rem;
    transition: transform 0.16s ease;
}

.lim-row:hover {
    transform: translateX(4px);
}

.lim-idx {
    width: 32px;
    height: 32px;
    flex-shrink: 0;
    border-radius: 9px;
    background: #e7f5fc;
    border: 1px solid #8bbed8;
    color: #19789e;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 0.74rem;
}

.lim-idx-warn {
    background: #ffe9ee;
    border-color: #e5a4b3;
    color: #c53c58;
}

.lim-text {
    font-family: 'Manrope', sans-serif;
    font-size: 0.8rem;
    font-weight: 600;
    color: #183b54;
    line-height: 1.35;
}

.safety-note {
    background: #ffe8ee;
    border: 1px solid #e7aab7;
    border-radius: 10px;
    padding: 0.55rem 0.8rem;
    color: #873247;
    font-family: 'Manrope', sans-serif;
    font-size: 0.76rem;
    font-weight: 700;
    margin-top: 0.4rem;
}

@media (max-width: 768px) {
    .stat-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
</style>
"""


def _clean_html(raw: str) -> str:
    return "\n".join(line.lstrip() for line in raw.splitlines() if line.strip())


def inject_theme(festive: bool = True) -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    if festive:
        flakes = []
        configs = [
            ("4%", "9s", "0s", "14px", "24px"),
            ("11%", "12s", "-3s", "11px", "-20px"),
            ("19%", "10s", "-6s", "16px", "30px"),
            ("27%", "14s", "-2s", "10px", "-18px"),
            ("36%", "11s", "-8s", "15px", "26px"),
            ("45%", "13s", "-4s", "12px", "-25px"),
            ("54%", "9.5s", "-1s", "16px", "22px"),
            ("63%", "12.5s", "-7s", "11px", "-22px"),
            ("72%", "10.5s", "-5s", "14px", "28px"),
            ("81%", "13.5s", "-9s", "12px", "-24px"),
            ("89%", "11.5s", "-2.5s", "15px", "20px"),
            ("95%", "10s", "-6.5s", "11px", "-16px"),
        ]
        for left, dur, delay, size, drift in configs:
            flakes.append(
                f'<span class="snowflake" style="left:{left};font-size:{size};'
                f'animation-duration:{dur};animation-delay:{delay};--drift:{drift};">❄</span>'
            )
        st.markdown(f'<div class="snow-overlay">{"".join(flakes)}</div>', unsafe_allow_html=True)


def render_navbar(model_name: str, is_mock: bool, n_rows: int, festive: bool = True) -> None:
    safe_model = html.escape(model_name)
    dot_cls = "ecg-dot-amber" if is_mock else "ecg-dot-green"
    strip_html = '<div class="ecg-holiday-strip"></div>' if festive else ""
    holiday_pill = (
        '<span class="ecg-pill ecg-pill-holiday"><span class="holiday-star">❄</span>Holiday Edition</span>'
        if festive
        else ""
    )
    st.markdown(
        _clean_html(
            f"""
            <div class="ecg-header-wrap">
                {strip_html}
                <div class="ecg-header-top">
                    <div class="ecg-brand">
                        <div class="ecg-tile">ECG</div>
                        <div class="ecg-wordmark"><span class="w1">ECG</span><span class="w2">Pulse</span></div>
                    </div>
                    <div class="ecg-sub-eyebrow">ECG SIGNAL LAB / LIVE CLASSIFIER</div>
                    <div class="ecg-pill-row">
                        {holiday_pill}
                        <span class="ecg-pill ecg-pill-ready"><span class="{dot_cls}"></span>{safe_model}</span>
                        <span class="ecg-pill">216 Sample Beat</span>
                        <span class="ecg-pill">5 AAMI Classes · {n_rows:,} Rows</span>
                    </div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_meta_pills(meta_dict: Dict[str, object]) -> None:
    pills = []
    for key, val in meta_dict.items():
        safe_k = html.escape(str(key))
        safe_v = html.escape(str(val))
        cls = "meta-pill meta-pill-accent" if key in ("Type", "Class") else "meta-pill"
        pills.append(f'<span class="{cls}">{safe_k} {safe_v}</span>')
    st.markdown(
        f'<div class="ecg-pill-row" style="margin:0.35rem 0 0.65rem 0;">{"".join(pills)}</div>',
        unsafe_allow_html=True,
    )


def render_interactive_ecg_chart(
    signal: np.ndarray,
    title: str,
    anim_key: str,
    festive: bool = True,
) -> None:
    """Render an interactive HiDPI ECG oscilloscope with mouse-hover measurement."""
    vals = [round(float(v), 4) for v in signal]
    max_idx = int(np.argmax(signal))
    min_idx = int(np.argmin(signal))
    max_val = float(signal[max_idx])
    min_val = float(signal[min_idx])
    mean_val = float(np.mean(signal))

    vals_json = json.dumps(vals)
    safe_title = html.escape(title)
    holiday_accent = (
        '<span class="holiday-pill">❄ Winter Oscilloscope</span>' if festive else ""
    )

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@600;700;800&family=Plus+Jakarta+Sans:wght@700;800&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Manrope', 'Plus Jakarta Sans', sans-serif;
    background: transparent;
    overflow: hidden;
  }}
  @keyframes chartReveal {{
    0% {{ opacity: 0; transform: translateY(6px); }}
    100% {{ opacity: 1; transform: translateY(0); }}
  }}
  .scope-card {{
    position: relative;
    width: 100%;
    background: #071436;
    border: 1.5px solid #203d77;
    border-radius: 14px;
    padding: 12px 14px 10px 14px;
    box-shadow: 0 12px 26px rgba(7, 20, 54, 0.25);
    animation: chartReveal 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
  }}
  .scope-top {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }}
  .scope-title {{
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.3px;
    color: #aec6e7;
    text-transform: uppercase;
  }}
  .scope-right {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .measure-readout {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 11px;
    font-weight: 800;
    color: #6be4ff;
    background: rgba(16, 42, 107, 0.72);
    border: 1px solid #2d58b8;
    border-radius: 999px;
    padding: 3px 10px;
    transition: border-color 0.15s ease, color 0.15s ease;
  }}
  .measure-readout.active {{
    color: #ffd65a;
    border-color: #ffd65a;
  }}
  .holiday-pill {{
    font-size: 10px;
    font-weight: 700;
    color: #dbeafe;
    background: rgba(181, 31, 54, 0.25);
    border: 1px solid rgba(243, 109, 125, 0.45);
    border-radius: 999px;
    padding: 3px 9px;
  }}
  .canvas-wrap {{
    position: relative;
    width: 100%;
    height: 315px;
    cursor: crosshair;
  }}
  canvas {{
    display: block;
    width: 100%;
    height: 100%;
  }}
  .tooltip {{
    position: absolute;
    pointer-events: none;
    display: none;
    background: rgba(5, 19, 48, 0.94);
    border: 1.5px solid #6be4ff;
    border-radius: 10px;
    padding: 7px 10px;
    color: #f3f7ff;
    font-size: 11px;
    box-shadow: 0 8px 20px rgba(2, 10, 30, 0.55);
    min-width: 148px;
    z-index: 10;
  }}
  .tt-head {{
    font-weight: 800;
    color: #ffd65a;
    margin-bottom: 3px;
    font-family: 'Plus Jakarta Sans', sans-serif;
  }}
  .tt-row {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    color: #c6dcf6;
    font-weight: 700;
    font-size: 10.5px;
  }}
  .tt-val {{
    color: #6be4ff;
    font-weight: 800;
  }}
  .scope-legend {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 6px;
    font-size: 10px;
    font-weight: 700;
    color: #93b2dc;
  }}
  .lg-items {{
    display: flex;
    gap: 12px;
  }}
  .lg-dot {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 4px;
    vertical-align: middle;
  }}
</style>
</head>
<body>
  <!-- anim:{html.escape(anim_key)} -->
  <div class="scope-card">
    <div class="scope-top">
      <div class="scope-title">AMPLITUDE · 216-POINT SIGNAL ({safe_title})</div>
      <div class="scope-right">
        {holiday_accent}
        <div id="readout" class="measure-readout">Gerakkan mouse di grafik untuk ukur titik</div>
      </div>
    </div>
    <div id="wrap" class="canvas-wrap">
      <canvas id="ecgCanvas"></canvas>
      <div id="tooltip" class="tooltip">
        <div id="ttHead" class="tt-head">Sample #0</div>
        <div class="tt-row"><span>Amplitude</span><span id="ttAmp" class="tt-val">0.000</span></div>
        <div class="tt-row"><span>Δ vs Mean</span><span id="ttDelta" class="tt-val">0.000</span></div>
      </div>
    </div>
    <div class="scope-legend">
      <div class="lg-items">
        <span><span class="lg-dot" style="background:#6be4ff;"></span>ECG Trace</span>
        <span><span class="lg-dot" style="background:#ffd65a;"></span>Max ({max_val:+.2f} @ #{max_idx})</span>
        <span><span class="lg-dot" style="background:#ff5c7c;"></span>Min ({min_val:+.2f} @ #{min_idx})</span>
      </div>
      <span>Index: 0 – 215</span>
    </div>
  </div>
  <script>
    (function() {{
      const data = {vals_json};
      const maxIdx = {max_idx};
      const minIdx = {min_idx};
      const meanVal = {mean_val:.6f};

      const wrap = document.getElementById('wrap');
      const canvas = document.getElementById('ecgCanvas');
      const ctx = canvas.getContext('2d');
      const tooltip = document.getElementById('tooltip');
      const readout = document.getElementById('readout');
      const ttHead = document.getElementById('ttHead');
      const ttAmp = document.getElementById('ttAmp');
      const ttDelta = document.getElementById('ttDelta');

      const pad = {{ left: 46, right: 16, top: 14, bottom: 26 }};
      const dMin = Math.min(...data, 0);
      const dMax = Math.max(...data, 0);
      const span = Math.max(dMax - dMin, 1e-3);
      const yLo = dMin - span * 0.12;
      const yHi = dMax + span * 0.12;

      let hoverIdx = null;
      let drawProgress = 0;
      const animStart = performance.now();
      const animDuration = 620;

      function getSize() {{
        const rect = wrap.getBoundingClientRect();
        return {{ w: Math.max(rect.width, 300), h: Math.max(rect.height, 240) }};
      }}

      function xOf(i, w) {{
        const plotW = w - pad.left - pad.right;
        return pad.left + (i / (data.length - 1)) * plotW;
      }}

      function yOf(v, h) {{
        const plotH = h - pad.top - pad.bottom;
        return pad.top + ((yHi - v) / (yHi - yLo)) * plotH;
      }}

      function render(now) {{
        const {{ w, h }} = getSize();
        const dpr = window.devicePixelRatio || 1;
        if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {{
          canvas.width = Math.round(w * dpr);
          canvas.height = Math.round(h * dpr);
        }}
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, w, h);

        drawProgress = Math.min((now - animStart) / animDuration, 1);
        const eased = 1 - Math.pow(1 - drawProgress, 3);
        const visibleCount = Math.max(2, Math.floor(eased * data.length));

        const plotW = w - pad.left - pad.right;
        const plotH = h - pad.top - pad.bottom;

        // Gridlines & axis labels
        ctx.strokeStyle = 'rgba(32, 65, 134, 0.75)';
        ctx.lineWidth = 1;
        ctx.font = '700 10px Manrope, sans-serif';
        ctx.fillStyle = '#8fb0dc';

        const yTicks = 5;
        for (let t = 0; t <= yTicks; t++) {{
          const val = yLo + (t / yTicks) * (yHi - yLo);
          const py = yOf(val, h);
          ctx.beginPath();
          ctx.moveTo(pad.left, py);
          ctx.lineTo(w - pad.right, py);
          ctx.stroke();
          ctx.textAlign = 'right';
          ctx.textBaseline = 'middle';
          ctx.fillText(val.toFixed(1), pad.left - 8, py);
        }}

        const xTicks = [0, 50, 100, 150, 200, 215];
        xTicks.forEach((idx) => {{
          const px = xOf(idx, w);
          ctx.beginPath();
          ctx.moveTo(px, pad.top);
          ctx.lineTo(px, h - pad.bottom);
          ctx.stroke();
          ctx.textAlign = 'center';
          ctx.textBaseline = 'top';
          ctx.fillText(String(idx), px, h - pad.bottom + 6);
        }});

        // Zero baseline
        if (0 >= yLo && 0 <= yHi) {{
          const y0 = yOf(0, h);
          ctx.save();
          ctx.setLineDash([5, 4]);
          ctx.strokeStyle = 'rgba(120, 154, 214, 0.65)';
          ctx.beginPath();
          ctx.moveTo(pad.left, y0);
          ctx.lineTo(w - pad.right, y0);
          ctx.stroke();
          ctx.restore();
        }}

        // Gradient fill under curve
        const grad = ctx.createLinearGradient(0, pad.top, 0, h - pad.bottom);
        grad.addColorStop(0, 'rgba(37, 99, 235, 0.34)');
        grad.addColorStop(1, 'rgba(37, 99, 235, 0.02)');

        ctx.beginPath();
        for (let i = 0; i < visibleCount; i++) {{
          const px = xOf(i, w);
          const py = yOf(data[i], h);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }}
        ctx.lineTo(xOf(visibleCount - 1, w), h - pad.bottom);
        ctx.lineTo(xOf(0, w), h - pad.bottom);
        ctx.closePath();
        ctx.fillStyle = grad;
        ctx.fill();

        // Main cyan ECG trace
        ctx.save();
        ctx.shadowColor = 'rgba(107, 228, 255, 0.45)';
        ctx.shadowBlur = 8;
        ctx.strokeStyle = '#6be4ff';
        ctx.lineWidth = 2.2;
        ctx.lineJoin = 'round';
        ctx.beginPath();
        for (let i = 0; i < visibleCount; i++) {{
          const px = xOf(i, w);
          const py = yOf(data[i], h);
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }}
        ctx.stroke();
        ctx.restore();

        // Max / Min markers once reached
        if (visibleCount > maxIdx) {{
          drawMarker(xOf(maxIdx, w), yOf(data[maxIdx], h), '#ffd65a', '#2b1d00', 5.2);
        }}
        if (visibleCount > minIdx) {{
          drawMarker(xOf(minIdx, w), yOf(data[minIdx], h), '#ff5c7c', '#2b0912', 5.2);
        }}

        // Mouse hover crosshair & snapped point
        if (hoverIdx !== null) {{
          const hx = xOf(hoverIdx, w);
          const hy = yOf(data[hoverIdx], h);

          ctx.save();
          ctx.setLineDash([4, 4]);
          ctx.strokeStyle = 'rgba(255, 214, 90, 0.78)';
          ctx.lineWidth = 1.25;
          ctx.beginPath();
          ctx.moveTo(hx, pad.top);
          ctx.lineTo(hx, h - pad.bottom);
          ctx.stroke();

          ctx.strokeStyle = 'rgba(107, 228, 255, 0.4)';
          ctx.beginPath();
          ctx.moveTo(pad.left, hy);
          ctx.lineTo(w - pad.right, hy);
          ctx.stroke();
          ctx.restore();

          drawMarker(hx, hy, '#ffffff', '#2563eb', 5.8);
        }}

        if (drawProgress < 1) {{
          requestAnimationFrame(render);
        }}
      }}

      function drawMarker(x, y, fill, stroke, r) {{
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = stroke;
        ctx.stroke();
      }}

      wrap.addEventListener('mousemove', (e) => {{
        const rect = wrap.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const plotW = rect.width - pad.left - pad.right;
        const ratio = Math.min(Math.max((mx - pad.left) / plotW, 0), 1);
        hoverIdx = Math.round(ratio * (data.length - 1));

        const val = data[hoverIdx];
        const delta = val - meanVal;

        ttHead.textContent = 'Sample #' + hoverIdx;
        ttAmp.textContent = (val >= 0 ? '+' : '') + val.toFixed(3);
        ttDelta.textContent = (delta >= 0 ? '+' : '') + delta.toFixed(3);

        readout.textContent = 'Sample #' + hoverIdx + ' · Amp ' + (val >= 0 ? '+' : '') + val.toFixed(3);
        readout.classList.add('active');

        const px = xOf(hoverIdx, rect.width);
        const py = yOf(val, rect.height);
        tooltip.style.display = 'block';
        const ttW = 154;
        const leftPos = (px + ttW + 18 > rect.width) ? (px - ttW - 12) : (px + 14);
        const topPos = Math.min(Math.max(py - 28, 8), rect.height - 76);
        tooltip.style.left = leftPos + 'px';
        tooltip.style.top = topPos + 'px';

        requestAnimationFrame(render);
      }});

      wrap.addEventListener('mouseleave', () => {{
        hoverIdx = null;
        tooltip.style.display = 'none';
        readout.textContent = 'Gerakkan mouse di grafik untuk ukur titik';
        readout.classList.remove('active');
        requestAnimationFrame(render);
      }});

      window.addEventListener('resize', () => requestAnimationFrame(render));
      requestAnimationFrame(render);
    }})();
  </script>
</body>
</html>"""
    components.html(html_doc, height=392, scrolling=False)


def render_stat_grid(min_v: float, max_v: float, mean_v: float, std_v: float) -> None:
    st.markdown(
        _clean_html(
            f"""
            <div class="stat-grid">
                <div class="stat-box"><div class="stat-label">Min</div><div class="stat-val">{min_v:+.2f}<span class="stat-unit">amp</span></div></div>
                <div class="stat-box"><div class="stat-label">Max</div><div class="stat-val">{max_v:+.2f}<span class="stat-unit">amp</span></div></div>
                <div class="stat-box"><div class="stat-label">Mean</div><div class="stat-val">{mean_v:+.2f}<span class="stat-unit">amp</span></div></div>
                <div class="stat-box"><div class="stat-label">Std Dev</div><div class="stat-val">{std_v:.2f}<span class="stat-unit">amp</span></div></div>
            </div>
            <div class="signal-footer-bar">
                <span>SIGNAL QUALITY</span>
                <strong>216 SAMPLES</strong>
                <span>PREPROCESSED 0.5–40 HZ · INTERACTIVE HOVER ENABLED</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_animated_classification_card(
    pred: PredictionResult,
    ground_truth: Optional[str],
    latency_ms: float,
    anim_key: str,
) -> None:
    """Render Figma-matched Classification Result with left-to-right transition & 0->final number count-up."""
    pred_cls = html.escape(pred.predicted_class)
    cls_desc = html.escape(AAMI_CLASSES.get(pred.predicted_class, "Unknown"))
    conf_pct = round(pred.confidence * 100.0, 1)
    safe_model = html.escape(pred.model_name)

    if ground_truth is not None:
        gt_str = html.escape(str(ground_truth))
        is_match = str(ground_truth) == pred.predicted_class
        badge_cls = "gt-badge-match" if is_match else "gt-badge-mismatch"
        badge_txt = "MATCH" if is_match else "MISMATCH"
        gt_block = (
            f'<div class="gt-box">'
            f'<span class="gt-lbl">GROUND TRUTH</span>'
            f'<span class="gt-val">{gt_str}</span>'
            f'<span class="gt-badge {badge_cls}">{badge_txt}</span>'
            f"</div>"
        )
    else:
        gt_block = (
            '<div class="gt-box">'
            '<span class="gt-lbl">GROUND TRUTH</span>'
            '<span class="gt-val">N/A</span>'
            '<span class="gt-badge gt-badge-na">NO LABEL</span>'
            "</div>"
        )

    rows_html = []
    for idx, code in enumerate(CLASS_ORDER):
        pal = CLASS_PALETTE[code]
        pct = round(pred.probabilities.get(code, 0.0) * 100.0, 1)
        is_winner = code == pred.predicted_class
        shadow_css = "box-shadow: 0 4px 0 #ffd65a;" if is_winner else ""
        rows_html.append(
            f'<div class="prob-row">'
            f'<div class="prob-head" style="color:{pal["text"]};">'
            f'<span>{html.escape(pal["short"])}</span>'
            f'<span class="count-num" data-target="{pct:.1f}" data-decimals="1" data-suffix="%">0.0%</span>'
            f"</div>"
            f'<div class="prob-track">'
            f'<div class="prob-fill" data-width="{pct:.1f}" style="background:{pal["bar"]};{shadow_css}transition-delay:{idx * 55}ms;"></div>'
            f"</div>"
            f"</div>"
        )

    status_label = "MOCK" if pred.is_mock else "LIVE"
    dot_color = "#d97706" if pred.is_mock else "#1baa70"

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@600;700;800&family=Plus+Jakarta+Sans:wght@700;800&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    font-family: 'Plus Jakarta Sans', 'Manrope', sans-serif;
    background: transparent;
    overflow: hidden;
  }}
  @keyframes slideLeftToRight {{
    0% {{
      opacity: 0;
      transform: translateX(-34px);
      clip-path: inset(0 100% 0 0 round 16px);
    }}
    100% {{
      opacity: 1;
      transform: translateX(0);
      clip-path: inset(0 0 0 0 round 16px);
    }}
  }}
  @keyframes pulseDot {{
    0%, 100% {{ transform: scale(1); opacity: 1; }}
    50% {{ transform: scale(1.3); opacity: 0.7; }}
  }}
  .card {{
    position: relative;
    background: linear-gradient(125deg, #e8f7fd 0%, #d0eaf8 100%);
    border: 1.5px solid #88bedb;
    border-radius: 16px;
    padding: 20px 22px;
    overflow: hidden;
    animation: slideLeftToRight 0.58s cubic-bezier(0.22, 1, 0.36, 1) both;
  }}
  .spotlight {{
    position: absolute;
    right: -20px;
    top: -10px;
    width: 240px;
    height: 190px;
    background: radial-gradient(circle at 75% 25%, rgba(114, 201, 237, 0.28) 0%, rgba(114, 201, 237, 0) 70%);
    pointer-events: none;
  }}
  .top-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 14px;
  }}
  .eyebrow {{
    font-family: 'Manrope', sans-serif;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.4px;
    color: #56738d;
  }}
  .live-pill {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: #e1f6eb;
    border: 1px solid #247593;
    border-radius: 14px;
    padding: 4px 10px;
    font-family: 'Manrope', sans-serif;
    font-size: 11px;
    font-weight: 800;
    color: #19789e;
  }}
  .live-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {dot_color};
    animation: pulseDot 1.8s infinite ease-in-out;
  }}
  .hero {{
    display: flex;
    align-items: center;
    gap: 16px;
    margin-bottom: 14px;
  }}
  .badge {{
    width: 74px;
    height: 74px;
    flex-shrink: 0;
    border-radius: 15px;
    background: #347fe2;
    border: 1.5px solid #8fb8ed;
    box-shadow: 0 5px 0 rgba(40, 103, 182, 0.75);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffffff;
    font-size: 36px;
    font-weight: 800;
  }}
  .cls-name {{
    font-size: 21px;
    font-weight: 800;
    color: #15364f;
    line-height: 1.2;
  }}
  .cls-sub {{
    font-family: 'Manrope', sans-serif;
    font-size: 12px;
    font-weight: 600;
    color: #57738a;
    margin-top: 4px;
  }}
  .conf-pill {{
    display: inline-flex;
    align-items: center;
    background: #e8f5fc;
    border: 1px solid #8eb6ea;
    border-radius: 14px;
    padding: 5px 12px;
    font-family: 'Manrope', sans-serif;
    font-size: 11px;
    font-weight: 800;
    color: #183b54;
    margin-bottom: 12px;
  }}
  .gt-box {{
    display: flex;
    align-items: center;
    gap: 10px;
    background: #e9f6fc;
    border: 1px solid #86bedc;
    border-radius: 10px;
    padding: 8px 12px;
    margin-bottom: 16px;
  }}
  .gt-lbl {{
    font-family: 'Manrope', sans-serif;
    font-size: 10px;
    font-weight: 800;
    color: #57738a;
  }}
  .gt-val {{
    font-size: 13px;
    font-weight: 800;
    color: #7650a9;
  }}
  .gt-badge {{
    font-family: 'Manrope', sans-serif;
    font-size: 11px;
    font-weight: 800;
    padding: 2px 9px;
    border-radius: 14px;
  }}
  .gt-badge-match {{
    background: #e1f6eb;
    border: 1px solid #0b8051;
    color: #0b8051;
  }}
  .gt-badge-mismatch {{
    background: #ffe9ee;
    border: 1px solid #8c3c61;
    color: #c53c58;
  }}
  .gt-badge-na {{
    background: #f1f5f9;
    border: 1px solid #94a3b8;
    color: #475569;
  }}
  .prob-title {{
    font-family: 'Manrope', sans-serif;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.4px;
    color: #56738d;
    margin-bottom: 10px;
  }}
  .prob-row {{
    margin-bottom: 13px;
  }}
  .prob-head {{
    display: flex;
    justify-content: space-between;
    font-family: 'Manrope', sans-serif;
    font-size: 11.5px;
    font-weight: 700;
    margin-bottom: 5px;
  }}
  .prob-head .count-num {{
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-weight: 800;
  }}
  .prob-track {{
    width: 100%;
    height: 8px;
    border-radius: 4px;
    background: #c8dfed;
    overflow: visible;
  }}
  .prob-fill {{
    width: 0%;
    height: 8px;
    border-radius: 4px;
    transition: width 0.72s cubic-bezier(0.22, 1, 0.36, 1);
  }}
  .footer {{
    display: flex;
    justify-content: space-between;
    margin-top: 14px;
    padding-top: 8px;
    font-family: 'Manrope', sans-serif;
    font-size: 9.5px;
    font-weight: 800;
    color: #607a91;
    letter-spacing: 0.4px;
  }}
</style>
</head>
<body>
  <!-- anim:{html.escape(anim_key)} -->
  <div class="card">
    <div class="spotlight"></div>
    <div class="top-row">
      <div class="eyebrow">CLASSIFICATION RESULT</div>
      <div class="live-pill"><span class="live-dot"></span>{status_label}</div>
    </div>
    <div class="hero">
      <div class="badge">{pred_cls}</div>
      <div>
        <div class="cls-name">{cls_desc}</div>
        <div class="cls-sub">AAMI Heartbeat Morphology Class</div>
      </div>
    </div>
    <div class="conf-pill">
      <span class="count-num" data-target="{conf_pct:.1f}" data-decimals="1" data-suffix="% CONFIDENCE">0.0% CONFIDENCE</span>
    </div>
    {gt_block}
    <div class="prob-title">PROBABILITY DISTRIBUTION</div>
    {"".join(rows_html)}
    <div class="footer">
      <span>MODEL · {safe_model}</span>
      <span>LATENCY <span class="count-num" data-target="{latency_ms:.1f}" data-decimals="1" data-suffix=" ms">0.0 ms</span></span>
    </div>
  </div>
  <script>
    (function() {{
      const duration = 700;
      const start = performance.now();
      const counters = Array.from(document.querySelectorAll('.count-num'));
      const bars = Array.from(document.querySelectorAll('.prob-fill'));

      requestAnimationFrame(() => {{
        requestAnimationFrame(() => {{
          bars.forEach((bar) => {{
            const w = parseFloat(bar.dataset.width || '0');
            bar.style.width = Math.max(w, 1.5) + '%';
          }});
        }});
      }});

      function tick(now) {{
        const progress = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        counters.forEach((el) => {{
          const target = parseFloat(el.dataset.target || '0');
          const dec = parseInt(el.dataset.decimals || '1', 10);
          const suffix = el.dataset.suffix || '';
          el.textContent = (target * eased).toFixed(dec) + suffix;
        }});
        if (progress < 1) {{
          requestAnimationFrame(tick);
        }}
      }}
      requestAnimationFrame(tick);
    }})();
  </script>
</body>
</html>"""
    components.html(html_doc, height=540, scrolling=False)


def render_batch_kpis_and_analytics(
    out_df: pd.DataFrame,
    elapsed_s: float,
    acc: Optional[float],
    avg_conf: float,
) -> None:
    """Render Figma-matched Batch KPI cards (0->final count-up), Class Distribution, and Recent Predictions."""
    n_samples = len(out_df)
    acc_pct = (acc * 100.0) if acc is not None else 0.0
    acc_label = "Match vs CSV" if acc is not None else "No Ground Truth"
    conf_pct = avg_conf * 100.0

    true_counts = (
        out_df["Class"].astype(str).value_counts().to_dict()
        if "Class" in out_df.columns
        else {}
    )
    pred_counts = out_df["Predicted_Class"].astype(str).value_counts().to_dict()
    max_count = max([1] + list(true_counts.values()) + list(pred_counts.values()))

    dist_rows = []
    for code in CLASS_ORDER:
        pal = CLASS_PALETTE[code]
        t_val = int(true_counts.get(code, 0))
        p_val = int(pred_counts.get(code, 0))
        t_w = (t_val / max_count) * 100.0 if t_val else 0.0
        p_w = (p_val / max_count) * 100.0 if p_val else 0.0
        dist_rows.append(
            f'<div class="dist-row">'
            f'<span class="dist-cls" style="color:{pal["text"]};">{code}</span>'
            f'<div class="dist-track"><div class="dist-fill" data-width="{t_w:.1f}" style="background:{pal["bar"]};"></div></div>'
            f'<div class="dist-track dist-track-pred"><div class="dist-fill" data-width="{p_w:.1f}" style="background:{pal["bar"]};opacity:0.68;"></div></div>'
            f'<span class="dist-num count-int" data-target="{t_val}" style="color:{pal["bar"]};">0</span>'
            f'<span class="dist-num count-int" data-target="{p_val}" style="color:{pal["text"]};opacity:0.8;">0</span>'
            f"</div>"
        )

    table_rows = []
    for idx, row in out_df.head(5).iterrows():
        rec = html.escape(str(row.get("Record", "-")))
        true_c = html.escape(str(row.get("Class", "-"))) if "Class" in out_df.columns else "-"
        pred_c = html.escape(str(row["Predicted_Class"]))
        conf_v = float(row["Confidence"]) * 100.0
        if "Class" in out_df.columns and str(row.get("Class")) != "-":
            is_ok = str(row["Class"]) == str(row["Predicted_Class"])
            res_txt = "Match" if is_ok else "Mismatch"
            res_cls = "res-ok" if is_ok else "res-err"
        else:
            res_txt = "Predicted"
            res_cls = "res-na"
        table_rows.append(
            f'<div class="t-row">'
            f"<span>{idx:03d}</span><span>{rec}</span>"
            f"<span>{true_c}</span><span>{pred_c}</span>"
            f'<span style="color:#19789e;font-weight:800;">{conf_v:.1f}%</span>'
            f'<span class="{res_cls}">{res_txt}</span>'
            f"</div>"
        )

    html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@600;700;800&family=Plus+Jakarta+Sans:wght@700;800&display=swap" rel="stylesheet">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Plus Jakarta Sans', 'Manrope', sans-serif; background: transparent; }}
  @keyframes slideIn {{
    0% {{ opacity: 0; transform: translateX(-20px); }}
    100% {{ opacity: 1; transform: translateX(0); }}
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 14px;
    animation: slideIn 0.45s cubic-bezier(0.22, 1, 0.36, 1) both;
  }}
  .kpi {{
    background: #ffffff;
    border: 1px solid #a8d0e3;
    border-radius: 13px;
    padding: 12px 16px;
  }}
  .kpi-lbl {{
    font-family: 'Manrope', sans-serif;
    font-size: 9.5px;
    font-weight: 800;
    letter-spacing: 0.9px;
    color: #56738d;
    margin-bottom: 4px;
  }}
  .kpi-val-row {{ display: flex; align-items: baseline; gap: 8px; }}
  .kpi-val {{ font-size: 21px; font-weight: 800; }}
  .kpi-sub {{ font-family: 'Manrope', sans-serif; font-size: 10.5px; font-weight: 600; color: #607a91; }}
  .analytics-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    animation: slideIn 0.55s 0.08s cubic-bezier(0.22, 1, 0.36, 1) both;
  }}
  .panel {{
    background: #ffffff;
    border: 1px solid #a8d0e3;
    border-radius: 14px;
    padding: 16px 18px;
  }}
  .panel-title {{ font-size: 16px; font-weight: 800; color: #183b54; }}
  .panel-sub {{ font-family: 'Manrope', sans-serif; font-size: 11px; font-weight: 600; color: #56738d; margin: 2px 0 12px 0; }}
  .dist-row {{
    display: grid;
    grid-template-columns: 18px 1.3fr 1fr 34px 34px;
    align-items: center;
    gap: 8px;
    margin-bottom: 12px;
  }}
  .dist-cls {{ font-size: 12px; font-weight: 800; }}
  .dist-track {{ height: 10px; background: #d7eff9; border-radius: 5px; overflow: hidden; }}
  .dist-fill {{ width: 0%; height: 100%; border-radius: 5px; transition: width 0.7s cubic-bezier(0.22, 1, 0.36, 1); }}
  .dist-num {{ font-family: 'Manrope', sans-serif; font-size: 10px; font-weight: 800; text-align: right; }}
  .t-head, .t-row {{
    display: grid;
    grid-template-columns: 0.7fr 0.9fr 0.7fr 0.9fr 1fr 1fr;
    gap: 6px;
    padding: 6px 10px;
    font-family: 'Manrope', sans-serif;
    align-items: center;
  }}
  .t-head {{
    background: #e6f4fb;
    border-radius: 6px;
    font-size: 9px;
    font-weight: 800;
    color: #56738d;
    margin-bottom: 6px;
  }}
  .t-row {{
    border: 1px solid #d5e7f3;
    border-radius: 7px;
    font-size: 11px;
    font-weight: 700;
    color: #183b54;
    margin-bottom: 5px;
  }}
  .res-ok {{ color: #0b8051; font-weight: 800; }}
  .res-err {{ color: #c53c58; font-weight: 800; }}
  .res-na {{ color: #56738d; font-weight: 800; }}
</style>
</head>
<body>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">SAMPLES PROCESSED</div>
      <div class="kpi-val-row">
        <span class="kpi-val count-int" data-target="{n_samples}" style="color:#19789e;">0</span>
        <span class="kpi-sub">Rows predicted</span>
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">GROUND TRUTH MATCH</div>
      <div class="kpi-val-row">
        <span class="kpi-val count-dec" data-target="{acc_pct:.1f}" data-suffix="%" style="color:#0b8051;">0.0%</span>
        <span class="kpi-sub">{acc_label}</span>
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">AVG. CONFIDENCE</div>
      <div class="kpi-val-row">
        <span class="kpi-val count-dec" data-target="{conf_pct:.1f}" data-suffix="%" style="color:#9a6600;">0.0%</span>
        <span class="kpi-sub">Across all classes</span>
      </div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">INFERENCE TIME</div>
      <div class="kpi-val-row">
        <span class="kpi-val count-dec" data-target="{elapsed_s:.2f}" data-dec="2" data-suffix=" s" style="color:#183b54;">0.00 s</span>
        <span class="kpi-sub">End-to-end</span>
      </div>
    </div>
  </div>
  <div class="analytics-grid">
    <div class="panel">
      <div class="panel-title">Class distribution</div>
      <div class="panel-sub">Ground-truth (kiri) vs predicted (kanan)</div>
      {"".join(dist_rows)}
    </div>
    <div class="panel">
      <div class="panel-title">Recent predictions</div>
      <div class="panel-sub">Menampilkan {min(5, n_samples)} dari {n_samples:,} sampel</div>
      <div class="t-head">
        <span>BEAT</span><span>RECORD</span><span>TRUE</span><span>PRED</span><span>CONF</span><span>RESULT</span>
      </div>
      {"".join(table_rows)}
    </div>
  </div>
  <script>
    (function() {{
      const duration = 680;
      const start = performance.now();
      const ints = Array.from(document.querySelectorAll('.count-int'));
      const decs = Array.from(document.querySelectorAll('.count-dec'));
      const bars = Array.from(document.querySelectorAll('.dist-fill'));

      requestAnimationFrame(() => {{
        requestAnimationFrame(() => {{
          bars.forEach((b) => {{
            b.style.width = (b.dataset.width || '0') + '%';
          }});
        }});
      }});

      function tick(now) {{
        const p = Math.min((now - start) / duration, 1);
        const eased = 1 - Math.pow(1 - p, 3);
        ints.forEach((el) => {{
          const t = parseInt(el.dataset.target || '0', 10);
          el.textContent = Math.round(t * eased).toLocaleString();
        }});
        decs.forEach((el) => {{
          const t = parseFloat(el.dataset.target || '0');
          const d = parseInt(el.dataset.dec || '1', 10);
          const s = el.dataset.suffix || '';
          el.textContent = (t * eased).toFixed(d) + s;
        }});
        if (p < 1) requestAnimationFrame(tick);
      }}
      requestAnimationFrame(tick);
    }})();
  </script>
</body>
</html>"""
    components.html(html_doc, height=375, scrolling=False)


def render_system_cards() -> None:
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            _clean_html(
                """
                <div class="sys-card">
                    <div class="sys-eyebrow">INTEGRATION</div>
                    <div class="sys-heading">Model integration architecture</div>
                    <div class="sys-sub">From raw beat to interpretable AAMI output.</div>
                    <div class="arch-step">
                        <div class="arch-num">01</div>
                        <div>
                            <div class="arch-title">Input signal</div>
                            <div class="arch-mid">216-point beat · Signal_000..Signal_215</div>
                            <div class="arch-desc">Validate column schema, numeric values, and finite samples via src/ecg_schema.py.</div>
                        </div>
                    </div>
                    <div class="arch-step">
                        <div class="arch-num">02</div>
                        <div>
                            <div class="arch-title">Preprocess &amp; infer</div>
                            <div class="arch-mid">BaseHeartbeatModel.predict_batch()</div>
                            <div class="arch-desc">Uniform inference interface returning calibrated AAMI class probabilities.</div>
                        </div>
                    </div>
                    <div class="arch-step">
                        <div class="arch-num">03</div>
                        <div>
                            <div class="arch-title">Explain &amp; export</div>
                            <div class="arch-mid">AAMI class · confidence · match status</div>
                            <div class="arch-desc">Swap load_model() in src/model_adapter.py once trained weights (.pt/.keras/.onnx/.joblib) are ready.</div>
                        </div>
                    </div>
                    <div class="contract-box">
                        <div class="sys-eyebrow">MODEL CONTRACT</div>
                        <div style="font-weight:800;font-size:0.84rem;color:#183b54;margin:3px 0;">Input float32[N, 216] · Output 5 AAMI class scores</div>
                        <div class="arch-desc">Order: N, S, V, F, Q · Supports single &amp; batch CSV export</div>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
    with col_b:
        lim_rows = []
        for idx, note in enumerate(DATASET_LIMITATIONS, start=1):
            warn_cls = "lim-idx lim-idx-warn" if idx == 4 else "lim-idx"
            lim_rows.append(
                f'<div class="lim-row">'
                f'<div class="{warn_cls}">{idx:02d}</div>'
                f'<div class="lim-text">{html.escape(note)}</div>'
                f"</div>"
            )
        st.markdown(
            _clean_html(
                f"""
                <div class="sys-card">
                    <div class="sys-eyebrow">READ BEFORE INTERPRETING</div>
                    <div class="sys-heading">Dataset limitations</div>
                    <div class="sys-sub">Documented dataset caveats from requirements.txt.</div>
                    {"".join(lim_rows)}
                    <div class="safety-note">! Review signal quality and confirm labels with clinical expertise.</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )
