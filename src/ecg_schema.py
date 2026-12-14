"""Schema, validation, and parsing helpers for preprocessed ECG heartbeat data."""

from __future__ import annotations

import re
from typing import Tuple

import numpy as np
import pandas as pd

SIGNAL_LEN = 216
SIGNAL_COLS = [f"Signal_{i:03d}" for i in range(SIGNAL_LEN)]
META_COLS = ["Record", "Lead", "Sample", "Type", "Class"]

AAMI_CLASSES = {
    "N": "Normal / Bundle Branch Block",
    "S": "Supraventricular Ectopic",
    "V": "Ventricular Ectopic",
    "F": "Fusion Beat",
    "Q": "Unknown / Paced / Unclassifiable",
}
CLASS_ORDER = list(AAMI_CLASSES.keys())

DATASET_LIMITATIONS = [
    "Split dataset bersifat record-independent, belum terverifikasi patient-independent.",
    "Kelas F memiliki jumlah observasi terbatas pada validation (48) dan test (52).",
    "Beberapa record memiliki dua lead sehingga jumlah observasi tidak ekuivalen dengan heartbeat unik.",
    "Filter 0.5–40 Hz dapat melemahkan pacing spike (penting jika karakteristik paced-beat relevan).",
    "File CSV asli tidak memiliki informasi header untuk memverifikasi kalibrasi amplitudo fisik ECG.",
]


class ValidationError(ValueError):
    """Raised when ECG input data fails schema or value checks."""


def validate_heartbeat_df(df: pd.DataFrame) -> Tuple[np.ndarray, pd.DataFrame]:
    """Validate an uploaded or loaded heartbeat DataFrame.

    Returns a tuple of:
    - signals: float32 numpy array with shape (n_rows, 216)
    - metadata: DataFrame containing available metadata columns
    """
    if df is None or df.empty:
        raise ValidationError("Dataset kosong. Pastikan file CSV memiliki minimal 1 baris data.")

    missing_cols = [col for col in SIGNAL_COLS if col not in df.columns]
    if missing_cols:
        preview = ", ".join(missing_cols[:5])
        suffix = f" (+{len(missing_cols) - 5} lainnya)" if len(missing_cols) > 5 else ""
        raise ValidationError(
            f"Kolom sinyal tidak lengkap. Hilang {len(missing_cols)} kolom: {preview}{suffix}."
        )

    signal_df = df[SIGNAL_COLS].apply(pd.to_numeric, errors="coerce")
    if signal_df.isna().any().any():
        bad_rows = int(signal_df.isna().any(axis=1).sum())
        raise ValidationError(
            f"Ditemukan nilai kosong atau non-numerik pada {bad_rows} baris sinyal."
        )

    signals = signal_df.to_numpy(dtype=np.float32)
    if not np.isfinite(signals).all():
        raise ValidationError("Sinyal mengandung nilai Inf/-Inf yang tidak valid.")

    available_meta = [col for col in META_COLS if col in df.columns]
    metadata = df[available_meta].copy() if available_meta else pd.DataFrame(index=df.index)
    return signals, metadata


def parse_manual_signal(raw_text: str) -> np.ndarray:
    """Parse 216 comma- or whitespace-separated float values into shape (1, 216)."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise ValidationError("Input sinyal masih kosong.")

    tokens = [tok for tok in re.split(r"[\s,;]+", cleaned) if tok]
    if len(tokens) != SIGNAL_LEN:
        raise ValidationError(
            f"Jumlah titik sinyal harus tepat {SIGNAL_LEN}, saat ini terbaca {len(tokens)}."
        )

    try:
        values = np.array([float(tok) for tok in tokens], dtype=np.float32)
    except ValueError as exc:
        raise ValidationError("Semua nilai sinyal harus berupa angka yang valid.") from exc

    if not np.isfinite(values).all():
        raise ValidationError("Input sinyal tidak boleh mengandung NaN atau Inf.")

    return values.reshape(1, SIGNAL_LEN)
