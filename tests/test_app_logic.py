"""Unit tests for ECG schema validation, manual parser, and model adapter."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.ecg_schema import (
    CLASS_ORDER,
    SIGNAL_COLS,
    SIGNAL_LEN,
    ValidationError,
    parse_manual_signal,
    validate_heartbeat_df,
)
from src.model_adapter import MockHeartbeatModel, load_model


class TestEcgSchemaAndModel(unittest.TestCase):
    def test_sample_csv_loads_and_validates(self) -> None:
        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_test.csv"
        df = pd.read_csv(sample_path)
        signals, metadata = validate_heartbeat_df(df)

        self.assertEqual(signals.shape, (25, SIGNAL_LEN))
        self.assertEqual(signals.dtype, np.float32)
        self.assertEqual(set(metadata["Class"].unique()), set(CLASS_ORDER))

    def test_missing_signal_column_raises(self) -> None:
        df = pd.DataFrame({col: [0.1] for col in SIGNAL_COLS[:-1]})
        with self.assertRaises(ValidationError):
            validate_heartbeat_df(df)

    def test_nan_signal_raises(self) -> None:
        data = {col: [0.1] for col in SIGNAL_COLS}
        data["Signal_010"] = [float("nan")]
        with self.assertRaises(ValidationError):
            validate_heartbeat_df(pd.DataFrame(data))

    def test_empty_df_raises(self) -> None:
        with self.assertRaises(ValidationError):
            validate_heartbeat_df(pd.DataFrame())

    def test_parse_manual_signal_valid_and_invalid(self) -> None:
        valid_text = ", ".join(["0.25"] * SIGNAL_LEN)
        arr = parse_manual_signal(valid_text)
        self.assertEqual(arr.shape, (1, SIGNAL_LEN))
        self.assertAlmostEqual(float(arr[0, 0]), 0.25, places=5)

        with self.assertRaises(ValidationError):
            parse_manual_signal("1.0, 2.0, 3.0")

        with self.assertRaises(ValidationError):
            parse_manual_signal(", ".join(["abc"] * SIGNAL_LEN))

    def test_mock_model_contract_and_determinism(self) -> None:
        model = load_model()
        self.assertIsInstance(model, MockHeartbeatModel)
        self.assertTrue(model.is_mock)

        sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_test.csv"
        signals, _ = validate_heartbeat_df(pd.read_csv(sample_path))

        preds_1 = model.predict_batch(signals)
        preds_2 = model.predict_batch(signals)

        self.assertEqual(len(preds_1), len(signals))
        for p1, p2 in zip(preds_1, preds_2):
            self.assertEqual(p1, p2)
            self.assertIn(p1.predicted_class, CLASS_ORDER)
            self.assertEqual(set(p1.probabilities.keys()), set(CLASS_ORDER))
            self.assertTrue(math.isclose(sum(p1.probabilities.values()), 1.0, rel_tol=1e-6))


if __name__ == "__main__":
    unittest.main()
