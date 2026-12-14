"""Model adapter layer so UI & tests stay decoupled from the trained model format."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from src.ecg_schema import CLASS_ORDER


@dataclass(frozen=True)
class PredictionResult:
    """Standardized prediction output returned by any heartbeat classifier."""

    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    model_name: str
    is_mock: bool = False


class BaseHeartbeatModel(ABC):
    """Interface that both the mock placeholder and final trained model implement."""

    name: str
    is_mock: bool

    @abstractmethod
    def predict_batch(self, signals: np.ndarray) -> List[PredictionResult]:
        """Predict AAMI heartbeat classes for an array of shape (n_samples, 216)."""


class MockHeartbeatModel(BaseHeartbeatModel):
    """Deterministic placeholder model for UI & pipeline testing.

    Uses simple signal statistics to produce reproducible probabilities across
    AAMI classes until the trained model artifact is integrated.
    """

    name = "Mock Placeholder"
    is_mock = True

    def predict_batch(self, signals: np.ndarray) -> List[PredictionResult]:
        if signals.ndim != 2 or signals.shape[1] != 216:
            raise ValueError(f"Expected shape (N, 216), got {signals.shape}.")

        results: List[PredictionResult] = []
        for beat in signals:
            peak_pos = float(np.max(beat))
            peak_neg = float(np.min(beat))
            ptp = peak_pos - peak_neg
            rms = float(np.sqrt(np.mean(np.square(beat))))
            center_energy = float(np.mean(np.abs(beat[88:128])))
            edge_energy = float(np.mean(np.abs(np.concatenate([beat[:40], beat[-40:]])))) + 1e-6
            sharpness = center_energy / edge_energy

            # Deterministic heuristic logits so UI shows varied, stable outputs per beat.
            logits = np.array(
                [
                    1.2 + 0.15 * min(sharpness, 5.0),       # N
                    0.4 + 0.08 * min(rms, 10.0),            # S
                    0.5 + 0.06 * min(ptp, 25.0),            # V
                    -0.3 + 0.04 * min(abs(peak_neg), 15.0), # F
                    0.1 + 0.05 * min(edge_energy, 10.0),    # Q
                ],
                dtype=np.float64,
            )
            shifted = logits - np.max(logits)
            probs_arr = np.exp(shifted) / np.sum(np.exp(shifted))

            probs = {cls: float(prob) for cls, prob in zip(CLASS_ORDER, probs_arr)}
            best_idx = int(np.argmax(probs_arr))
            best_cls = CLASS_ORDER[best_idx]
            results.append(
                PredictionResult(
                    predicted_class=best_cls,
                    confidence=float(probs_arr[best_idx]),
                    probabilities=probs,
                    model_name=self.name,
                    is_mock=True,
                )
            )
        return results


def load_model() -> BaseHeartbeatModel:
    """Return the active heartbeat classification model.

    When the trained model is ready (e.g. PyTorch .pt, Keras .keras,
    ONNX .onnx, or scikit-learn .joblib + optional scaler), implement a subclass
    of BaseHeartbeatModel and return it here.
    """
    return MockHeartbeatModel()
