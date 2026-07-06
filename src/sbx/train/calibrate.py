"""Isotonic regression calibrator for LightGBM probability outputs.

Wraps sklearn's IsotonicRegression to provide a clean fit/predict interface
that survives pickle serialization alongside a model artifact.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    """Wrap sklearn IsotonicRegression as a reusable probability calibrator."""

    def __init__(self) -> None:
        self._iso: IsotonicRegression | None = None

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray) -> "IsotonicCalibrator":
        self._iso = IsotonicRegression(out_of_bounds="clip")
        self._iso.fit(raw_probs, y_true)
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        if self._iso is None:
            raise RuntimeError("IsotonicCalibrator must be fit before calling predict()")
        return np.clip(self._iso.predict(raw_probs), 0.0, 1.0)

    def thresholds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the fitted (x_thresholds, y_thresholds) arrays.

        These fully determine the isotonic step function under sklearn's
        ``out_of_bounds="clip"`` policy: piecewise-linear interpolation
        between the thresholds, clamped to the boundary values outside the
        fitted range. Used by ``sbx.models.registry`` to serialize the
        calibrator as plain JSON instead of a pickle blob.
        """
        if self._iso is None:
            raise RuntimeError("IsotonicCalibrator must be fit before calling thresholds()")
        return self._iso.X_thresholds_, self._iso.y_thresholds_
