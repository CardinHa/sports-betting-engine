from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    def __init__(self) -> None:
        self._ir = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
        self._fitted = False

    def fit(self, raw_probs: np.ndarray, labels: np.ndarray) -> None:
        self._ir.fit(raw_probs, labels)
        self._fitted = True

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self._fitted:
            return raw_probs
        return self._ir.predict(raw_probs)
