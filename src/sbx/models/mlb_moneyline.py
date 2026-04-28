from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sbx.models.calibration import IsotonicCalibrator

_FEATURES = [
    "home_sp_era", "home_sp_fip", "home_sp_k9", "home_sp_bb9",
    "away_sp_era", "away_sp_fip", "away_sp_k9", "away_sp_bb9",
    "home_lineup_woba", "away_lineup_woba",
    "home_lineup_iso", "away_lineup_iso",
    "home_bp_era", "away_bp_era",
    "temp_f", "wind_mph",
    "ml_home_implied",
]


class MlbMoneylineModel:
    name: str = "mlb_moneyline_lr"
    market: str = "moneyline"

    def __init__(self) -> None:
        self._pipe = Pipeline([
            ("scaler", StandardScaler()),
            # C=0.01: heavy L2 keeps weights near zero on synthetic training data
            # so predict_proba stays near 0.5. Replaced by LightGBM in Wave 2.
            ("lr", LogisticRegression(C=0.01, max_iter=500, solver="lbfgs")),
        ])
        self._calibrator = IsotonicCalibrator()
        self._fitted = False

    def feature_names(self) -> list[str]:
        return list(_FEATURES)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        split = max(1, int(n * 0.7))
        self._pipe.fit(X[:split], y[:split])
        raw = self._pipe.predict_proba(X[split:])[:, 1]
        if len(raw) >= 20:
            self._calibrator.fit(raw, y[split:])
        self._fitted = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self._pipe.predict_proba(X)[:, 1]
        return self._calibrator.transform(raw)
