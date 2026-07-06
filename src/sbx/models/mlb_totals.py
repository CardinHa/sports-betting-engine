from __future__ import annotations

from math import exp, lgamma

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_FEATURES = [
    "home_sp_era", "away_sp_era",
    "home_lineup_woba", "away_lineup_woba",
    "home_bp_era", "away_bp_era",
    "temp_f", "wind_mph",
]


def _poisson_pmf(k: int, lam: float) -> float:
    return exp(-lam + k * np.log(max(lam, 1e-9)) - lgamma(k + 1))


class MlbTotalsModel:
    name: str = "mlb_totals_poisson"
    market: str = "total"

    def __init__(self) -> None:
        self._pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ])
        self._fitted = False

    def feature_names(self) -> list[str]:
        return list(_FEATURES)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._pipe.fit(X, y)
        self._fitted = True

    def predict_total(self, X: np.ndarray) -> np.ndarray:
        raw = self._pipe.predict(X)
        return np.clip(raw, 0.1, 30.0)

    def predict_over_under(self, X: np.ndarray, line: float) -> list[tuple[float, float]]:
        totals = self.predict_total(X)
        results = []
        for lam in totals:
            p_under = sum(_poisson_pmf(k, float(lam)) for k in range(int(line)))
            p_over = 1.0 - p_under
            results.append((p_over, p_under))
        return results
