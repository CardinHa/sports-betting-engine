import numpy as np
import pytest

from sbx.models.mlb_moneyline import MlbMoneylineModel


def test_mlb_moneyline_fit_predict():
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 10))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(float)
    model = MlbMoneylineModel()
    model.fit(X, y)
    probs = model.predict_proba(X)
    assert probs.shape == (n,)
    assert all(0.0 <= p <= 1.0 for p in probs)
    preds = (probs > 0.5).astype(float)
    acc = np.mean(preds == y)
    assert acc > 0.6


def test_feature_names_default():
    m = MlbMoneylineModel()
    names = m.feature_names()
    assert len(names) > 0
    assert "home_sp_era" in names
