import numpy as np
import pytest

from sbx.models.mlb_runline import derive_runline_prob
from sbx.models.mlb_totals import MlbTotalsModel


def test_totals_fit_predict():
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 8))
    y = (5.0 + X[:, 0] + 0.5 * X[:, 1] + rng.standard_normal(n) * 0.5).clip(0)
    model = MlbTotalsModel()
    model.fit(X, y)
    pred = model.predict_total(X[:5])
    assert len(pred) == 5
    assert all(t > 0 for t in pred)


def test_totals_over_under_probs():
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 8))
    y = (8.0 + X[:, 0] + rng.standard_normal(n)).clip(0)
    model = MlbTotalsModel()
    model.fit(X, y)
    probs = model.predict_over_under(X[:1], line=8.5)
    assert len(probs) == 1
    p_over, p_under = probs[0]
    assert p_over + p_under == pytest.approx(1.0, abs=0.01)


def test_derive_runline_prob():
    p = derive_runline_prob(expected_total=9.0, home_win_prob=0.55, run_line=-1.5)
    assert 0.0 < p < 1.0
    assert p < 0.55
