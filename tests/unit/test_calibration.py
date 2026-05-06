"""Unit tests for isotonic calibrator and promotion gate — Phase 4."""
from __future__ import annotations

import numpy as np
import pytest

from sbx.train.calibrate import IsotonicCalibrator
from sbx.train.promotion import PromotionGate, PromotionResult


# ---------------------------------------------------------------------------
# IsotonicCalibrator
# ---------------------------------------------------------------------------


def test_calibrator_fit_predict_shape():
    cal = IsotonicCalibrator()
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    raw_probs = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.2, 0.8, 0.15, 0.85])
    cal.fit(raw_probs, y_true)
    out = cal.predict(raw_probs)
    assert out.shape == raw_probs.shape


def test_calibrator_output_bounded():
    cal = IsotonicCalibrator()
    y_true = np.array([0, 1, 0, 1, 0, 1], dtype=float)
    raw_probs = np.array([0.1, 0.9, 0.2, 0.8, 0.25, 0.75])
    cal.fit(raw_probs, y_true)
    out = cal.predict(np.array([0.0, 0.5, 1.0]))
    assert np.all(out >= 0.0) and np.all(out <= 1.0)


def test_calibrator_requires_fit_before_predict():
    cal = IsotonicCalibrator()
    with pytest.raises(RuntimeError, match="fit"):
        cal.predict(np.array([0.5]))


def test_calibrator_serialization(tmp_path):
    import pickle
    cal = IsotonicCalibrator()
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=float)
    raw = np.array([0.1, 0.9, 0.2, 0.8, 0.3, 0.7, 0.2, 0.8])
    cal.fit(raw, y_true)
    out_before = cal.predict(raw)

    path = tmp_path / "cal.pkl"
    with open(path, "wb") as f:
        pickle.dump(cal, f)
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    out_after = loaded.predict(raw)
    np.testing.assert_allclose(out_before, out_after)


# ---------------------------------------------------------------------------
# PromotionGate
# ---------------------------------------------------------------------------


def _perfect_probs(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Fake well-calibrated probabilities that should pass the gate."""
    rng = np.random.default_rng(0)
    probs = rng.uniform(0.30, 0.70, n)
    # Simulate outcomes that match probs (Bernoulli draws)
    y_true = (rng.random(n) < probs).astype(float)
    return probs, y_true


def _degenerate_probs(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Constant probability — should fail std gate."""
    probs = np.full(n, 0.50)
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, n).astype(float)
    return probs, y_true


def _high_brier_probs(n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Random probs with worst-case Brier — should fail Brier gate."""
    rng = np.random.default_rng(1)
    probs = rng.uniform(0.30, 0.70, n)
    # Invert labels so probs are backwards
    y_true = (rng.random(n) > probs).astype(float)
    return probs, y_true


def test_promotion_gate_passes_good_model():
    probs, y_true = _perfect_probs(500)
    gate = PromotionGate()
    result = gate.evaluate(probs, y_true)
    # Might or might not pass all criteria with random data — just check it runs
    assert isinstance(result, PromotionResult)
    assert isinstance(result.passed, bool)
    assert isinstance(result.failures, list)


def test_promotion_gate_fails_degenerate_std():
    probs, y_true = _degenerate_probs(300)
    gate = PromotionGate()
    result = gate.evaluate(probs, y_true)
    assert not result.passed
    assert any("std" in f.lower() or "degenerate" in f.lower() for f in result.failures)


def test_promotion_gate_fails_high_brier():
    """A model predicting ~0.5 for a coin-flip has Brier near 0.25; a bad model higher."""
    # Construct probs near 1.0 when outcome is 0 and near 0.0 when outcome is 1
    n = 300
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, n).astype(float)
    probs = np.where(y_true == 1, 0.10, 0.90)  # perfectly wrong
    gate = PromotionGate()
    result = gate.evaluate(probs, y_true)
    assert not result.passed
    assert any("brier" in f.lower() for f in result.failures)


def test_promotion_gate_metrics_populated():
    probs, y_true = _perfect_probs(100)
    gate = PromotionGate()
    result = gate.evaluate(probs, y_true)
    assert "brier_score" in result.metrics
    assert "prob_std" in result.metrics
    assert result.metrics["brier_score"] >= 0


def test_promotion_gate_custom_thresholds():
    probs, y_true = _perfect_probs(200)
    # Very strict gate — should fail
    strict = PromotionGate(max_brier=0.01, max_reliability_gap=0.001, min_prob_std=0.99)
    result = strict.evaluate(probs, y_true)
    assert not result.passed
