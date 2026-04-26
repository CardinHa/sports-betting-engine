import numpy as np
import pytest

from sbx.models.calibration import IsotonicCalibrator


def test_isotonic_calibrator_roundtrip():
    rng = np.random.default_rng(42)
    raw_probs = rng.uniform(0.2, 0.8, 200)
    labels = (rng.random(200) < raw_probs).astype(int)
    cal = IsotonicCalibrator()
    cal.fit(raw_probs, labels)
    calibrated = cal.transform(raw_probs)
    assert len(calibrated) == 200
    assert all(0.0 <= p <= 1.0 for p in calibrated)


def test_isotonic_calibrator_monotone():
    cal = IsotonicCalibrator()
    raw = np.linspace(0.1, 0.9, 50)
    labels = (raw > 0.5).astype(int)
    cal.fit(raw, labels)
    out = cal.transform(raw)
    for i in range(len(out) - 1):
        assert out[i + 1] >= out[i] - 1e-9
