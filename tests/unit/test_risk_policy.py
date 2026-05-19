import pytest

from sbx.risk.exposure import ExposureTracker
from sbx.risk.policy import compute_risk_score, final_gate


def test_exposure_tracker_respects_daily_cap():
    t = ExposureTracker(max_daily=5.0, max_per_game=3.0)
    assert t.can_add(2.5) is True
    t.add("game1", 2.5)
    assert t.can_add(2.5) is True
    t.add("game2", 2.5)
    assert t.can_add(0.5) is False


def test_exposure_tracker_per_game_cap():
    t = ExposureTracker(max_daily=10.0, max_per_game=2.0)
    assert t.can_add_for_game("g1", 3.0) is False
    assert t.can_add_for_game("g1", 1.5) is True


def test_risk_score_low_when_good():
    score = compute_risk_score(edge=0.08, confidence=80, tier="Very High")
    assert 0.0 <= score <= 1.0
    assert score < 0.3


def test_risk_score_high_when_bad():
    score = compute_risk_score(edge=0.02, confidence=40, tier="Low")
    assert score > 0.5


def test_final_gate_pass():
    result = final_gate(
        edge=0.05, ev=0.03, confidence=70, tier="High",
        suggested_units=1.5, risk_score=0.2,
    )
    assert result.approved is True
    assert result.reason is None


def test_final_gate_rejects_pass_tier():
    result = final_gate(
        edge=0.05, ev=0.03, confidence=30, tier="Pass",
        suggested_units=0.0, risk_score=0.8,
    )
    assert result.approved is False


def test_final_gate_rejects_overconfident_band_low_boundary():
    """shrunk_prob=0.60 is inside the band — must reject."""
    result = final_gate(
        edge=0.08, ev=0.05, confidence=75, tier="High",
        suggested_units=1.5, risk_score=0.15,
        shrunk_prob=0.60, fair_prob=0.52,
    )
    assert result.approved is False
    assert result.reason == "overconfident_band"


def test_final_gate_rejects_overconfident_band_mid():
    """shrunk_prob=0.65 is inside the band — must reject."""
    result = final_gate(
        edge=0.08, ev=0.05, confidence=75, tier="High",
        suggested_units=1.5, risk_score=0.15,
        shrunk_prob=0.65, fair_prob=0.57,
    )
    assert result.approved is False
    assert result.reason == "overconfident_band"


def test_final_gate_approves_at_band_boundaries():
    """shrunk_prob=0.59 and 0.70 are outside the band — must pass."""
    for prob in (0.59, 0.70):
        result = final_gate(
            edge=0.08, ev=0.05, confidence=75, tier="High",
            suggested_units=1.5, risk_score=0.15,
            shrunk_prob=prob, fair_prob=prob - 0.08,
        )
        assert result.approved is True, f"expected approval at shrunk_prob={prob}"
