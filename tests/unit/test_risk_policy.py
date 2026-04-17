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
