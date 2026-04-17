import pytest

from sbx.edge.value import ValueResult, edge_pct, expected_value, kelly_fraction, no_bet_reason


def test_edge_positive_when_model_beats_market():
    # model 60%, market implied 50% (decimal 2.0) → edge = 0.10
    assert edge_pct(0.60, 2.0) == pytest.approx(0.10, abs=1e-9)


def test_edge_negative_when_model_trails_market():
    # model 40%, market implied 50% → edge = -0.10
    assert edge_pct(0.40, 2.0) == pytest.approx(-0.10, abs=1e-9)


def test_expected_value_unit_stake():
    assert expected_value(0.6, 2.0) == pytest.approx(0.2, abs=1e-9)


def test_kelly_fraction_basic():
    assert kelly_fraction(0.6, 2.0) == pytest.approx(0.2, abs=1e-9)


def test_kelly_fraction_negative_clipped_to_zero():
    assert kelly_fraction(0.4, 2.0) == 0.0


def test_no_bet_reason_thin_edge():
    r = no_bet_reason(edge=0.005, ev=0.1, confidence=80, min_edge=0.02, min_ev=0.0, min_conf=50)
    assert r == "thin_edge"


def test_no_bet_reason_low_ev():
    r = no_bet_reason(edge=0.03, ev=-0.01, confidence=80, min_edge=0.02, min_ev=0.0, min_conf=50)
    assert r == "low_ev"


def test_no_bet_reason_low_confidence():
    r = no_bet_reason(edge=0.03, ev=0.02, confidence=40, min_edge=0.02, min_ev=0.0, min_conf=50)
    assert r == "low_confidence"


def test_no_bet_reason_none_when_all_pass():
    assert no_bet_reason(edge=0.05, ev=0.05, confidence=70, min_edge=0.02, min_ev=0.0, min_conf=50) is None


def test_value_result_composes_all():
    v = ValueResult.compute(prob=0.6, decimal=2.0)
    assert v.edge == pytest.approx(0.1)
    assert v.ev == pytest.approx(0.2)
    assert v.kelly == pytest.approx(0.2)
