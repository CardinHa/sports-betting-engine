import pytest

from sbx.confidence import ConfidenceInput, compute_confidence, price_uncertainty_width, tier_label


def test_compute_confidence_range():
    c = compute_confidence(ConfidenceInput(
        calibration_score=0.85,
        model_agreement=0.90,
        uncertainty_width=0.08,
        data_completeness=0.95,
        data_freshness=0.90,
        historical_hit_rate=0.70,
        market_reliability=0.85,
    ))
    assert 0 <= c <= 100


def test_confidence_weights_sum_to_one():
    from sbx.confidence import _WEIGHTS
    assert abs(sum(_WEIGHTS.values()) - 1.0) < 1e-9


def test_tier_label_thresholds():
    assert tier_label(85) == "Very High"
    assert tier_label(70) == "High"
    assert tier_label(55) == "Moderate"
    assert tier_label(40) == "Low"
    assert tier_label(30) == "Pass"


def test_high_confidence_beats_low():
    high = compute_confidence(ConfidenceInput(
        calibration_score=0.90, model_agreement=0.95, uncertainty_width=0.05,
        data_completeness=1.0, data_freshness=1.0, historical_hit_rate=0.80, market_reliability=0.90,
    ))
    low = compute_confidence(ConfidenceInput(
        calibration_score=0.50, model_agreement=0.40, uncertainty_width=0.30,
        data_completeness=0.5, data_freshness=0.5, historical_hit_rate=0.45, market_reliability=0.50,
    ))
    assert high > low


def test_price_uncertainty_width_bounds():
    for price in (-10000, -250, -110, +100, +200, +900, +10000):
        w = price_uncertainty_width(price)
        assert 0.0 <= w <= 0.40


def test_price_uncertainty_width_widest_for_longshots():
    # Bigger underdog prices (higher absolute value, longer odds) should
    # widen uncertainty; heavy favorites should narrow it.
    w_heavy_favorite = price_uncertainty_width(-1000)
    w_pickem = price_uncertainty_width(+100)
    w_underdog = price_uncertainty_width(+300)
    w_longshot = price_uncertainty_width(+900)
    assert w_heavy_favorite < w_pickem < w_underdog < w_longshot


def test_price_uncertainty_width_monotonic_in_underdog_price():
    prices = [100, 150, 200, 300, 500, 700, 900, 1500]
    widths = [price_uncertainty_width(p) for p in prices]
    assert widths == sorted(widths)
