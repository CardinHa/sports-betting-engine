import pytest

from sbx.evaluation.metrics import (
    CalibrationBin,
    HitRateRow,
    RoiResult,
    brier_score,
    hit_rate_breakdown,
    reliability_curve,
    roi_flat,
    roi_tiered,
)


def _make_recs():
    # Use +100 (decimal=2.0, even-money) prices so legacy "hit pays 1u stake"
    # arithmetic still matches what the price-aware ROI computes.
    return [
        {"model_prob": 0.70, "result": "hit", "market": "moneyline", "tier": "High",
         "suggested_units": 1.5, "price_american": 100, "status": "settled"},
        {"model_prob": 0.60, "result": "miss", "market": "moneyline", "tier": "Moderate",
         "suggested_units": 1.0, "price_american": 100, "status": "settled"},
        {"model_prob": 0.55, "result": "hit", "market": "total", "tier": "High",
         "suggested_units": 1.5, "price_american": 100, "status": "settled"},
        {"model_prob": 0.80, "result": "hit", "market": "moneyline", "tier": "Very High",
         "suggested_units": 2.0, "price_american": 100, "status": "settled"},
        {"model_prob": 0.50, "result": "miss", "market": "runline", "tier": "Low",
         "suggested_units": 0.5, "price_american": 100, "status": "settled"},
    ]


def test_brier_score_known():
    recs = _make_recs()
    b = brier_score(recs)
    assert 0.0 <= b <= 1.0
    expected = ((0.70 - 1)**2 + (0.60 - 0)**2 + (0.55 - 1)**2 + (0.80 - 1)**2 + (0.50 - 0)**2) / 5
    assert b == pytest.approx(expected, abs=0.001)


def test_hit_rate_by_market():
    recs = _make_recs()
    rows = hit_rate_breakdown(recs, "market")
    by_name = {r.group: r for r in rows}
    assert by_name["moneyline"].hits == 2
    assert by_name["moneyline"].total == 3
    assert by_name["total"].hits == 1


def test_hit_rate_by_tier():
    recs = _make_recs()
    rows = hit_rate_breakdown(recs, "tier")
    by_name = {r.group: r for r in rows}
    assert by_name["High"].hits == 2
    assert by_name["Very High"].hits == 1


def test_roi_flat():
    # 5 settled at +100 (decimal=2.0); 3 hits → returned = 3*2 = 6, staked = 5.
    recs = _make_recs()
    r = roi_flat(recs)
    assert r.total_staked == 5.0
    assert r.total_returned == 6.0
    assert r.roi_pct == pytest.approx(20.0)


def test_roi_tiered():
    # Hits at units 1.5, 1.5, 2.0 with +100 → returned = 2 * (1.5+1.5+2.0) = 10.
    # Misses at units 1.0 and 0.5 → returned 0. Staked total = 6.5.
    recs = _make_recs()
    r = roi_tiered(recs)
    assert r.total_staked == pytest.approx(6.5)
    assert r.total_returned == pytest.approx(10.0)
    assert r.roi_pct == pytest.approx((10.0 - 6.5) / 6.5 * 100, abs=0.01)


def test_roi_tiered_uses_decimal_odds_on_plus_money():
    # +200 → decimal=3.0; 1u hit returns 3u (stake + 2u profit).
    recs = [
        {"result": "hit", "market": "moneyline", "tier": "High",
         "suggested_units": 1.0, "price_american": 200, "status": "settled"},
    ]
    r = roi_tiered(recs)
    assert r.total_staked == 1.0
    assert r.total_returned == pytest.approx(3.0)
    assert r.roi_pct == pytest.approx(200.0)


def test_roi_tiered_uses_decimal_odds_on_minus_money():
    # -200 → decimal=1.5; 1u hit returns 1.5u (stake + 0.5u profit).
    recs = [
        {"result": "hit", "market": "moneyline", "tier": "High",
         "suggested_units": 1.0, "price_american": -200, "status": "settled"},
    ]
    r = roi_tiered(recs)
    assert r.total_returned == pytest.approx(1.5)
    assert r.roi_pct == pytest.approx(50.0)


def test_roi_tiered_push_returns_stake():
    recs = [
        {"result": "push", "market": "total", "tier": "High",
         "suggested_units": 1.0, "price_american": -110, "status": "settled"},
    ]
    r = roi_tiered(recs)
    assert r.total_returned == pytest.approx(1.0)
    assert r.roi_pct == pytest.approx(0.0)


def test_brier_score_excludes_push_and_void():
    # A push/void is not a wrong prediction — it must not be scored as a miss.
    recs_no_push = [
        {"model_prob": 0.70, "result": "hit", "status": "settled"},
        {"model_prob": 0.60, "result": "miss", "status": "settled"},
    ]
    recs_with_push = recs_no_push + [
        {"model_prob": 0.90, "result": "push", "status": "settled"},
        {"model_prob": 0.10, "result": "void", "status": "settled"},
    ]
    assert brier_score(recs_with_push) == pytest.approx(brier_score(recs_no_push))


def test_hit_rate_breakdown_excludes_push_and_void():
    recs = [
        {"result": "hit", "market": "total", "tier": "High", "status": "settled"},
        {"result": "miss", "market": "total", "tier": "High", "status": "settled"},
        {"result": "push", "market": "total", "tier": "High", "status": "settled"},
        {"result": "void", "market": "total", "tier": "High", "status": "settled"},
    ]
    rows = hit_rate_breakdown(recs, "market")
    by_name = {r.group: r for r in rows}
    # Denominator must be 2 (hit + miss), not 4 (would silently count the
    # push/void as losses and understate the hit rate).
    assert by_name["total"].total == 2
    assert by_name["total"].hits == 1
    assert by_name["total"].rate == pytest.approx(0.5)


def test_reliability_curve_bins():
    recs = _make_recs()
    bins = reliability_curve(recs, n_bins=5)
    assert len(bins) == 5
    for b in bins:
        assert b.bin_lower < b.bin_upper
    total_count = sum(b.count for b in bins)
    assert total_count == 5
