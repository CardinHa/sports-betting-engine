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
    return [
        {"model_prob": 0.70, "result": "hit", "market": "moneyline", "tier": "High",
         "suggested_units": 1.5, "status": "settled"},
        {"model_prob": 0.60, "result": "miss", "market": "moneyline", "tier": "Moderate",
         "suggested_units": 1.0, "status": "settled"},
        {"model_prob": 0.55, "result": "hit", "market": "total", "tier": "High",
         "suggested_units": 1.5, "status": "settled"},
        {"model_prob": 0.80, "result": "hit", "market": "moneyline", "tier": "Very High",
         "suggested_units": 2.0, "status": "settled"},
        {"model_prob": 0.50, "result": "miss", "market": "runline", "tier": "Low",
         "suggested_units": 0.5, "status": "settled"},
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
    recs = _make_recs()
    r = roi_flat(recs)
    assert r.total_staked == 5.0
    assert r.total_returned == 3.0
    assert r.roi_pct == pytest.approx(-40.0)


def test_roi_tiered():
    recs = _make_recs()
    r = roi_tiered(recs)
    assert r.total_staked == pytest.approx(6.5)
    returned = 1.5 + 0 + 1.5 + 2.0 + 0
    assert r.total_returned == pytest.approx(returned)


def test_reliability_curve_bins():
    recs = _make_recs()
    bins = reliability_curve(recs, n_bins=5)
    assert len(bins) == 5
    for b in bins:
        assert b.bin_lower < b.bin_upper
    total_count = sum(b.count for b in bins)
    assert total_count == 5
