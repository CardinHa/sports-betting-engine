from sbx.evaluation.parlay_metrics import parlay_roi_flat, parlay_roi_tiered


def _p(*, result: str, suggested_units: float = 0.75, suggested_stake: float = 7.5,
       realized_units: float = 0.0, realized_payout: float = 0.0,
       status: str = "settled") -> dict:
    return {
        "result": result, "status": status,
        "suggested_units": suggested_units, "suggested_stake": suggested_stake,
        "realized_units": realized_units, "realized_payout": realized_payout,
    }


def test_parlay_roi_flat_empty_is_zero():
    r = parlay_roi_flat([])
    assert r.total_staked == 0.0 and r.total_returned == 0.0 and r.roi_pct == 0.0


def test_parlay_roi_flat_one_hit_one_miss():
    # Flat: each parlay stakes 1.0u; hit returns (payout_decimal), miss returns 0.
    # We use realized_payout / suggested_stake as the per-unit return multiplier.
    parlays = [
        _p(result="hit", suggested_stake=10.0, realized_payout=39.0),   # 3.9x
        _p(result="miss", suggested_stake=10.0, realized_payout=0.0),
    ]
    r = parlay_roi_flat(parlays)
    assert r.total_staked == 2.0   # 2 parlays, 1u each
    assert r.total_returned == 3.9  # hit pays 3.9u flat, miss pays 0
    # ROI = (3.9 - 2.0) / 2.0 * 100 = 95.0
    assert r.roi_pct == 95.0


def test_parlay_roi_flat_push_returns_stake():
    parlays = [_p(result="push", suggested_stake=10.0, realized_payout=10.0)]
    r = parlay_roi_flat(parlays)
    assert r.total_staked == 1.0
    assert r.total_returned == 1.0   # stake back = 1u flat
    assert r.roi_pct == 0.0


def test_parlay_roi_tiered_uses_realized_units():
    # tiered ROI sums suggested_units (stake) and realized_units (profit).
    # Total returned = stake + profit.
    parlays = [
        _p(result="hit",  suggested_units=0.75, realized_units=2.175),  # 0.75 * (3.9 - 1)
        _p(result="miss", suggested_units=0.75, realized_units=-0.75),
    ]
    r = parlay_roi_tiered(parlays)
    assert r.total_staked == 1.5  # 0.75 + 0.75
    # returned = stake + sum(realized_units) = 1.5 + (2.175 - 0.75) = 2.925
    assert round(r.total_returned, 4) == 2.925
    # ROI = (2.925 - 1.5) / 1.5 * 100 = 95.0
    assert r.roi_pct == 95.0


def test_parlay_roi_skips_unsettled():
    parlays = [
        _p(result="hit", suggested_units=1.0, realized_units=2.9,
           suggested_stake=10.0, realized_payout=39.0),
        _p(result=None, status="proposed", suggested_units=1.0),
    ]
    rf = parlay_roi_flat(parlays)
    rt = parlay_roi_tiered(parlays)
    assert rf.total_staked == 1.0
    assert rt.total_staked == 1.0
