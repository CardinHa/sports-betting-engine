from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
    parlay_correlation_flags,
    parlay_hit_rate_by_legs,
    parlay_payout_analysis,
    parlay_prob_analysis,
)


def _make_parlays():
    return [
        {"num_legs": 2, "template": "conservative", "result": "hit", "status": "settled",
         "joint_prob": 0.30, "market_joint_prob": 0.25, "corr_adjustment": 0.05,
         "payout_decimal": 3.5, "suggested_stake": 5.0, "realized_payout": 17.5},
        {"num_legs": 2, "template": "conservative", "result": "miss", "status": "settled",
         "joint_prob": 0.28, "market_joint_prob": 0.22, "corr_adjustment": 0.08,
         "payout_decimal": 4.0, "suggested_stake": 5.0, "realized_payout": 0.0},
        {"num_legs": 3, "template": "balanced", "result": "miss", "status": "settled",
         "joint_prob": 0.12, "market_joint_prob": 0.10, "corr_adjustment": 0.18,
         "payout_decimal": 8.0, "suggested_stake": 2.5, "realized_payout": 0.0},
    ]


def test_parlay_hit_rate_by_legs():
    rows = parlay_hit_rate_by_legs(_make_parlays())
    by_legs = {r.num_legs: r for r in rows}
    assert by_legs[2].hits == 1
    assert by_legs[2].total == 2
    assert by_legs[3].hits == 0


def test_parlay_payout_analysis():
    rows = parlay_payout_analysis(_make_parlays())
    by_tpl = {r.template: r for r in rows}
    assert "conservative" in by_tpl
    assert by_tpl["conservative"].total == 2


def test_parlay_prob_analysis():
    rows = parlay_prob_analysis(_make_parlays())
    assert len(rows) >= 1
    for r in rows:
        assert r.avg_model_prob > 0
        assert r.prob_gap == r.avg_model_prob - r.avg_market_prob


def test_parlay_correlation_flags():
    flags = parlay_correlation_flags(_make_parlays(), threshold=0.15)
    assert len(flags) == 1
    assert flags[0].corr_adjustment == 0.18


def test_empty_parlays_return_empty():
    assert parlay_hit_rate_by_legs([]) == []
    assert parlay_payout_analysis([]) == []
    assert parlay_prob_analysis([]) == []
    assert parlay_correlation_flags([]) == []
