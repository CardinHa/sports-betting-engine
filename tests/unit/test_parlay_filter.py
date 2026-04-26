from sbx.parlay.builder import LegCandidate, ParlayCandidate
from sbx.parlay.correlation import CorrelationTable
from sbx.parlay.filter import apply_filters, FilterConfig


def _legc(*, template="balanced", num_legs=2, joint=0.30, payout=4.0, ev=0.0, legs=None):
    return ParlayCandidate(
        template=template, num_legs=num_legs, joint_prob=joint,
        market_joint_prob=joint, corr_adjustment=0.0, payout_decimal=payout,
        ev=ev, confidence=60.0, legs=legs or [],
    )


def _leg(gid, m, s):
    return LegCandidate(
        recommendation_id=gid, game_id=gid, market=m, side=s, line=None,
        model_prob=0.6, price_american=-150, tier="High", confidence=70,
    )


def test_filter_rejects_below_min_joint_ev():
    legs = [_leg(1, "moneyline", "home"), _leg(2, "moneyline", "home")]
    ok = _legc(ev=0.05, legs=legs)
    bad = _legc(ev=-0.02, legs=legs)
    kept = apply_filters([ok, bad], cfg=FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35), table=CorrelationTable(pairs={}))
    assert ok in kept and bad not in kept


def test_filter_rejects_high_pairwise_correlation():
    """If any pairwise rho exceeds threshold, reject."""
    legs = [_leg(1, "moneyline", "home"), _leg(2, "total", "over")]
    corr = CorrelationTable(pairs={("moneyline_home", "total_over"): 0.50})
    p = _legc(ev=0.10, legs=legs)
    kept = apply_filters([p], cfg=FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35), table=corr)
    assert kept == []


def test_filter_keeps_when_corr_below_threshold():
    legs = [_leg(1, "moneyline", "home"), _leg(2, "total", "over")]
    corr = CorrelationTable(pairs={("moneyline_home", "total_over"): 0.10})
    p = _legc(ev=0.10, legs=legs)
    kept = apply_filters([p], cfg=FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35), table=corr)
    assert kept == [p]
