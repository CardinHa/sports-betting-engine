from sbx.parlay.builder import LegCandidate, ParlayCandidate
from sbx.parlay.correlation import CorrelationTable
from sbx.parlay.filter import apply_filters, FilterConfig


def _legc(*, template="balanced", num_legs=2, joint=0.30, market_joint=None, payout=4.0, ev=0.0, legs=None):
    return ParlayCandidate(
        template=template, num_legs=num_legs, joint_prob=joint,
        market_joint_prob=market_joint if market_joint is not None else joint,
        corr_adjustment=0.0, payout_decimal=payout,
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


def test_filter_rejects_long_shot_below_min_joint_prob():
    """Even with positive EV, a parlay with joint prob below the floor is too
    long a shot — calibration error dominates at the tails. Reject."""
    legs = [_leg(1, "moneyline", "home"), _leg(2, "moneyline", "home"), _leg(3, "moneyline", "home")]
    long_shot = _legc(ev=0.50, joint=0.05, legs=legs)
    healthy = _legc(ev=0.10, joint=0.30, legs=legs)
    cfg = FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35, min_joint_prob=0.10)
    kept = apply_filters([long_shot, healthy], cfg=cfg, table=CorrelationTable(pairs={}))
    assert long_shot not in kept
    assert healthy in kept


def test_filter_min_joint_prob_defaults_to_zero():
    """For backward compatibility, omitting min_joint_prob in FilterConfig
    must not retroactively reject any parlays."""
    legs = [_leg(1, "moneyline", "home"), _leg(2, "moneyline", "home")]
    long_shot = _legc(ev=0.05, joint=0.02, legs=legs)
    cfg = FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35)
    kept = apply_filters([long_shot], cfg=cfg, table=CorrelationTable(pairs={}))
    assert kept == [long_shot]


def test_filter_rejects_when_model_market_gap_too_wide():
    """A parlay where model_joint_prob exceeds market_joint_prob by more than
    the configured threshold is almost certainly model overconfidence rather
    than real edge — reject until calibration is in place."""
    legs = [_leg(1, "moneyline", "home"), _leg(2, "moneyline", "home")]
    overconfident = _legc(ev=1.50, joint=0.95, market_joint=0.40, legs=legs)
    realistic = _legc(ev=0.10, joint=0.45, market_joint=0.40, legs=legs)
    cfg = FilterConfig(
        min_joint_ev=0.0, max_pairwise_corr=0.35, max_model_market_gap=0.30
    )
    kept = apply_filters([overconfident, realistic], cfg=cfg, table=CorrelationTable(pairs={}))
    assert overconfident not in kept
    assert realistic in kept


def test_filter_max_model_market_gap_defaults_to_inf():
    """For backward compatibility, omitting max_model_market_gap must not
    retroactively reject any parlays."""
    legs = [_leg(1, "moneyline", "home"), _leg(2, "moneyline", "home")]
    overconfident = _legc(ev=1.50, joint=0.95, market_joint=0.20, legs=legs)
    cfg = FilterConfig(min_joint_ev=0.0, max_pairwise_corr=0.35)
    kept = apply_filters([overconfident], cfg=cfg, table=CorrelationTable(pairs={}))
    assert kept == [overconfident]
