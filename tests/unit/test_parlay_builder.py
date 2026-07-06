from sbx.parlay.builder import LegCandidate, ParlayTemplate, build_parlays
from sbx.parlay.correlation import CorrelationTable


def _leg(game_id, market, side, prob, price, tier, conf):
    return LegCandidate(
        recommendation_id=game_id * 10 + hash((market, side)) % 7,
        game_id=game_id, market=market, side=side, line=None,
        model_prob=prob, price_american=price, tier=tier, confidence=conf,
    )


def test_conservative_template_two_legs_all_high():
    legs = [
        _leg(1, "moneyline", "home", 0.65, -150, "High", 72),
        _leg(2, "moneyline", "home", 0.62, -140, "High", 70),
        _leg(3, "total", "over", 0.58, -110, "Moderate", 55),
    ]
    table = CorrelationTable(pairs={})
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=table)
    assert len(parlays) == 1  # only the two Highs combine under conservative
    p = parlays[0]
    assert p.template == "conservative"
    assert p.num_legs == 2
    assert {leg.game_id for leg in p.legs} == {1, 2}


def test_no_duplicate_game_in_one_parlay():
    legs = [
        _leg(1, "moneyline", "home", 0.65, -150, "High", 72),
        _leg(1, "total", "over", 0.58, -110, "High", 70),
        _leg(2, "moneyline", "home", 0.62, -140, "High", 71),
    ]
    table = CorrelationTable(pairs={})
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=table)
    for p in parlays:
        assert len({leg.game_id for leg in p.legs}) == p.num_legs


def test_joint_prob_uses_correlation_table():
    from sbx.core.config import get_settings
    legs = [
        _leg(1, "moneyline", "home", 0.60, -150, "High", 72),
        _leg(2, "total", "over", 0.55, -110, "High", 70),
    ]
    # With zero correlation the joint prob equals the product of discounted leg probs.
    # Each leg prob is shrunk: p_disc = discount * p + (1 - discount) * 0.5
    d = get_settings().parlay_leg_prob_discount
    p1 = d * 0.60 + (1.0 - d) * 0.5
    p2 = d * 0.55 + (1.0 - d) * 0.5
    expected = p1 * p2
    zero = CorrelationTable(pairs={})
    zero_parlay = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=zero)[0]
    assert abs(zero_parlay.joint_prob - expected) < 1e-6


def test_payout_is_product_of_decimal_prices():
    from sbx.edge.odds import american_to_decimal
    legs = [
        _leg(1, "moneyline", "home", 0.65, -150, "High", 72),
        _leg(2, "moneyline", "home", 0.62, -140, "High", 70),
    ]
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=CorrelationTable(pairs={}))
    expected = american_to_decimal(-150) * american_to_decimal(-140)
    assert abs(parlays[0].payout_decimal - expected) < 1e-6


def test_no_duplicate_legsets_across_templates():
    # Two High-tier legs that both conservative AND balanced would accept.
    # Without dedup, this generates 2 identical parlays (same legs, different
    # template label). With dedup, only the first template (conservative) wins.
    legs = [
        _leg(1, "moneyline", "home", 0.62, -140, "High", 72),
        _leg(2, "moneyline", "away", 0.58, +110, "High", 70),
    ]
    table = CorrelationTable(pairs={})
    parlays = build_parlays(
        legs,
        templates=[ParlayTemplate.CONSERVATIVE, ParlayTemplate.BALANCED, ParlayTemplate.AGGRESSIVE],
        table=table,
    )
    legsets = [frozenset(leg.recommendation_id for leg in p.legs) for p in parlays]
    assert len(legsets) == len(set(legsets)), f"duplicate leg-sets found: {legsets}"
    # First-match-wins: this leg-set should appear under conservative, not balanced.
    assert parlays[0].template == "conservative"


def test_market_joint_prob_uses_fair_prob_not_vigged():
    """When fair_prob is set on LegCandidate, market_joint_prob should be the
    product of fair probs, not the product of vigged implied probs (1/decimal).
    For -150 the vigged implied is 1/1.667=0.60; a fair_prob of 0.55 differs."""
    legs = [
        LegCandidate(
            recommendation_id=1, game_id=1, market="moneyline", side="home",
            line=None, model_prob=0.62, price_american=-150, tier="High",
            confidence=72, fair_prob=0.55,
        ),
        LegCandidate(
            recommendation_id=2, game_id=2, market="moneyline", side="home",
            line=None, model_prob=0.60, price_american=-140, tier="High",
            confidence=70, fair_prob=0.53,
        ),
    ]
    table = CorrelationTable(pairs={})
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=table)
    assert parlays
    p = parlays[0]
    expected_market_joint = 0.55 * 0.53
    assert abs(p.market_joint_prob - expected_market_joint) < 1e-9


def test_market_joint_prob_falls_back_to_vigged_when_fair_prob_zero():
    """LegCandidates with fair_prob=0 fall back to vigged implied probability."""
    from sbx.edge.odds import american_to_decimal
    legs = [
        LegCandidate(
            recommendation_id=1, game_id=1, market="moneyline", side="home",
            line=None, model_prob=0.62, price_american=-150, tier="High",
            confidence=72, fair_prob=0.0,
        ),
        LegCandidate(
            recommendation_id=2, game_id=2, market="moneyline", side="home",
            line=None, model_prob=0.60, price_american=-140, tier="High",
            confidence=70, fair_prob=0.0,
        ),
    ]
    table = CorrelationTable(pairs={})
    parlays = build_parlays(legs, templates=[ParlayTemplate.CONSERVATIVE], table=table)
    assert parlays
    p = parlays[0]
    expected = (1.0 / american_to_decimal(-150)) * (1.0 / american_to_decimal(-140))
    assert abs(p.market_joint_prob - expected) < 1e-9


def test_dedup_template_priority_first_wins():
    # If we pass balanced first, it wins instead of conservative for shared leg-sets.
    legs = [
        _leg(1, "moneyline", "home", 0.62, -140, "High", 72),
        _leg(2, "moneyline", "away", 0.58, +110, "High", 70),
    ]
    parlays = build_parlays(
        legs,
        templates=[ParlayTemplate.BALANCED, ParlayTemplate.CONSERVATIVE],
        table=CorrelationTable(pairs={}),
    )
    assert parlays[0].template == "balanced"
