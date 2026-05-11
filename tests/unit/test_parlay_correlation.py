from sbx.parlay.correlation import CorrelationTable, leg_key


def test_leg_key_is_order_independent():
    assert leg_key("moneyline", "home") == "moneyline_home"


def test_correlation_lookup_symmetric():
    t = CorrelationTable.load_default()
    rho_ab = t.rho("moneyline", "home", "total", "over")
    rho_ba = t.rho("total", "over", "moneyline", "home")
    assert rho_ab == rho_ba


def test_correlation_unknown_pair_is_zero():
    t = CorrelationTable.load_default()
    assert t.rho("moneyline", "home", "runline", "home") == 0.0


def test_cross_game_home_away_is_zero():
    # moneyline_home + moneyline_away from DIFFERENT games have no meaningful
    # negative correlation — mutual-exclusivity is only within a single game,
    # and same-game combos are blocked by the parlay builder's _unique_games().
    t = CorrelationTable.load_default()
    assert t.rho("moneyline", "home", "moneyline", "away") == 0.0


def test_correlation_adjusts_joint_probability():
    """Positive correlation increases joint prob above independence product."""
    from sbx.parlay.correlation import adjust_joint_probability
    # Use total_over + total_over (cross-game, rho=0.05) to test the boost.
    legs = [("total", "over"), ("total", "over")]
    probs = [0.60, 0.55]
    t = CorrelationTable.load_default()
    adjusted = adjust_joint_probability(probs, legs, t)
    independence = 0.60 * 0.55
    assert adjusted > independence  # positive correlation lifts joint prob
    assert adjusted <= min(probs)   # still bounded by lower marginal
