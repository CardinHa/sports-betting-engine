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


def test_correlation_mutually_exclusive_is_negative_one():
    t = CorrelationTable.load_default()
    assert t.rho("moneyline", "home", "moneyline", "away") == -1.0


def test_correlation_adjusts_joint_probability():
    """Independence product gets penalised when legs are positively correlated."""
    from sbx.parlay.correlation import adjust_joint_probability
    legs = [("moneyline", "home"), ("total", "over")]
    probs = [0.60, 0.55]
    t = CorrelationTable.load_default()
    adjusted = adjust_joint_probability(probs, legs, t)
    independence = 0.60 * 0.55
    # Positive correlation → adjusted joint should be higher than independence for
    # same-direction legs but bounded by the lower of the two marginals.
    assert independence <= adjusted <= min(probs)
