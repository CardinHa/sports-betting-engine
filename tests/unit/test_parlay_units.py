from sbx.risk.units import parlay_units


def test_parlay_units_halve_straight_by_default():
    # High tier straight = 1.5 u, parlay = 1.5 * 0.5 = 0.75 u
    assert parlay_units(tier="High", edge=0.03) == 0.75


def test_parlay_units_pass_tier_is_zero():
    assert parlay_units(tier="Pass", edge=0.0) == 0.0


def test_parlay_units_honors_env_factor(monkeypatch):
    monkeypatch.setenv("SBX_PARLAY_UNIT_FACTOR", "0.4")
    from sbx.core.config import get_settings
    get_settings.cache_clear()
    # High tier straight = 1.5, * 0.4 = 0.6
    assert parlay_units(tier="High", edge=0.03) == 0.6
