from sbx.core.config import Settings


def test_settings_defaults_load_from_env(monkeypatch):
    monkeypatch.setenv("SBX_BANKROLL", "500")
    monkeypatch.setenv("SBX_UNIT_SIZE", "5")
    s = Settings()
    assert s.bankroll == 500
    assert s.unit_size == 5
    assert s.use_mocks is True
    assert 0 < s.kelly_fraction <= 1
    assert s.tier_very_high > s.tier_high > s.tier_moderate > s.tier_low


def test_tier_units_ladder_monotonic():
    s = Settings()
    assert s.tier_units_very_high_edge >= s.tier_units_very_high
    assert s.tier_units_very_high > s.tier_units_high
    assert s.tier_units_high > s.tier_units_moderate
    assert s.tier_units_moderate > s.tier_units_low
