import pytest

from sbx.risk.units import suggest_units, tier_units


def test_tier_units_very_high_with_edge():
    u = tier_units("Very High", edge=0.06)
    assert u == 3.0


def test_tier_units_very_high_no_edge():
    u = tier_units("Very High", edge=0.03)
    assert u == 2.0


def test_tier_units_pass_is_zero():
    u = tier_units("Pass", edge=0.10)
    assert u == 0.0


def test_suggest_units_caps_by_kelly():
    u = suggest_units(
        tier="Very High", edge=0.06, kelly_fraction=0.05,
        kelly_cap=0.25, bankroll=1000, unit_size=10,
    )
    assert u == pytest.approx(1.25)


def test_suggest_units_tier_lower_than_kelly():
    u = suggest_units(
        tier="Moderate", edge=0.05, kelly_fraction=0.80,
        kelly_cap=0.25, bankroll=1000, unit_size=10,
    )
    assert u == 1.0


def test_suggest_units_zero_kelly_means_no_stake():
    # kelly_fraction <= 0 means Kelly sees no edge — the tier's units must
    # not be used as a fallback stake in that case (no edge = no stake).
    u = suggest_units(
        tier="Very High", edge=0.06, kelly_fraction=0.0,
        kelly_cap=0.25, bankroll=1000, unit_size=10,
    )
    assert u == 0.0


def test_suggest_units_negative_kelly_means_no_stake():
    u = suggest_units(
        tier="High", edge=0.05, kelly_fraction=-0.02,
        kelly_cap=0.25, bankroll=1000, unit_size=10,
    )
    assert u == 0.0
