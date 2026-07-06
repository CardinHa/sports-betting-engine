from __future__ import annotations

from sbx.core.config import get_settings
from sbx.edge.value import price_bucket


def kelly_cap_for_price(price_american: int) -> float:
    """Return the Kelly cap to use for a given price.

    Plus-money picks face tighter caps because their estimation error is larger.
    Heavy favorites are capped below full Kelly because a wrong call on a -250
    side wipes out many units of small edge.
    """
    s = get_settings()
    bucket = price_bucket(price_american)
    if bucket == "longshot":
        return s.kelly_fraction * s.kelly_cap_longshot_factor
    if bucket == "dog":
        return s.kelly_fraction * s.kelly_cap_dog_factor
    if bucket == "heavy_fav":
        return s.kelly_fraction * s.kelly_cap_heavy_fav_factor
    return s.kelly_fraction * s.kelly_cap_near_factor


def tier_units(tier: str, edge: float = 0.0) -> float:
    s = get_settings()
    if tier == "Pass":
        return 0.0
    if tier == "Very High" and edge >= 0.05:
        return s.tier_units_very_high_edge
    if tier == "Very High":
        return s.tier_units_very_high
    if tier == "High":
        return s.tier_units_high
    if tier == "Moderate":
        return s.tier_units_moderate
    if tier == "Low":
        return s.tier_units_low
    return 0.0


def suggest_units(
    *,
    tier: str,
    edge: float,
    kelly_fraction: float,
    kelly_cap: float | None = None,
    bankroll: float | None = None,
    unit_size: float | None = None,
) -> float:
    s = get_settings()
    cap = kelly_cap if kelly_cap is not None else s.kelly_fraction
    br = bankroll if bankroll is not None else s.bankroll
    us = unit_size if unit_size is not None else s.unit_size
    kelly_units = (kelly_fraction * cap * br) / us if us > 0 else 0.0
    t = tier_units(tier, edge)
    # kelly_units <= 0 means Kelly sees no positive edge (or no bankroll to
    # stake) — in that case there's no edge to size a bet on, so the tier's
    # units must not be used as a fallback stake.
    return round(min(t, kelly_units), 4) if kelly_units > 0 else 0.0


def parlay_units(*, tier: str, edge: float = 0.0) -> float:
    """Halved-ladder stake size for parlays.

    Parlay variance is higher than straight-bet variance, so stakes are a
    fraction (default 0.5) of the straight-bet tier units. Kelly is not
    applied — joint Kelly is fragile for small N.
    """
    s = get_settings()
    base = tier_units(tier, edge)
    return round(base * s.parlay_unit_factor, 4)
