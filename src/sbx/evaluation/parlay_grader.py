from __future__ import annotations

from typing import Sequence


def rollup_parlay_result(leg_results: Sequence[str | None]) -> str | None:
    """Roll up leg-level outcomes into a parlay outcome.

    Precedence: unsettled(None) > miss > void > push > hit.
    Returns None if any leg is unsettled — caller should skip and retry later.
    """
    if not leg_results:
        raise ValueError("rollup_parlay_result requires at least one leg")
    if any(r is None for r in leg_results):
        return None
    if "miss" in leg_results:
        return "miss"
    if "void" in leg_results:
        return "void"
    if "push" in leg_results:
        return "push"
    return "hit"


def realized_units(*, result: str, suggested_units: float, payout_decimal: float) -> float:
    """Profit/loss in units. Hit = suggested * (payout - 1); miss = -suggested; else 0."""
    if result == "hit":
        return suggested_units * (payout_decimal - 1.0)
    if result == "miss":
        return -suggested_units
    return 0.0


def realized_payout(*, result: str, suggested_stake: float, payout_decimal: float) -> float:
    """Total returned to bettor. Hit = stake * payout; miss = 0; push/void = stake back."""
    if result == "hit":
        return suggested_stake * payout_decimal
    if result == "miss":
        return 0.0
    return suggested_stake
