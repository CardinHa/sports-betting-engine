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
