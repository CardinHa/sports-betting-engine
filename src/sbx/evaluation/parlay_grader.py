from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Sequence

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import Game, Parlay, ParlayLeg, Recommendation
from sbx.edge.odds import american_to_decimal


def rollup_parlay_result(leg_results: Sequence[str | None]) -> str | None:
    """Roll up leg-level outcomes into a parlay outcome (label only, no payout).

    Precedence: unsettled(None) > miss > void > push > hit.
    Returns None if any leg is unsettled — caller should skip and retry later.

    This is a simple label rollup — it does NOT implement sportsbook payout
    rules for a parlay with a pushed/voided leg (see ``grade_reduced_parlay``
    for that). Kept as a small utility for callers that only need the
    win/loss/push label, not a re-priced payout.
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


def grade_reduced_parlay(
    leg_results: Sequence[str | None],
    leg_decimal_odds: Sequence[float],
    quoted_payout_decimal: float,
) -> tuple[str | None, float]:
    """Sportsbook-accurate parlay settlement.

    Books don't void or push an entire parlay just because one leg pushed or
    its game was cancelled — they DROP that leg and pay the "reduced" parlay
    at the recomputed combined odds of the surviving legs. When nothing is
    dropped, the parlay pays at its original pregame-quoted price
    (``quoted_payout_decimal``) — that price already bakes in the book's own
    parlay/correlation pricing, which is not simply the product of each leg's
    individual decimal odds, so it must NOT be recomputed when every leg
    settles on its own.

    Returns ``(outcome, effective_payout_decimal)``:
      - Any unsettled leg (``None``) -> ``(None, 0.0)``. Caller should skip
        and retry once every leg has a result.
      - Any leg a miss -> ``("miss", 0.0)`` regardless of the other legs —
        a miss always loses the parlay outright.
      - Every leg push/void (no hits, no misses) -> ``("push", 1.0)`` — full
        stake back, since nothing survives to re-price.
      - No leg push/void (everything hit) -> ``("hit", quoted_payout_decimal)``
        — the original quote, unchanged.
      - Some (but not all) legs push/void -> ``("hit", product of decimal
        odds of the surviving (hit) legs)`` — the reduced-parlay payout.
    """
    if not leg_results:
        raise ValueError("grade_reduced_parlay requires at least one leg")
    if len(leg_results) != len(leg_decimal_odds):
        raise ValueError("leg_results and leg_decimal_odds must be the same length")
    if any(r is None for r in leg_results):
        return None, 0.0
    if "miss" in leg_results:
        return "miss", 0.0

    dropped = [r for r in leg_results if r in ("push", "void")]
    if len(dropped) == len(leg_results):
        # Every leg pushed/voided — no action, full stake back.
        return "push", 1.0
    if not dropped:
        # Nothing dropped — pay the original quoted parlay price as-is.
        return "hit", quoted_payout_decimal

    surviving_odds = [
        odds for r, odds in zip(leg_results, leg_decimal_odds) if r not in ("push", "void")
    ]
    reduced_payout = 1.0
    for odds in surviving_odds:
        reduced_payout *= odds
    return "hit", reduced_payout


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


@dataclass
class GradeParlaysResult:
    total: int = 0
    hits: int = 0
    misses: int = 0
    pushes: int = 0
    voids: int = 0
    skipped_unsettled: int = 0


def grade_parlays(date_from: date, date_to: date) -> GradeParlaysResult:
    """Settle parlays whose legs are all graded. Safe to run repeatedly.

    Parlays are filtered by the game date of their legs, NOT by parlay
    creation time — parlays are timestamped when `build_parlays_for_date`
    runs, which can be days after the actual games.
    """
    result = GradeParlaysResult()
    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc) + timedelta(days=1)
    now = datetime.now(tz=timezone.utc)

    with session_scope() as s:
        # Include voided parlays — if a leg's underlying game flipped from
        # postponed→final, the leg's result may have flipped too, in which
        # case the parlay outcome needs to be re-rolled-up.
        parlay_ids = s.execute(
            select(Parlay.id).distinct()
            .join(ParlayLeg, ParlayLeg.parlay_id == Parlay.id)
            .join(Recommendation, Recommendation.id == ParlayLeg.recommendation_id)
            .join(Game, Game.id == Recommendation.game_id)
            .where(
                Game.start_time_utc >= start,
                Game.start_time_utc < end,
                (Parlay.result.is_(None)) | (Parlay.result == "void"),
            )
        ).scalars().all()
        parlays = [s.get(Parlay, pid) for pid in parlay_ids]

        for p in parlays:
            legs = list(s.scalars(
                select(ParlayLeg).where(ParlayLeg.parlay_id == p.id).order_by(ParlayLeg.leg_order)
            ))
            leg_results: list[str | None] = []
            leg_decimal_odds: list[float] = []
            for leg in legs:
                rec = s.get(Recommendation, leg.recommendation_id)
                leg_results.append(rec.result if rec else None)
                leg_decimal_odds.append(american_to_decimal(rec.price_american) if rec else 1.0)

            outcome, effective_payout = grade_reduced_parlay(
                leg_results, leg_decimal_odds, p.payout_decimal,
            )
            if outcome is None:
                result.skipped_unsettled += 1
                continue

            p.result = outcome
            p.graded_payout_decimal = round(effective_payout, 6)
            p.realized_units = round(realized_units(
                result=outcome, suggested_units=p.suggested_units,
                payout_decimal=effective_payout,
            ), 4)
            p.realized_payout = round(realized_payout(
                result=outcome, suggested_stake=p.suggested_stake,
                payout_decimal=effective_payout,
            ), 2)
            p.status = "settled"
            p.graded_at_utc = now

            result.total += 1
            if outcome == "hit":
                result.hits += 1
            elif outcome == "miss":
                result.misses += 1
            elif outcome == "push":
                result.pushes += 1
            else:
                result.voids += 1

    return result
