from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Sequence

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import Game, Parlay, ParlayLeg, Recommendation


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
            for leg in legs:
                rec = s.get(Recommendation, leg.recommendation_id)
                leg_results.append(rec.result if rec else None)

            outcome = rollup_parlay_result(leg_results)
            if outcome is None:
                result.skipped_unsettled += 1
                continue

            p.result = outcome
            p.realized_units = round(realized_units(
                result=outcome, suggested_units=p.suggested_units,
                payout_decimal=p.payout_decimal,
            ), 4)
            p.realized_payout = round(realized_payout(
                result=outcome, suggested_stake=p.suggested_stake,
                payout_decimal=p.payout_decimal,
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
