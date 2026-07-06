"""``sbx regrade`` — re-derive tainted historical stored quantities.

The Shin devig implementation in ``sbx.edge.odds`` had a bug (fixed
separately) that meant every ``fair_prob`` / ``edge`` / ``ev`` computed and
stored on a ``Recommendation`` before the fix is wrong. Separately, grading
semantics have been corrected (see ``sbx.evaluation.outcome`` and
``sbx.evaluation.parlay_grader``): moneyline settles once a game is official
rather than waiting for the old blanket 8.5-inning bar, and a parlay with a
pushed/voided leg is now a re-priced "reduced parlay" instead of a full
push/void.

This module re-derives both classes of tainted values from data already in
the database — the corrected devig math applied to the STORED odds quotes,
and the corrected grading rules applied to the STORED actual results — and
writes the corrected values back in place. Every value it overwrites is
snapshotted first into the ``regrade_audit`` sidecar table so the operation
is fully reversible and auditable. Nothing is ever deleted.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Odds, Parlay, ParlayLeg, Recommendation, RegradeAudit
from sbx.edge.odds import american_to_decimal, american_to_implied, devig_shin
from sbx.edge.value import edge_vs_fair, expected_value
from sbx.evaluation.outcome import determine_outcome
from sbx.evaluation.parlay_grader import grade_reduced_parlay
from sbx.evaluation.parlay_grader import realized_payout as _realized_payout
from sbx.evaluation.parlay_grader import realized_units as _realized_units

_TWO_WAY_SIDES: dict[str, tuple[str, str]] = {
    "moneyline": ("home", "away"),
    "runline": ("home", "away"),
    "total": ("over", "under"),
}


def _opposite_side(market: str, side: str) -> str | None:
    pair = _TWO_WAY_SIDES.get(market)
    if pair is None or side not in pair:
        return None
    a, b = pair
    return b if side == a else a


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _find_paired_odds(session: Session, rec: Recommendation) -> tuple[Odds, Odds] | None:
    """Best-effort recovery of the two-way odds quote a Recommendation was
    priced against, from the ``Odds`` table.

    The ``Recommendation`` row only stores its own side's price — not which
    book or which opposite-side quote it was devigged against — so this is
    an approximation: find the closest-in-time own-side quote matching the
    recommended price, then the closest-in-time opposite-side quote from the
    same book (falling back to any book if that book quoted no opposite side).
    """
    opposite_side = _opposite_side(rec.market, rec.side)
    if opposite_side is None:
        return None

    own_stmt = select(Odds).where(
        Odds.game_id == rec.game_id,
        Odds.market == rec.market,
        Odds.side == rec.side,
        Odds.price_american == rec.price_american,
    )
    own_candidates = list(session.scalars(own_stmt))
    if not own_candidates:
        return None
    own = min(
        own_candidates,
        key=lambda o: abs((_aware(o.captured_at_utc) - _aware(rec.created_at_utc)).total_seconds()),
    )

    opp_stmt = select(Odds).where(
        Odds.game_id == rec.game_id, Odds.market == rec.market, Odds.side == opposite_side,
    )
    opp_candidates = list(session.scalars(opp_stmt.where(Odds.book == own.book)))
    if not opp_candidates:
        opp_candidates = list(session.scalars(opp_stmt))
    if not opp_candidates:
        return None
    opp = min(
        opp_candidates,
        key=lambda o: abs((_aware(o.captured_at_utc) - _aware(own.captured_at_utc)).total_seconds()),
    )
    return own, opp


@dataclass
class RegradeChange:
    table: str
    record_id: int
    field: str
    old_value: object
    new_value: object


@dataclass
class RegradeSummary:
    dry_run: bool = False
    n_recs_examined: int = 0
    n_recs_touched: int = 0
    n_recs_no_paired_odds: int = 0
    n_grades_changed: int = 0
    n_parlays_examined: int = 0
    n_parlays_touched: int = 0
    n_parlays_grade_changed: int = 0
    hit_rate_before: float | None = None
    hit_rate_after: float | None = None
    changes: list[RegradeChange] = field(default_factory=list)


def _recompute_fair_prob(session: Session, rec: Recommendation) -> float | None:
    """Recompute the devigged fair probability for ``rec``'s own side using
    the corrected Shin devig math, from stored Odds quotes. Returns None if
    no paired opposite-side quote can be found."""
    pair = _find_paired_odds(session, rec)
    if pair is None:
        return None
    own, opp = pair
    own_impl = american_to_implied(own.price_american)
    opp_impl = american_to_implied(opp.price_american)
    fair_own, _fair_opp = devig_shin(own_impl, opp_impl)
    return fair_own


def _regrade_recommendation(
    session: Session, rec: Recommendation, actual_by_game: dict[int, ActualResult],
) -> list[RegradeChange]:
    changes: list[RegradeChange] = []

    # 1. Devig-derived quantities: fair prob (stored as `market_prob`), edge, EV.
    new_fair = _recompute_fair_prob(session, rec)
    if new_fair is not None:
        new_edge = edge_vs_fair(rec.model_prob, new_fair)
        new_ev = expected_value(rec.model_prob, american_to_decimal(rec.price_american))

        new_fair_r, new_edge_r, new_ev_r = round(new_fair, 6), round(new_edge, 6), round(new_ev, 6)
        if new_fair_r != rec.market_prob:
            changes.append(RegradeChange("recommendations", rec.id, "market_prob", rec.market_prob, new_fair_r))
            rec.market_prob = new_fair_r
        if new_edge_r != rec.edge:
            changes.append(RegradeChange("recommendations", rec.id, "edge", rec.edge, new_edge_r))
            rec.edge = new_edge_r
        if new_ev_r != rec.ev:
            changes.append(RegradeChange("recommendations", rec.id, "ev", rec.ev, new_ev_r))
            rec.ev = new_ev_r

    # 2. Grading rules: only MLB recs settle via determine_outcome() against
    #    ActualResult; UFC grading lives in ufc_grader and isn't affected by
    #    the innings-based rule change this command re-derives.
    if rec.sport == "MLB":
        actual = actual_by_game.get(rec.game_id)
        if actual is not None:
            new_result = determine_outcome(
                rec.market, rec.side, rec.line,
                actual.home_score, actual.away_score, actual.status,
                innings_played=actual.innings_played,
            )
            if new_result != rec.result:
                changes.append(RegradeChange("recommendations", rec.id, "result", rec.result, new_result))
                old_units = rec.realized_units
                if rec.status in ("proposed", "settled"):
                    if new_result == "hit":
                        decimal_odds = american_to_decimal(rec.price_american)
                        new_units = round(rec.suggested_units * (decimal_odds - 1.0), 4)
                    elif new_result == "miss":
                        new_units = -rec.suggested_units
                    else:
                        new_units = 0.0
                    rec.status = "settled"
                else:
                    new_units = 0.0
                if new_units != old_units:
                    changes.append(
                        RegradeChange("recommendations", rec.id, "realized_units", old_units, new_units)
                    )
                rec.realized_units = new_units
                rec.result = new_result
                rec.graded_at_utc = datetime.now(tz=timezone.utc)

    return changes


def _regrade_parlay(session: Session, parlay: Parlay) -> list[RegradeChange]:
    """Re-price a previously-settled parlay under the reduced-parlay rule,
    using each leg's (possibly just-updated) Recommendation.result."""
    if parlay.result is None:
        return []
    legs = list(
        session.scalars(
            select(ParlayLeg).where(ParlayLeg.parlay_id == parlay.id).order_by(ParlayLeg.leg_order)
        )
    )
    leg_results: list[str | None] = []
    leg_decimal_odds: list[float] = []
    for leg in legs:
        rec = session.get(Recommendation, leg.recommendation_id)
        leg_results.append(rec.result if rec else None)
        leg_decimal_odds.append(american_to_decimal(rec.price_american) if rec else 1.0)

    outcome, effective_payout = grade_reduced_parlay(leg_results, leg_decimal_odds, parlay.payout_decimal)
    if outcome is None:
        return []

    changes: list[RegradeChange] = []
    new_units = round(_realized_units(
        result=outcome, suggested_units=parlay.suggested_units, payout_decimal=effective_payout,
    ), 4)
    new_payout = round(_realized_payout(
        result=outcome, suggested_stake=parlay.suggested_stake, payout_decimal=effective_payout,
    ), 2)
    new_graded_payout = round(effective_payout, 6)

    if outcome != parlay.result:
        changes.append(RegradeChange("parlays", parlay.id, "result", parlay.result, outcome))
        parlay.result = outcome
    if new_units != parlay.realized_units:
        changes.append(RegradeChange("parlays", parlay.id, "realized_units", parlay.realized_units, new_units))
        parlay.realized_units = new_units
    if new_payout != parlay.realized_payout:
        changes.append(RegradeChange("parlays", parlay.id, "realized_payout", parlay.realized_payout, new_payout))
        parlay.realized_payout = new_payout
    if new_graded_payout != parlay.graded_payout_decimal:
        changes.append(
            RegradeChange("parlays", parlay.id, "graded_payout_decimal", parlay.graded_payout_decimal, new_graded_payout)
        )
        parlay.graded_payout_decimal = new_graded_payout

    return changes


def run_regrade(dry_run: bool = False) -> RegradeSummary:
    """Re-derive devigged fair probs/edge/EV and re-grade outcomes across the
    entire historical record, using the corrected devig math and grading
    rules. Snapshots every overwritten value into ``regrade_audit`` first.

    ``dry_run=True`` computes and reports everything that WOULD change
    without writing anything to the database (no ORM mutation, no commit).
    """
    summary = RegradeSummary(dry_run=dry_run)
    now = datetime.now(tz=timezone.utc)

    with session_scope() as s:
        recs = list(s.scalars(select(Recommendation)))
        actual_results = list(s.scalars(select(ActualResult)))
        actual_by_game = {a.game_id: a for a in actual_results}

        before_decisive = [r.result for r in recs if r.result in ("hit", "miss")]
        hits_before = sum(1 for r in before_decisive if r == "hit")
        summary.hit_rate_before = (
            hits_before / len(before_decisive) if before_decisive else None
        )

        all_changes: list[RegradeChange] = []
        for rec in recs:
            summary.n_recs_examined += 1
            paired = _find_paired_odds(s, rec)
            if paired is None and _opposite_side(rec.market, rec.side) is not None:
                summary.n_recs_no_paired_odds += 1

            before_result = rec.result
            rec_changes = _regrade_recommendation(s, rec, actual_by_game)
            if rec_changes:
                summary.n_recs_touched += 1
                if rec.result != before_result:
                    summary.n_grades_changed += 1
                all_changes.extend(rec_changes)

        after_decisive = [r.result for r in recs if r.result in ("hit", "miss")]
        hits_after = sum(1 for r in after_decisive if r == "hit")
        summary.hit_rate_after = (
            hits_after / len(after_decisive) if after_decisive else None
        )

        parlays = list(s.scalars(select(Parlay).where(Parlay.result.isnot(None))))
        for parlay in parlays:
            summary.n_parlays_examined += 1
            before_result = parlay.result
            p_changes = _regrade_parlay(s, parlay)
            if p_changes:
                summary.n_parlays_touched += 1
                if parlay.result != before_result:
                    summary.n_parlays_grade_changed += 1
                all_changes.extend(p_changes)

        summary.changes = all_changes

        if dry_run:
            # Discard every ORM mutation made above — nothing should reach disk.
            s.rollback()
        else:
            for c in all_changes:
                s.add(RegradeAudit(
                    table_name=c.table,
                    record_id=c.record_id,
                    field=c.field,
                    old_value=None if c.old_value is None else str(c.old_value),
                    new_value=None if c.new_value is None else str(c.new_value),
                    regraded_at_utc=now,
                ))

    return summary
