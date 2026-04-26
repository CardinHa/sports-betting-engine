from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Literal

from sbx.data.db import session_scope
from sbx.data.schema import Game, Recommendation
from sbx.edge.odds import american_to_decimal, american_to_implied
from sbx.qa.external_parser import PickSpec


Action = Literal["take", "pass", "fade"]
TAKE_THRESHOLD = 0.03
FADE_THRESHOLD = -0.03


@dataclass
class ExternalVerdict:
    spec: PickSpec
    matched_game_id: int | None
    model_prob: float
    market_prob: float
    edge: float
    ev: float
    action: Action
    reasons: list[str] = field(default_factory=list)
    counter_suggestions: list[dict] = field(default_factory=list)


def _match_game(session, game_hint: str, today: date) -> Game | None:
    start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    hint = game_hint.upper().replace(" ", "")
    games = (
        session.query(Game)
        .filter(Game.start_time_utc >= start, Game.start_time_utc < end)
        .all()
    )
    for g in games:
        pair_1 = f"{g.away_team}@{g.home_team}"
        pair_2 = f"{g.home_team}@{g.away_team}"
        if hint in (pair_1, pair_2):
            return g
        if g.away_team in hint and g.home_team in hint:
            return g
    return None


def _pick_model_prob_from_same_side_rec(
    session, game_id: int, market: str, side: str
) -> float | None:
    """Reuse an existing rec's model_prob if one exists for the same side."""
    r = (
        session.query(Recommendation)
        .filter(
            Recommendation.game_id == game_id,
            Recommendation.market == market,
            Recommendation.side == side,
        )
        .order_by(Recommendation.id.desc())
        .first()
    )
    return r.model_prob if r else None


def evaluate_external(spec: PickSpec, *, today: date) -> ExternalVerdict:
    market_prob = american_to_implied(spec.price_american)
    payout = american_to_decimal(spec.price_american) - 1.0

    with session_scope() as s:
        g = _match_game(s, spec.game_hint, today)
        if g is None:
            return ExternalVerdict(
                spec=spec,
                matched_game_id=None,
                model_prob=market_prob,
                market_prob=market_prob,
                edge=0.0,
                ev=0.0,
                action="pass",
                reasons=[f"No game matched '{spec.game_hint}' for {today}"],
            )

        model_prob = _pick_model_prob_from_same_side_rec(s, g.id, spec.market, spec.side)
        if model_prob is None:
            model_prob = market_prob
            note = "No existing model output for this side; using market-implied"
        else:
            note = "Model probability sourced from latest recommendation for this side"

        edge = model_prob - market_prob
        ev = edge * payout

        if edge >= TAKE_THRESHOLD:
            action: Action = "take"
            reasons = [note, f"Edge of {edge:+.2%} exceeds take threshold"]
        elif edge <= FADE_THRESHOLD:
            action = "fade"
            reasons = [note, f"Edge of {edge:+.2%} below fade threshold; consider the other side"]
        else:
            action = "pass"
            reasons = [note, f"Edge of {edge:+.2%} is too small to act on"]

        counters = (
            s.query(Recommendation)
            .filter(
                Recommendation.game_id == g.id,
                Recommendation.market == spec.market,
                Recommendation.side != spec.side,
                Recommendation.edge > 0,
            )
            .order_by(Recommendation.edge.desc())
            .limit(3)
            .all()
        )
        counter_suggestions = [
            {
                "id": r.id, "side": r.side, "price_american": r.price_american,
                "edge": r.edge, "ev": r.ev, "tier": r.tier,
                "suggested_units": r.suggested_units,
            }
            for r in counters
        ]

        return ExternalVerdict(
            spec=spec,
            matched_game_id=g.id,
            model_prob=model_prob,
            market_prob=market_prob,
            edge=edge,
            ev=ev,
            action=action,
            reasons=reasons,
            counter_suggestions=counter_suggestions,
        )
