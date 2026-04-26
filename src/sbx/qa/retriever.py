# src/sbx/qa/retriever.py
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone

from sbx.data.db import session_scope
from sbx.data.schema import Game, Recommendation
from sbx.evaluation.metrics import CalibrationBin, HitRateRow


@dataclass
class PickContext:
    rec: dict
    rationale: dict
    hit_rate: HitRateRow | None = None
    calibration_bin: CalibrationBin | None = None
    graded_outcome: str | None = None
    similar_recent: list[dict] = field(default_factory=list)


_MARKET_KEYWORDS = {
    "moneyline": ["moneyline", "ml"],
    "total": ["total", "totals", "over", "under", "ou"],
    "runline": ["runline", "rl", "spread"],
}


def _rec_to_dict(r: Recommendation) -> dict:
    return {
        "id": r.id, "game_id": r.game_id, "market": r.market, "side": r.side,
        "line": r.line, "price_american": r.price_american,
        "model_prob": r.model_prob, "market_prob": r.market_prob,
        "edge": r.edge, "ev": r.ev, "suggested_units": r.suggested_units,
        "confidence": r.confidence, "tier": r.tier, "status": r.status,
        "result": r.result, "realized_units": r.realized_units,
        "model_version": r.model_version,
    }


def load_pick_context(rec_id: int) -> PickContext:
    with session_scope() as s:
        r = s.get(Recommendation, rec_id)
        if r is None:
            raise ValueError(f"recommendation {rec_id} not found")
        graded = r.result if r.status == "settled" else None
        return PickContext(
            rec=_rec_to_dict(r),
            rationale=dict(r.rationale_json or {}),
            graded_outcome=graded,
        )


def _extract_market_keywords(q: str) -> list[str]:
    q_low = q.lower()
    hits: list[str] = []
    for market, kws in _MARKET_KEYWORDS.items():
        if any(k in q_low for k in kws):
            hits.append(market)
    return hits


def load_picks_for_question(
    question: str, *, today: date, lookback_days: int = 30
) -> list[PickContext]:
    wanted_markets = _extract_market_keywords(question)

    start_dt = datetime(today.year, today.month, today.day, tzinfo=timezone.utc) - timedelta(days=lookback_days)
    end_dt = datetime(today.year, today.month, today.day, tzinfo=timezone.utc) + timedelta(days=1)

    with session_scope() as s:
        q = s.query(Recommendation).join(Game, Recommendation.game_id == Game.id).filter(
            Game.start_time_utc >= start_dt,
            Game.start_time_utc < end_dt,
        )
        if wanted_markets:
            q = q.filter(Recommendation.market.in_(wanted_markets))
        else:
            today_start = datetime(today.year, today.month, today.day, tzinfo=timezone.utc)
            today_end = today_start + timedelta(days=1)
            q = q.filter(
                Game.start_time_utc >= today_start,
                Game.start_time_utc < today_end,
                Recommendation.status == "proposed",
            )
        recs = q.order_by(Recommendation.id.desc()).limit(20).all()

        return [
            PickContext(
                rec=_rec_to_dict(r),
                rationale=dict(r.rationale_json or {}),
                graded_outcome=(r.result if r.status == "settled" else None),
            )
            for r in recs
        ]
