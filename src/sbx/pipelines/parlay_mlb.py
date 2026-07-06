from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from sbx.core.config import get_settings
from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.repo import (
    delete_ungraded_parlays_for_date,
    insert_parlay,
    list_approved_recs_for_date,
)
from sbx.parlay.builder import LegCandidate, ParlayTemplate, build_parlays
from sbx.parlay.correlation import CorrelationTable
from sbx.parlay.filter import FilterConfig, apply_filters
from sbx.risk.units import parlay_units

log = get_logger(__name__)
_MODEL_VERSION = "wave2b-parlay-v1"


@dataclass
class ParlayPipelineResult:
    candidates_considered: int = 0
    filtered_out: int = 0
    parlays_persisted: int = 0
    errors: list[str] = field(default_factory=list)


def _tier_from_confidence(conf: float) -> str:
    s = get_settings()
    if conf >= s.tier_very_high:
        return "Very High"
    if conf >= s.tier_high:
        return "High"
    if conf >= s.tier_moderate:
        return "Moderate"
    if conf >= s.tier_low:
        return "Low"
    return "Pass"


def build_parlays_for_date(on_date: date) -> ParlayPipelineResult:
    result = ParlayPipelineResult()
    s_cfg = get_settings()
    table = CorrelationTable.load_default()
    now = datetime.now(tz=UTC)

    with session_scope() as s:
        recs = list_approved_recs_for_date(s, on_date, sport="MLB")
        if not recs:
            log.info("parlay_no_recs", date=on_date.isoformat())
            return result

        cleared = delete_ungraded_parlays_for_date(
            s, on_date=on_date, sport="MLB", model_version=_MODEL_VERSION,
        )
        if cleared:
            log.info("parlay_cleared_stale", date=on_date.isoformat(), cleared=cleared)

        legs = [
            LegCandidate(
                recommendation_id=r.id, game_id=r.game_id,
                market=r.market, side=r.side, line=r.line,
                model_prob=r.model_prob, price_american=r.price_american,
                tier=r.tier, confidence=r.confidence,
                fair_prob=r.market_prob or 0.0,
            )
            for r in recs
        ]

        candidates = build_parlays(
            legs,
            templates=[ParlayTemplate.CONSERVATIVE, ParlayTemplate.BALANCED, ParlayTemplate.AGGRESSIVE],
            table=table,
        )
        result.candidates_considered = len(candidates)

        cfg = FilterConfig(
            min_joint_ev=s_cfg.parlay_min_joint_ev,
            max_pairwise_corr=s_cfg.parlay_max_pairwise_corr,
            min_joint_prob=s_cfg.parlay_min_joint_prob,
            max_model_market_gap=s_cfg.parlay_max_model_market_gap,
        )
        kept = apply_filters(candidates, cfg=cfg, table=table)
        result.filtered_out = len(candidates) - len(kept)

        for cand in kept:
            tier = _tier_from_confidence(cand.confidence)
            units = parlay_units(tier=tier, edge=max(0.0, cand.ev))
            if units <= 0:
                result.filtered_out += 1
                continue
            stake = units * s_cfg.unit_size
            insert_parlay(
                s, candidate=cand,
                suggested_units=units,
                suggested_stake=stake,
                tier=tier,
                model_version=_MODEL_VERSION,
                created_at_utc=now,
            )
            result.parlays_persisted += 1

    log.info(
        "parlay_pipeline_complete",
        considered=result.candidates_considered,
        filtered=result.filtered_out,
        persisted=result.parlays_persisted,
    )
    return result
