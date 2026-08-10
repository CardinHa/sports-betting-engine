from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import (
    Bout,
    EvaluationRun,
    Fighter,
    Game,
    Parlay,
    ParlayLeg,
    Recommendation,
)
from sbx.data.schema import (
    CalibrationPoint as CalibrationPointModel,
)
from sbx.evaluation.grader import GradeResult, grade_recommendations
from sbx.evaluation.metrics import (
    CalibrationBin,
    HitRateRow,
    RoiResult,
    brier_score,
    hit_rate_breakdown,
    reliability_curve,
    roi_flat,
    roi_tiered,
)
from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
    parlay_correlation_flags,
    parlay_hit_rate_by_legs,
    parlay_payout_analysis,
    parlay_prob_analysis,
    parlay_reliability_curve,
    parlay_roi_flat,
    parlay_roi_tiered,
)


@dataclass
class EvaluationReport:
    date_from: date
    date_to: date
    grade_result: GradeResult
    brier: float
    hit_rates: list[HitRateRow]
    roi_flat: RoiResult
    roi_tiered: RoiResult
    calibration: list[CalibrationBin]
    parlay_hit_rates: list[ParlayHitRateRow] = field(default_factory=list)
    parlay_payouts: list[ParlayPayoutRow] = field(default_factory=list)
    parlay_probs: list[ParlayProbRow] = field(default_factory=list)
    parlay_corr_flags: list[CorrFlag] = field(default_factory=list)
    parlay_calibration: list[CalibrationBin] = field(default_factory=list)
    parlay_roi_flat: RoiResult = field(
        default_factory=lambda: RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    )
    parlay_roi_tiered: RoiResult = field(
        default_factory=lambda: RoiResult(total_staked=0.0, total_returned=0.0, roi_pct=0.0)
    )


def build_evaluation_report(
    date_from: date,
    date_to: date,
    model_version: str | None = None,
) -> EvaluationReport:
    from sbx.evaluation.parlay_grader import grade_parlays
    grade_recommendations(date_from, date_to)
    grade_parlays(date_from, date_to)

    start_dt = datetime(date_from.year, date_from.month, date_from.day, tzinfo=UTC)
    end_dt = datetime(date_to.year, date_to.month, date_to.day, tzinfo=UTC) + timedelta(days=1)

    with session_scope() as s:
        stmt = s.query(Recommendation).join(Game, Recommendation.game_id == Game.id).filter(
            Game.start_time_utc >= start_dt,
            Game.start_time_utc < end_dt,
            Recommendation.result.isnot(None),
        )
        if model_version:
            stmt = stmt.filter(Recommendation.model_version == model_version)
        recs_orm = stmt.all()

        rec_dicts = [
            {
                "model_prob": r.model_prob,
                "result": r.result,
                "market": r.market,
                "tier": r.tier,
                "suggested_units": r.suggested_units,
                "price_american": r.price_american,
                "status": r.status,
                "model_version": r.model_version,
            }
            for r in recs_orm
        ]

        b = brier_score(rec_dicts)
        hr_market = hit_rate_breakdown(rec_dicts, "market")
        hr_tier = hit_rate_breakdown(rec_dicts, "tier")
        hit_rates = hr_market + hr_tier
        rf = roi_flat(rec_dicts)
        rt = roi_tiered(rec_dicts)
        cal = reliability_curve(rec_dicts, n_bins=10)

        parlay_orm = (
            s.query(Parlay)
            .join(ParlayLeg, ParlayLeg.parlay_id == Parlay.id)
            .join(Recommendation, Recommendation.id == ParlayLeg.recommendation_id)
            .join(Game, Game.id == Recommendation.game_id)
            .filter(
                Game.start_time_utc >= start_dt,
                Game.start_time_utc < end_dt,
                Parlay.result.isnot(None),
            )
            .distinct()
            .all()
        )
        parlay_dicts = [
            {
                "id": p.id,
                "num_legs": p.num_legs,
                "template": p.template,
                "result": p.result,
                "status": p.status,
                "joint_prob": p.joint_prob,
                "market_joint_prob": p.market_joint_prob,
                "corr_adjustment": p.corr_adjustment,
                "payout_decimal": p.payout_decimal,
                "suggested_units": p.suggested_units,
                "suggested_stake": p.suggested_stake,
                "realized_units": p.realized_units or 0.0,
                "realized_payout": p.realized_payout or 0.0,
            }
            for p in parlay_orm
        ]

        p_hr = parlay_hit_rate_by_legs(parlay_dicts)
        p_pay = parlay_payout_analysis(parlay_dicts)
        p_prob = parlay_prob_analysis(parlay_dicts)
        p_corr = parlay_correlation_flags(parlay_dicts)
        p_cal = parlay_reliability_curve(parlay_dicts, n_bins=10)
        p_rf = parlay_roi_flat(parlay_dicts)
        p_rt = parlay_roi_tiered(parlay_dicts)

        now = datetime.now(tz=UTC)
        total_recs = len(rec_dicts)
        total_graded = sum(1 for r in rec_dicts if r["result"] is not None)
        overall_hr = sum(1 for r in rec_dicts if r["result"] == "hit" and r["status"] == "settled")
        settled_count = sum(1 for r in rec_dicts if r["status"] == "settled")

        run = EvaluationRun(
            sport="MLB",
            date_from=start_dt,
            date_to=end_dt,
            model_version=model_version,
            total_recs=total_recs,
            total_graded=total_graded,
            brier_score=round(b, 6),
            hit_rate=round(overall_hr / settled_count, 4) if settled_count > 0 else None,
            roi_flat=rf.roi_pct,
            roi_tiered=rt.roi_pct,
            metrics_json={
                "hit_rates_market": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_market],
                "hit_rates_tier": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_tier],
                "parlay_roi_flat": {
                    "total_staked": p_rf.total_staked,
                    "total_returned": p_rf.total_returned,
                    "roi_pct": p_rf.roi_pct,
                },
                "parlay_roi_tiered": {
                    "total_staked": p_rt.total_staked,
                    "total_returned": p_rt.total_returned,
                    "roi_pct": p_rt.roi_pct,
                },
                "parlay_calibration": [
                    {
                        "bin_lower": b.bin_lower,
                        "bin_upper": b.bin_upper,
                        "mean_predicted": b.mean_predicted,
                        "mean_observed": b.mean_observed,
                        "count": b.count,
                    }
                    for b in p_cal
                ],
                "parlay_hit_rates": [
                    {"num_legs": r.num_legs, "total": r.total, "hits": r.hits, "rate": r.rate}
                    for r in p_hr
                ],
            },
            created_at_utc=now,
        )
        s.add(run)
        s.flush()

        for cb in cal:
            s.add(CalibrationPointModel(
                eval_run_id=run.id,
                bin_lower=cb.bin_lower,
                bin_upper=cb.bin_upper,
                mean_predicted=cb.mean_predicted,
                mean_observed=cb.mean_observed,
                count=cb.count,
            ))

    gr = GradeResult(
        total=len(rec_dicts),
        hits=sum(1 for r in rec_dicts if r["result"] == "hit"),
        misses=sum(1 for r in rec_dicts if r["result"] == "miss"),
        pushes=sum(1 for r in rec_dicts if r["result"] == "push"),
        voids=sum(1 for r in rec_dicts if r["result"] == "void"),
    )

    return EvaluationReport(
        date_from=date_from,
        date_to=date_to,
        grade_result=gr,
        brier=b,
        hit_rates=hit_rates,
        roi_flat=rf,
        roi_tiered=rt,
        calibration=cal,
        parlay_hit_rates=p_hr,
        parlay_payouts=p_pay,
        parlay_probs=p_prob,
        parlay_corr_flags=p_corr,
        parlay_calibration=p_cal,
        parlay_roi_flat=p_rf,
        parlay_roi_tiered=p_rt,
    )


@dataclass
class UfcEvaluationReport:
    date_from: date
    date_to: date
    total_recs: int
    settled: int
    hits: int
    hit_rate: float
    brier: float
    roi_flat: RoiResult
    roi_tiered: RoiResult
    by_tier: list[HitRateRow]
    by_weight_class: list[HitRateRow]
    calibration: list[CalibrationBin]


def build_ufc_evaluation_report(
    date_from: date,
    date_to: date,
    model_version: str | None = None,
) -> UfcEvaluationReport:
    """Grade UFC recommendations in range, then aggregate calibration + ROI.

    Mirrors build_evaluation_report (MLB) but for singles-only UFC markets:
    no parlay section, and the hit-rate breakdown is by tier and weight class.
    Weight class isn't stored on the Recommendation, so each rec is matched
    back to its Bout through the fighter names recorded in rationale_json —
    the same resolution the UFC grader uses.
    """
    from sbx.evaluation.ufc_grader import grade_ufc_recommendations, resolve_fighter_id

    grade_ufc_recommendations(date_from, date_to)

    start_dt = datetime(date_from.year, date_from.month, date_from.day, tzinfo=UTC)
    end_dt = datetime(date_to.year, date_to.month, date_to.day, tzinfo=UTC) + timedelta(days=1)

    with session_scope() as s:
        stmt = (
            select(Recommendation)
            .join(Game, Recommendation.game_id == Game.id)
            .where(
                Recommendation.sport == "UFC",
                Recommendation.result.isnot(None),
                Game.start_time_utc >= start_dt,
                Game.start_time_utc < end_dt,
            )
        )
        if model_version:
            stmt = stmt.where(Recommendation.model_version == model_version)
        recs_orm = list(s.scalars(stmt))

        name_map = {
            f.name.lower().strip(): f.id for f in s.scalars(select(Fighter))
        }
        bout_weight_classes: dict[frozenset[int], str | None] = {
            frozenset({b.fighter_a_id, b.fighter_b_id}): b.weight_class
            for b in s.scalars(select(Bout).where(
                Bout.event_date >= start_dt - timedelta(days=3),
                Bout.event_date < end_dt + timedelta(days=3),
            ))
        }

        def _weight_class(rec: Recommendation) -> str | None:
            rationale = rec.rationale_json or {}
            fa = rationale.get("fighter_a")
            fb = rationale.get("fighter_b")
            if not fa or not fb:
                return None
            fa_id = resolve_fighter_id(fa, name_map)
            fb_id = resolve_fighter_id(fb, name_map)
            if fa_id is None or fb_id is None:
                return None
            return bout_weight_classes.get(frozenset({fa_id, fb_id}))

        rec_dicts = [
            {
                "model_prob": r.model_prob,
                "result": r.result,
                "market": r.market,
                "tier": r.tier,
                "suggested_units": r.suggested_units,
                "price_american": r.price_american,
                "status": r.status,
                "model_version": r.model_version,
                "weight_class": _weight_class(r),
            }
            for r in recs_orm
        ]

        b = brier_score(rec_dicts)
        by_tier = hit_rate_breakdown(rec_dicts, "tier")
        by_weight_class = hit_rate_breakdown(rec_dicts, "weight_class")
        rf = roi_flat(rec_dicts)
        rt = roi_tiered(rec_dicts)
        cal = reliability_curve(rec_dicts, n_bins=10)

        settled = sum(1 for r in rec_dicts if r["status"] == "settled")
        hits = sum(
            1 for r in rec_dicts
            if r["status"] == "settled" and r["result"] == "hit"
        )
        hit_rate = hits / settled if settled > 0 else 0.0

        run = EvaluationRun(
            sport="UFC",
            date_from=start_dt,
            date_to=end_dt,
            model_version=model_version,
            total_recs=len(rec_dicts),
            total_graded=sum(1 for r in rec_dicts if r["result"] is not None),
            brier_score=round(b, 6),
            hit_rate=round(hit_rate, 4) if settled > 0 else None,
            roi_flat=rf.roi_pct,
            roi_tiered=rt.roi_pct,
            metrics_json={
                "hit_rates_tier": [
                    {"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate}
                    for r in by_tier
                ],
                "hit_rates_weight_class": [
                    {"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate}
                    for r in by_weight_class
                ],
            },
            created_at_utc=datetime.now(tz=UTC),
        )
        s.add(run)
        s.flush()

        for cb in cal:
            s.add(CalibrationPointModel(
                eval_run_id=run.id,
                bin_lower=cb.bin_lower,
                bin_upper=cb.bin_upper,
                mean_predicted=cb.mean_predicted,
                mean_observed=cb.mean_observed,
                count=cb.count,
            ))

    return UfcEvaluationReport(
        date_from=date_from,
        date_to=date_to,
        total_recs=len(rec_dicts),
        settled=settled,
        hits=hits,
        hit_rate=hit_rate,
        brier=b,
        roi_flat=rf,
        roi_tiered=rt,
        by_tier=by_tier,
        by_weight_class=by_weight_class,
        calibration=cal,
    )
