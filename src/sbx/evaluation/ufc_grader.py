"""UFC recommendation grader.

Matches proposed UFC Recommendations to BoutResult records by fighter name,
then grades each recommended side as hit / miss / void.

Grading rules (moneyline only):
  - winner_id == recommended fighter → hit
  - winner_id == opponent           → miss
  - winner_id is None (NC/DQ)       → void
  - no BoutResult found yet         → skip (fight not complete)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from difflib import get_close_matches

from sqlalchemy import select

from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.schema import Bout, BoutResult, Fighter, Game, Recommendation
from sbx.edge.odds import american_to_decimal

log = get_logger(__name__)


@dataclass
class UfcGradeResult:
    total: int = 0
    hits: int = 0
    misses: int = 0
    voids: int = 0
    skipped: int = 0


def resolve_fighter_id(name: str, name_map: dict[str, int]) -> int | None:
    """Resolve a fighter name to an id, tolerating minor spelling variation.

    Also used by the evaluation report to match recommendations back to bouts.
    """
    key = name.lower().strip()
    if key in name_map:
        return name_map[key]
    candidates = get_close_matches(key, name_map.keys(), n=1, cutoff=0.85)
    return name_map[candidates[0]] if candidates else None


def grade_ufc_recommendations(date_from: date, date_to: date) -> UfcGradeResult:
    result = UfcGradeResult()
    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=UTC)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=UTC) + timedelta(days=1)
    now = datetime.now(tz=UTC)

    with session_scope() as s:
        # Fighter name lookup
        fighters = list(s.scalars(select(Fighter)))
        name_map = {f.name.lower().strip(): f.id for f in fighters}

        # All proposed UFC recs in range
        recs = list(s.scalars(
            select(Recommendation)
            .join(Game, Recommendation.game_id == Game.id)
            .where(
                Recommendation.sport == "UFC",
                Recommendation.status == "proposed",
                Game.start_time_utc >= start,
                Game.start_time_utc < end,
            )
        ))

        if not recs:
            return result

        # Pre-load all bouts + results for efficiency
        bout_results: dict[int, BoutResult] = {
            br.bout_id: br for br in s.scalars(select(BoutResult))
        }
        bouts: list[Bout] = list(s.scalars(
            select(Bout).where(
                Bout.status == "completed",
                Bout.event_date >= start - timedelta(days=3),
                Bout.event_date < end + timedelta(days=3),
            )
        ))

        for rec in recs:
            game = s.get(Game, rec.game_id)
            if game is None:
                result.skipped += 1
                continue

            # Fighter names from rationale_json (set at recommendation time)
            rationale = rec.rationale_json or {}
            fa_name = rationale.get("fighter_a") or game.home_team
            fb_name = rationale.get("fighter_b") or game.away_team

            fa_id = resolve_fighter_id(fa_name, name_map)
            fb_id = resolve_fighter_id(fb_name, name_map)

            if fa_id is None or fb_id is None:
                log.warning(
                    "ufc_grade_name_match_failed",
                    fighter_a=fa_name, fighter_b=fb_name,
                )
                result.skipped += 1
                continue

            # Find the bout matching these two fighters
            matched_bout: Bout | None = None
            for b in bouts:
                pair = {b.fighter_a_id, b.fighter_b_id}
                if pair == {fa_id, fb_id}:
                    matched_bout = b
                    break

            if matched_bout is None:
                # Bout not complete yet
                result.skipped += 1
                continue

            br = bout_results.get(matched_bout.id)
            if br is None:
                result.skipped += 1
                continue

            # Grade based on market type
            if rec.market == "goes_the_distance":
                method = (br.method or "").upper()
                is_nc = br.winner_id is None or method in ("NC", "DQ") or method.startswith("OVERTURNED")
                if is_nc:
                    outcome = "void"
                elif method == "DEC":
                    outcome = "hit" if rec.side == "yes" else "miss"
                else:
                    # KO/TKO or SUB = finish = "no" wins
                    outcome = "hit" if rec.side == "no" else "miss"
            else:
                # Moneyline grading
                recommended_fighter_id = fa_id if rec.side == "home" else fb_id
                if br.winner_id is None:
                    outcome = "void"
                elif br.winner_id == recommended_fighter_id:
                    outcome = "hit"
                else:
                    outcome = "miss"

            rec.result = outcome
            rec.graded_at_utc = now

            if outcome == "hit":
                decimal_odds = american_to_decimal(rec.price_american)
                rec.realized_units = round(rec.suggested_units * (decimal_odds - 1.0), 4)
                result.hits += 1
            elif outcome == "miss":
                rec.realized_units = -rec.suggested_units
                result.misses += 1
            else:
                rec.realized_units = 0.0
                result.voids += 1

            rec.status = "settled"
            result.total += 1

    log.info(
        "ufc_grade_complete",
        total=result.total,
        hits=result.hits,
        misses=result.misses,
        voids=result.voids,
        skipped=result.skipped,
    )

    if result.total > 0:
        try:
            from sbx.features.elo import compute_all_elo
            compute_all_elo(verbose=False)
            log.info("ufc_elo_recomputed_after_grading", graded=result.total)
        except Exception as exc:
            log.warning("ufc_elo_recompute_failed", error=str(exc))

        try:
            from sbx.core.config import get_settings
            from sbx.evaluation.retrain_trigger import maybe_retrain
            from sbx.pipelines.recommend_ufc import _UFC_MODEL_VERSION
            s_cfg = get_settings()
            maybe_retrain(
                "UFC", _UFC_MODEL_VERSION,
                threshold=s_cfg.retrain_threshold_ufc,
                auto=s_cfg.auto_retrain,
            )
        except Exception as exc:
            log.warning("ufc_retrain_check_failed", error=str(exc))

    return result
