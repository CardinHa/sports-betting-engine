"""Auto-retrain trigger.

After each grading run, checks whether enough new picks have been graded
since the model's training cutoff to warrant a retrain.  When triggered:
  - Always logs a structured event (`retrain_needed`)
  - If `auto=True`, fires the training function directly

Training cutoff is read from `metadata.json` → `train_date_to`.
New-pick count = settled recommendations with `graded_at_utc` after cutoff.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timezone

from sqlalchemy import func, select

from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.schema import Recommendation
from sbx.models.registry import _MODELS_DIR

log = get_logger(__name__)


@dataclass
class RetrainCheck:
    sport: str
    model_version: str
    train_cutoff: date | None
    new_graded: int
    threshold: int
    triggered: bool


def _load_train_cutoff(model_version: str) -> date | None:
    meta_path = _MODELS_DIR / model_version / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        mm = meta.get("moneyline_metrics", {})
        raw = (mm.get("train_date_to") or meta.get("train_date_to")
               or meta.get("train_end_date") or mm.get("train_end_date"))
        return date.fromisoformat(raw) if raw else None
    except Exception:
        return None


def check_retrain_needed(
    sport: str,
    model_version: str,
    threshold: int,
) -> RetrainCheck:
    cutoff = _load_train_cutoff(model_version)
    if cutoff is None:
        return RetrainCheck(
            sport=sport, model_version=model_version,
            train_cutoff=None, new_graded=0,
            threshold=threshold, triggered=False,
        )

    cutoff_dt = datetime(cutoff.year, cutoff.month, cutoff.day, tzinfo=timezone.utc)

    with session_scope() as s:
        new_graded = s.scalar(
            select(func.count(Recommendation.id)).where(
                Recommendation.model_version == model_version,
                Recommendation.sport == sport,
                Recommendation.status == "settled",
                Recommendation.result.in_(["hit", "miss"]),
                Recommendation.graded_at_utc > cutoff_dt,
            )
        ) or 0

    triggered = new_graded >= threshold
    return RetrainCheck(
        sport=sport, model_version=model_version,
        train_cutoff=cutoff, new_graded=new_graded,
        threshold=threshold, triggered=triggered,
    )


def maybe_retrain(
    sport: str,
    model_version: str,
    threshold: int,
    auto: bool = False,
) -> RetrainCheck:
    """Check and optionally execute retrain.  Returns the check result."""
    check = check_retrain_needed(sport, model_version, threshold)
    if not check.triggered:
        return check

    log.warning(
        "retrain_needed",
        sport=sport,
        model_version=model_version,
        new_graded=check.new_graded,
        threshold=threshold,
        train_cutoff=str(check.train_cutoff),
        auto=auto,
    )

    if not auto:
        return check

    # Fire retrain for the appropriate sport
    cutoff = check.train_cutoff
    today = datetime.now(tz=timezone.utc).date()
    new_version = f"{sport.lower()}-auto-{today.isoformat()}"

    try:
        if sport == "UFC":
            from sbx.train.ufc_train import train_ufc_lgbm, train_ufc_mov_lgbm
            result = train_ufc_lgbm(cutoff, today, new_version, force_promote=False)
            if result.promoted:
                try:
                    train_ufc_mov_lgbm(cutoff, today, new_version, force_promote=False)
                except Exception as e:
                    log.warning("auto_retrain_mov_failed", error=str(e))
        else:
            from sbx.train.walk_forward import train_mlb_lgbm
            result = train_mlb_lgbm(cutoff, today, new_version, force_promote=False)

        if result.promoted:
            log.info("auto_retrain_complete", sport=sport, new_version=new_version)
        else:
            log.warning("auto_retrain_promotion_failed", sport=sport, failures=result.promotion_failures)
    except Exception as e:
        log.error("auto_retrain_failed", sport=sport, error=str(e))

    return check
