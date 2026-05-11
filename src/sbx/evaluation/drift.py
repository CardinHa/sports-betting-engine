"""Model drift detection.

Compares the rolling live Brier score (last N graded picks) against
the model's held-out test-set Brier stored in metadata.json.

Status levels:
  ok              — live Brier within 20 % of test Brier
  warn            — 20-40 % degradation; consider scheduled retrain
  alert           — > 40 % degradation; retrain recommended immediately
  insufficient    — fewer than min_window graded picks available
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import desc, select

from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.schema import Recommendation

log = get_logger(__name__)

_MIN_WINDOW = 10  # won't report until at least this many picks are graded


@dataclass
class DriftReport:
    sport: str
    model_version: str
    test_brier: float
    live_brier: float
    n_live: int
    delta_pct: float          # positive = degradation, negative = improvement
    status: str               # ok | warn | alert | insufficient
    window: int


def _load_test_brier(model_version: str) -> float | None:
    meta_path = Path("models") / model_version / "metadata.json"
    if not meta_path.exists():
        return None
    try:
        meta = json.loads(meta_path.read_text())
        return meta.get("moneyline_metrics", {}).get("brier_score")
    except Exception:
        return None


def check_model_drift(
    model_version: str,
    sport: str = "MLB",
    window: int = 30,
    warn_threshold: float = 0.20,
    alert_threshold: float = 0.40,
) -> DriftReport:
    """Compute live Brier on the last `window` graded picks and compare to test Brier."""
    test_brier = _load_test_brier(model_version)
    if test_brier is None:
        log.warning("drift_metadata_missing", model_version=model_version)
        return DriftReport(
            sport=sport, model_version=model_version,
            test_brier=0.0, live_brier=0.0, n_live=0,
            delta_pct=0.0, status="insufficient", window=window,
        )

    with session_scope() as s:
        rows = list(s.scalars(
            select(Recommendation)
            .where(
                Recommendation.model_version == model_version,
                Recommendation.sport == sport,
                Recommendation.status == "settled",
                Recommendation.result.in_(["hit", "miss"]),
            )
            .order_by(desc(Recommendation.graded_at_utc))
            .limit(window)
        ))

    n = len(rows)
    if n < _MIN_WINDOW:
        return DriftReport(
            sport=sport, model_version=model_version,
            test_brier=test_brier, live_brier=0.0, n_live=n,
            delta_pct=0.0, status="insufficient", window=window,
        )

    live_brier = sum(
        (r.model_prob - (1.0 if r.result == "hit" else 0.0)) ** 2
        for r in rows
    ) / n

    delta_pct = (live_brier - test_brier) / test_brier if test_brier > 0 else 0.0

    if delta_pct > alert_threshold:
        status = "alert"
    elif delta_pct > warn_threshold:
        status = "warn"
    else:
        status = "ok"

    log.info(
        "drift_check",
        sport=sport, model_version=model_version,
        test_brier=round(test_brier, 4), live_brier=round(live_brier, 4),
        delta_pct=round(delta_pct * 100, 1), n_live=n, status=status,
    )
    return DriftReport(
        sport=sport, model_version=model_version,
        test_brier=round(test_brier, 4),
        live_brier=round(live_brier, 4),
        n_live=n,
        delta_pct=round(delta_pct * 100, 1),
        status=status,
        window=window,
    )
