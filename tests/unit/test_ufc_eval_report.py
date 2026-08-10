from datetime import UTC, date, datetime

from sbx.data.db import migrate, session_scope
from sbx.data.schema import (
    Bout,
    BoutResult,
    CalibrationPoint,
    EvaluationRun,
    Fighter,
    Game,
    Recommendation,
)
from sbx.evaluation.report import build_ufc_evaluation_report
from sbx.reporting.formatter import format_ufc_evaluation_text

_EVENT_DATE = datetime(2026, 6, 13, 22, 0, tzinfo=UTC)


def _seed_completed_bout_with_rec(*, winner: str) -> None:
    """One completed lightweight bout (A vs B) with a proposed moneyline rec
    on fighter A. `winner` selects which fighter the BoutResult records."""
    with session_scope() as s:
        fa = Fighter(ext_id="f-a", name="Alan Alpha")
        fb = Fighter(ext_id="f-b", name="Bob Bravo")
        s.add_all([fa, fb])
        s.flush()

        bout = Bout(
            ext_id="bout-1", event_name="UFC Test Night",
            event_date=_EVENT_DATE,
            fighter_a_id=fa.id, fighter_b_id=fb.id,
            weight_class="Lightweight", status="completed",
        )
        s.add(bout)
        s.flush()
        s.add(BoutResult(
            bout_id=bout.id,
            winner_id=fa.id if winner == "a" else fb.id,
            method="DEC",
        ))

        game = Game(
            sport="UFC", ext_id="g-1",
            home_team="Alan Alpha", away_team="Bob Bravo",
            start_time_utc=_EVENT_DATE, status="completed", source="test",
        )
        s.add(game)
        s.flush()
        s.add(Recommendation(
            game_id=game.id, sport="UFC", market="moneyline", side="home",
            price_american=-150, model_prob=0.65, market_prob=0.60,
            edge=0.05, ev=0.04, kelly_fraction=0.05,
            suggested_units=1.0, suggested_stake=10.0,
            confidence=7.0, tier="B", risk_score=0.3,
            status="proposed", model_version="ufc_test_v1",
            rationale_json={"fighter_a": "Alan Alpha", "fighter_b": "Bob Bravo"},
            created_at_utc=_EVENT_DATE,
        ))


def test_build_ufc_evaluation_report_grades_and_aggregates():
    migrate()
    _seed_completed_bout_with_rec(winner="a")

    report = build_ufc_evaluation_report(date(2026, 6, 12), date(2026, 6, 15))

    assert report.total_recs == 1
    assert report.settled == 1
    assert report.hits == 1
    assert report.hit_rate == 1.0
    assert 0.0 <= report.brier <= 1.0
    assert report.roi_flat.total_staked == 1.0
    assert report.roi_flat.roi_pct > 0  # winning -150 favourite is ROI-positive

    assert [r.group for r in report.by_tier] == ["B"]
    assert [r.group for r in report.by_weight_class] == ["Lightweight"]
    assert report.by_weight_class[0].hits == 1

    with session_scope() as s:
        runs = s.query(EvaluationRun).filter(EvaluationRun.sport == "UFC").all()
        assert len(runs) == 1
        assert runs[0].hit_rate == 1.0
        assert s.query(CalibrationPoint).count() == 10


def test_build_ufc_evaluation_report_records_miss():
    migrate()
    _seed_completed_bout_with_rec(winner="b")

    report = build_ufc_evaluation_report(date(2026, 6, 12), date(2026, 6, 15))

    assert report.settled == 1
    assert report.hits == 0
    assert report.hit_rate == 0.0
    assert report.roi_flat.roi_pct == -100.0


def test_format_ufc_evaluation_text_renders():
    migrate()
    _seed_completed_bout_with_rec(winner="a")
    report = build_ufc_evaluation_report(date(2026, 6, 12), date(2026, 6, 15))

    text = format_ufc_evaluation_text(report)

    assert "UFC EVALUATION REPORT" in text
    assert "Lightweight" in text
    assert "BY TIER" in text


def test_format_ufc_evaluation_text_empty_range():
    migrate()
    report = build_ufc_evaluation_report(date(2026, 1, 1), date(2026, 1, 2))
    text = format_ufc_evaluation_text(report)
    assert "No settled UFC recommendations" in text
