from datetime import date

from freezegun import freeze_time

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Parlay, ParlayLeg
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


@freeze_time("2026-04-17 12:00:00")
def test_parlay_pipeline_produces_parlays(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'pl.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    result = build_parlays_for_date(d)

    assert result.candidates_considered > 0
    assert result.parlays_persisted >= 0
    with session_scope() as s:
        count = s.query(Parlay).count()
    assert count == result.parlays_persisted


@freeze_time("2026-04-17 12:00:00")
def test_parlay_pipeline_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'pl.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    monkeypatch.setenv("SBX_PARLAY_MAX_MODEL_MARKET_GAP", "1.0")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    with session_scope() as s:
        first = s.query(Parlay).count()
        first_legs = s.query(ParlayLeg).count()

    build_parlays_for_date(d)
    with session_scope() as s:
        second = s.query(Parlay).count()
        second_legs = s.query(ParlayLeg).count()

    assert second == first, f"parlays should not duplicate: {first} -> {second}"
    assert second_legs == first_legs, f"parlay legs should not duplicate: {first_legs} -> {second_legs}"


@freeze_time("2026-04-17 12:00:00")
def test_recommend_rerun_clears_old_parlays(tmp_path, monkeypatch):
    """When recommend runs again, stale ungraded parlays referencing replaced recs must be cleared."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'pl.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    monkeypatch.setenv("SBX_PARLAY_MAX_MODEL_MARKET_GAP", "1.0")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    with session_scope() as s:
        first_parlays = s.query(Parlay).count()
    assert first_parlays > 0

    recommend_mlb_day(d)
    with session_scope() as s:
        after = s.query(Parlay).count()
        orphaned_legs = s.query(ParlayLeg).count()
    assert after == 0, f"rerunning recommend should clear ungraded parlays: {first_parlays} -> {after}"
    assert orphaned_legs == 0, "no orphan legs should remain"
