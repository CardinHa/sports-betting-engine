from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import Game, Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


def test_recommend_mlb_day_produces_recs():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    result = recommend_mlb_day(date(2026, 4, 17))
    assert result.total_evaluated >= 1
    with session_scope() as s:
        recs = s.query(Recommendation).all()
        for r in recs:
            assert r.tier in ("Very High", "High", "Moderate", "Low", "Pass")
            assert r.suggested_units >= 0
            assert 0 < r.model_prob < 1
            assert r.status in ("proposed", "rejected")


def test_recommend_mlb_day_is_idempotent():
    migrate()
    register_default_providers()
    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    with session_scope() as s:
        first = s.query(Recommendation).count()
    assert first > 0
    recommend_mlb_day(d)
    with session_scope() as s:
        second = s.query(Recommendation).count()
    assert second == first, f"recommend should be idempotent: {first} -> {second}"


def test_recommend_uses_stored_odds_when_live_returns_nothing(monkeypatch):
    from sbx.providers import base as providers_base

    migrate()
    register_default_providers()
    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    with session_scope() as s:
        odds_count = s.query(__import__("sbx.data.schema", fromlist=["Odds"]).Odds).count()
    assert odds_count > 0, "ingest must store odds for this test to be meaningful"

    class _EmptyOddsProvider:
        def fetch_odds(self, games):
            return {}

    providers_base.provider_registry.register("odds", "MLB", _EmptyOddsProvider())

    result = recommend_mlb_day(d)
    with session_scope() as s:
        recs = s.query(Recommendation).count()
    assert recs > 0, (
        f"recommend should use DB-stored odds when live API returns nothing, got {recs} recs "
        f"(evaluated={result.total_evaluated})"
    )


def test_recommend_picks_up_late_posting_odds_on_rerun():
    """Evening pass adds recs for a game whose odds weren't posted at afternoon time.

    Simulates the gap the DailyEvening scheduled task is designed to plug:
    afternoon ingest at 16:00 misses late-start games whose odds haven't posted,
    evening ingest at 18:00 catches them, and the rerun must produce recs.
    """
    from sbx.providers import base as providers_base
    from sbx.providers.mock.mock_odds import MockOddsProvider as _MockOdds
    from sbx.providers.mock.mock_schedule import MockScheduleProvider as _MockSched

    migrate()
    d = date(2026, 4, 18)

    late_ext_id = _MockSched().fetch_schedule(d)[0].ext_id

    class _AfternoonOdds:
        """Live provider at afternoon-pass time: odds not posted yet for late game."""
        def fetch_odds(self, games):
            full = _MockOdds().fetch_odds(games)
            full.pop(late_ext_id, None)
            return full

    register_default_providers()
    providers_base.provider_registry.register("odds", "MLB", _AfternoonOdds())

    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        late_game = s.query(Game).filter(Game.ext_id == late_ext_id).first()
        assert late_game is not None, "schedule ingest should have stored the late game"
        recs_before = s.query(Recommendation).filter(
            Recommendation.game_id == late_game.id
        ).count()
    assert recs_before == 0, (
        f"afternoon pass: late game has no odds, expected 0 recs, got {recs_before}"
    )

    providers_base.provider_registry.register("odds", "MLB", _MockOdds())
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        late_game = s.query(Game).filter(Game.ext_id == late_ext_id).first()
        recs_after = s.query(Recommendation).filter(
            Recommendation.game_id == late_game.id
        ).count()
    assert recs_after > 0, (
        f"evening pass: odds now posted for late game, expected recs, got {recs_after}"
    )


def test_recommend_skips_combos_with_graded_recs():
    """Re-running recommend after grading must not create duplicate recs.

    Historical bug: delete_ungraded_recs_for_date kept graded recs (correct),
    but the rest of the pipeline still emitted fresh recs for the same combos,
    so each rerun stacked another copy of every settled pick.
    """
    from datetime import datetime, timezone

    from sbx.data.schema import Recommendation as Rec

    migrate()
    register_default_providers()
    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    # Mark every rec from the first run as graded so each combo is "locked".
    with session_scope() as s:
        first_recs = s.query(Rec).all()
        for r in first_recs:
            r.result = "hit"
            r.realized_units = 1.0
            r.graded_at_utc = datetime.now(tz=timezone.utc)
            r.status = "settled"
        first_count = len(first_recs)

    recommend_mlb_day(d)

    with session_scope() as s:
        total = s.query(Rec).count()
    assert total == first_count, (
        f"recommend rerun must not create duplicates of graded combos: {first_count} -> {total}"
    )


def test_recommend_mlb_day_preserves_graded_recs():
    from datetime import datetime, timezone

    migrate()
    register_default_providers()
    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        first = s.query(Recommendation).all()
        first_id = first[0].id
        first[0].result = "hit"
        first[0].realized_units = 1.0
        first[0].graded_at_utc = datetime.now(tz=timezone.utc)
        first_count = len(first)

    recommend_mlb_day(d)

    with session_scope() as s:
        graded = s.get(Recommendation, first_id)
        assert graded is not None, "graded rec was deleted on rerun"
        assert graded.result == "hit"
        total = s.query(Recommendation).count()
    assert total >= first_count, "rerun should not lose graded data"
