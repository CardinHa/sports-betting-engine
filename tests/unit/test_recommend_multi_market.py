from datetime import date

from freezegun import freeze_time

from sbx.data.db import reset_engine_for_tests, migrate, session_scope
from sbx.data.schema import Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers

# Mock games start 19:10-21:10 UTC on the requested date; recommend_mlb_day
# now skips already-started games on rerun, so freeze "now" to before any
# game's start time for these fixed-date tests.


@freeze_time("2026-04-17 12:00:00")
def test_recommend_emits_ml_both_sides_and_totals(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'t.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        recs = s.query(Recommendation).all()
        markets = {(r.market, r.side) for r in recs}
        assert ("moneyline", "home") in markets
        assert ("moneyline", "away") in markets
        assert ("total", "over") in markets
        assert ("total", "under") in markets


@freeze_time("2026-04-17 12:00:00")
def test_at_most_one_approved_rec_per_game(tmp_path, monkeypatch):
    """No game should have more than one proposed rec."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path / 't.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        proposed = s.query(Recommendation).filter_by(status="proposed").all()
        game_ids = [r.game_id for r in proposed]
        assert len(game_ids) == len(set(game_ids)), (
            f"Multiple proposed recs for same game: {game_ids}"
        )


@freeze_time("2026-04-17 12:00:00")
def test_dedup_keeps_highest_edge_pick(tmp_path, monkeypatch):
    """When two picks from the same game are both gate-approved, the higher-edge
    one is stored and the other is stamped as a same-game dedup loser.

    Note: a gate-*rejected* rec (never approved) is allowed to have a higher
    raw edge than the approved winner — sanity-rejected recs are excluded
    from the dedup comparison entirely (see recommend_mlb.py fix for
    same-game dedup), so we only compare edges among dedup losers.
    """
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path / 't.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        proposed = s.query(Recommendation).filter_by(status="proposed").all()
        rejected = s.query(Recommendation).filter_by(status="rejected").all()

    dedup_loser_edges_by_game: dict[int, list] = {}
    for r in rejected:
        if (r.rationale_json or {}).get("gate_reason") == "same_game_dedup_loser":
            dedup_loser_edges_by_game.setdefault(r.game_id, []).append(r.edge)

    for p in proposed:
        competing_edges = dedup_loser_edges_by_game.get(p.game_id, [])
        for competing_edge in competing_edges:
            assert p.edge >= competing_edge, (
                f"game {p.game_id}: proposed edge {p.edge} < dedup-loser edge {competing_edge}"
            )


@freeze_time("2026-04-17 12:00:00")
def test_same_game_dedup_loser_is_stamped_not_none(tmp_path, monkeypatch):
    """Approved-but-dedup-losing recs must get gate_reason='same_game_dedup_loser',
    not a None/missing reason (previously they were rejected with no reason)."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path / 't.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        proposed_game_ids = {r.game_id for r in s.query(Recommendation).filter_by(status="proposed").all()}
        rejected = s.query(Recommendation).filter_by(status="rejected").all()

    # Any rejected rec belonging to a game that has an approved pick, sharing
    # that game's market family, should have an explicit gate_reason — never
    # a silently-missing one.
    for r in rejected:
        if r.game_id in proposed_game_ids:
            assert (r.rationale_json or {}).get("gate_reason") is not None
