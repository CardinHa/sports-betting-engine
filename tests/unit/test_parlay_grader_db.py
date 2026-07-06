from datetime import date, datetime, timezone

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Game, Parlay, ParlayLeg, Recommendation
from sbx.edge.odds import american_to_decimal
from sbx.evaluation.parlay_grader import GradeParlaysResult, grade_parlays


def _seed_game_and_recs(
    s, *, game_idx: int, leg_outcomes: list[str], price_american: int = -150,
) -> tuple[int, list[int]]:
    """Create one Game plus one graded Recommendation per desired leg outcome.

    Each rec is pre-graded (result set) and status='settled' — simulating that
    grade_recommendations has already run. All legs share ``price_american``
    unless a per-leg override is more useful for the test (pass a single game
    per leg to vary prices, as the reduced-payout tests below do).
    """
    now = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    g = Game(
        sport="MLB", home_team=f"H{game_idx}", away_team=f"A{game_idx}",
        start_time_utc=now, status="scheduled", source="mock",
    )
    s.add(g); s.flush()
    rec_ids = []
    for outcome in leg_outcomes:
        r = Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=price_american, model_prob=0.6, market_prob=0.55,
            edge=0.05, ev=0.02, kelly_fraction=0.05,
            suggested_units=1.5, suggested_stake=15.0, confidence=72,
            tier="High", risk_score=0.3, status="settled",
            model_version="test", created_at_utc=now,
            result=outcome, realized_units=0.0, graded_at_utc=now,
        )
        s.add(r); s.flush()
        rec_ids.append(r.id)
    return g.id, rec_ids


def _seed_parlay(s, *, rec_ids: list[int], payout_decimal: float = 3.9,
                 suggested_units: float = 0.75, suggested_stake: float = 7.5) -> int:
    now = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    p = Parlay(
        sport="MLB", template="conservative", num_legs=len(rec_ids),
        joint_prob=0.37, market_joint_prob=0.35, corr_adjustment=0.02,
        payout_decimal=payout_decimal, suggested_units=suggested_units,
        suggested_stake=suggested_stake, confidence=72.0, tier="High",
        status="proposed", model_version="test", created_at_utc=now,
    )
    s.add(p); s.flush()
    for i, rid in enumerate(rec_ids):
        s.add(ParlayLeg(parlay_id=p.id, recommendation_id=rid, leg_order=i))
    s.flush()
    return p.id


def test_grade_parlays_all_hits_settles_hit(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'g.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        # two different games; each rec is a hit
        _, recs1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        _, recs2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["hit"])
        pid = _seed_parlay(s, rec_ids=recs1 + recs2, payout_decimal=3.9,
                           suggested_units=0.75, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert isinstance(result, GradeParlaysResult)
    assert result.total == 1
    assert result.hits == 1
    assert result.misses == 0

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "hit"
        assert p.status == "settled"
        assert p.realized_units == 0.75 * (3.9 - 1.0)
        assert p.realized_payout == 7.5 * 3.9
        assert p.graded_at_utc is not None


def test_grade_parlays_any_miss_settles_miss(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'m.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["miss"])
        pid = _seed_parlay(s, rec_ids=r1 + r2, suggested_units=0.75, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 1 and result.misses == 1

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "miss"
        assert p.realized_units == -0.75
        assert p.realized_payout == 0.0


def test_grade_parlays_unsettled_leg_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'u.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        # second leg's rec has result=None (not yet graded)
        now = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
        g = Game(sport="MLB", home_team="H2", away_team="A2",
                 start_time_utc=now, status="scheduled", source="mock")
        s.add(g); s.flush()
        r = Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-150, model_prob=0.6, market_prob=0.55,
            edge=0.05, ev=0.02, kelly_fraction=0.05,
            suggested_units=1.5, suggested_stake=15.0, confidence=72,
            tier="High", risk_score=0.3, status="proposed",
            model_version="test", created_at_utc=now, result=None,
        )
        s.add(r); s.flush()
        pid = _seed_parlay(s, rec_ids=r1 + [r.id])

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 0
    assert result.skipped_unsettled == 1

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result is None
        assert p.status == "proposed"


def test_grade_parlays_all_push_returns_stake(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'p.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["push"])
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["push"])
        pid = _seed_parlay(s, rec_ids=r1 + r2, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 1 and result.pushes == 1

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "push"
        assert p.realized_units == 0.0
        assert p.realized_payout == 7.5  # stake back — nothing survives to re-price
        assert p.graded_payout_decimal == 1.0


def test_grade_parlays_one_push_reprices_as_reduced_parlay(tmp_path, monkeypatch):
    """Books drop a pushed leg and pay the reduced parlay at the surviving
    leg's own decimal odds — NOT a full push/void of the whole parlay."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'rp.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"], price_american=-150)
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["push"], price_american=+120)
        pid = _seed_parlay(s, rec_ids=r1 + r2, payout_decimal=3.9, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 1 and result.hits == 1

    expected_decimal = american_to_decimal(-150)  # the pushed leg is dropped
    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "hit"
        assert p.graded_payout_decimal == pytest.approx(expected_decimal)
        assert p.realized_payout == pytest.approx(7.5 * expected_decimal)
        assert p.realized_units != 0.75 * (3.9 - 1.0)  # not the original quoted price


def test_grade_parlays_three_leg_one_push_two_hits_reduced_payout(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'rp3.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"], price_american=-110)
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["push"], price_american=-150)
        _, r3 = _seed_game_and_recs(s, game_idx=3, leg_outcomes=["hit"], price_american=+150)
        pid = _seed_parlay(s, rec_ids=r1 + r2 + r3, payout_decimal=9.0, suggested_stake=10.0)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 1 and result.hits == 1

    expected_decimal = american_to_decimal(-110) * american_to_decimal(150)
    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "hit"
        assert p.graded_payout_decimal == pytest.approx(expected_decimal)
        assert p.realized_payout == pytest.approx(round(10.0 * expected_decimal, 2), abs=0.01)


def test_grade_parlays_one_push_one_miss_is_miss(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'pm.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["push"])
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["miss"])
        pid = _seed_parlay(s, rec_ids=r1 + r2, suggested_units=0.75, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 1 and result.misses == 1

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "miss"
        assert p.realized_units == -0.75
        assert p.realized_payout == 0.0


def test_grade_parlays_idempotent(tmp_path, monkeypatch):
    """Running twice shouldn't re-grade already-settled parlays."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'i.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["hit"])
        _seed_parlay(s, rec_ids=r1 + r2)

    first = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    second = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert first.total == 1 and second.total == 0
