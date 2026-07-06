from datetime import datetime, timezone

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import (
    ActualResult,
    Game,
    Odds,
    Parlay,
    ParlayLeg,
    Recommendation,
    RegradeAudit,
)
from sbx.edge.odds import american_to_decimal, american_to_implied, devig_shin
from sbx.edge.value import edge_vs_fair, expected_value
from sbx.evaluation.regrade import RegradeSummary, run_regrade

NOW = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)


def _init_db(tmp_path, monkeypatch, name: str) -> None:
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/name}")
    reset_engine_for_tests()
    migrate()


def _make_game(s, idx: int) -> Game:
    g = Game(
        sport="MLB", home_team=f"H{idx}", away_team=f"A{idx}",
        start_time_utc=NOW, status="final", source="mock",
    )
    s.add(g)
    s.flush()
    return g


def _make_rec(
    s, *, game_id: int, market="moneyline", side="home", price_american=-150,
    model_prob=0.62, market_prob=0.5, edge=0.12, ev=0.10,
    result=None, status="settled", suggested_units=1.0, suggested_stake=10.0,
    sport="MLB",
) -> Recommendation:
    r = Recommendation(
        game_id=game_id, sport=sport, market=market, side=side, line=None,
        price_american=price_american, model_prob=model_prob, market_prob=market_prob,
        edge=edge, ev=ev, kelly_fraction=0.05,
        suggested_units=suggested_units, suggested_stake=suggested_stake, confidence=72,
        tier="High", risk_score=0.3, status=status, model_version="test",
        created_at_utc=NOW, result=result,
        realized_units=(0.0 if result in ("push", "void") else None),
        graded_at_utc=(NOW if result is not None else None),
    )
    s.add(r)
    s.flush()
    return r


def _make_odds(s, *, game_id: int, market: str, side: str, price_american: int, book="mock") -> Odds:
    o = Odds(
        game_id=game_id, market=market, side=side, line=None,
        price_american=price_american, book=book, captured_at_utc=NOW,
    )
    s.add(o)
    s.flush()
    return o


def test_regrade_recomputes_fair_prob_edge_ev_from_stored_odds(tmp_path, monkeypatch):
    _init_db(tmp_path, monkeypatch, "devig.db")

    home_price, away_price = -150, +130
    with session_scope() as s:
        g = _make_game(s, 1)
        _make_odds(s, game_id=g.id, market="moneyline", side="home", price_american=home_price)
        _make_odds(s, game_id=g.id, market="moneyline", side="away", price_american=away_price)
        # Deliberately wrong market_prob/edge/ev, simulating the old buggy devig.
        rec = _make_rec(
            s, game_id=g.id, price_american=home_price,
            model_prob=0.62, market_prob=0.50, edge=0.12, ev=0.10,
            result="hit", status="settled",
        )
        rec_id = rec.id

    summary = run_regrade(dry_run=False)
    assert isinstance(summary, RegradeSummary)
    assert summary.n_recs_touched >= 1

    expected_fair_home, _ = devig_shin(
        american_to_implied(home_price), american_to_implied(away_price),
    )
    expected_edge = edge_vs_fair(0.62, expected_fair_home)
    expected_ev = expected_value(0.62, american_to_decimal(home_price))

    with session_scope() as s:
        rec = s.get(Recommendation, rec_id)
        assert rec.market_prob == pytest.approx(round(expected_fair_home, 6))
        assert rec.edge == pytest.approx(round(expected_edge, 6))
        assert rec.ev == pytest.approx(round(expected_ev, 6))

        audits = list(s.query(RegradeAudit).filter(RegradeAudit.record_id == rec_id).all())
        fields_changed = {a.field for a in audits}
        assert "market_prob" in fields_changed
        assert "edge" in fields_changed
        # old_value snapshot must match what was originally stored
        mp_audit = next(a for a in audits if a.field == "market_prob")
        assert mp_audit.old_value == "0.5"


def test_regrade_reapplies_moneyline_official_grading_rule(tmp_path, monkeypatch):
    _init_db(tmp_path, monkeypatch, "grade.db")

    with session_scope() as s:
        g = _make_game(s, 1)
        s.add(ActualResult(
            game_id=g.id, home_score=5, away_score=3, status="final",
            settled_at_utc=NOW, source="mock", innings_played=7.0,
        ))
        # Old (wrong) blanket <8.5-innings rule voided this; the corrected
        # moneyline-official rule (>=5 innings) says it settles as a hit.
        rec = _make_rec(
            s, game_id=g.id, market="moneyline", side="home", price_american=-150,
            model_prob=0.6, market_prob=0.6, edge=0.0, ev=0.0,
            result="void", status="settled", suggested_units=2.0,
        )
        rec_id = rec.id

    summary = run_regrade(dry_run=False)
    assert summary.n_grades_changed >= 1

    with session_scope() as s:
        rec = s.get(Recommendation, rec_id)
        assert rec.result == "hit"
        expected_units = round(2.0 * (american_to_decimal(-150) - 1.0), 4)
        assert rec.realized_units == pytest.approx(expected_units)

        audits = list(s.query(RegradeAudit).filter(RegradeAudit.record_id == rec_id).all())
        result_audit = next(a for a in audits if a.field == "result")
        assert result_audit.old_value == "void"
        assert result_audit.new_value == "hit"


def test_regrade_dry_run_writes_nothing(tmp_path, monkeypatch):
    _init_db(tmp_path, monkeypatch, "dry.db")

    with session_scope() as s:
        g = _make_game(s, 1)
        s.add(ActualResult(
            game_id=g.id, home_score=5, away_score=3, status="final",
            settled_at_utc=NOW, source="mock", innings_played=7.0,
        ))
        rec = _make_rec(
            s, game_id=g.id, market="moneyline", side="home", price_american=-150,
            result="void", status="settled", suggested_units=2.0,
        )
        rec_id = rec.id

    summary = run_regrade(dry_run=True)
    assert summary.n_grades_changed >= 1  # reports what WOULD change

    with session_scope() as s:
        rec = s.get(Recommendation, rec_id)
        assert rec.result == "void"  # unchanged
        assert s.query(RegradeAudit).count() == 0  # nothing written


def test_regrade_reprices_parlay_with_pushed_leg(tmp_path, monkeypatch):
    _init_db(tmp_path, monkeypatch, "parlay.db")

    with session_scope() as s:
        g1 = _make_game(s, 1)
        g2 = _make_game(s, 2)
        r1 = _make_rec(s, game_id=g1.id, price_american=-150, result="hit", status="settled")
        r2 = _make_rec(s, game_id=g2.id, price_american=+120, result="push", status="settled")

        # Simulate the OLD (pre-fix) parlay grader: a pushed leg voided/pushed
        # the whole parlay instead of dropping it and re-pricing.
        p = Parlay(
            sport="MLB", template="conservative", num_legs=2,
            joint_prob=0.37, market_joint_prob=0.35, corr_adjustment=0.02,
            payout_decimal=3.9, suggested_units=0.75, suggested_stake=7.5,
            confidence=72.0, tier="High", status="settled", model_version="test",
            created_at_utc=NOW, graded_at_utc=NOW,
            result="push", realized_units=0.0, realized_payout=7.5,
        )
        s.add(p)
        s.flush()
        s.add(ParlayLeg(parlay_id=p.id, recommendation_id=r1.id, leg_order=0))
        s.add(ParlayLeg(parlay_id=p.id, recommendation_id=r2.id, leg_order=1))
        pid = p.id

    summary = run_regrade(dry_run=False)
    assert summary.n_parlays_touched >= 1
    assert summary.n_parlays_grade_changed >= 1

    expected_decimal = american_to_decimal(-150)
    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "hit"
        assert p.graded_payout_decimal == pytest.approx(expected_decimal)
        assert p.realized_payout == pytest.approx(round(7.5 * expected_decimal, 2))

        audits = list(s.query(RegradeAudit).filter(
            RegradeAudit.table_name == "parlays", RegradeAudit.record_id == pid,
        ))
        assert any(a.field == "result" and a.old_value == "push" and a.new_value == "hit" for a in audits)


def test_regrade_is_idempotent(tmp_path, monkeypatch):
    _init_db(tmp_path, monkeypatch, "idem.db")

    with session_scope() as s:
        g = _make_game(s, 1)
        s.add(ActualResult(
            game_id=g.id, home_score=5, away_score=3, status="final",
            settled_at_utc=NOW, source="mock", innings_played=7.0,
        ))
        _make_rec(
            s, game_id=g.id, market="moneyline", side="home", price_american=-150,
            result="void", status="settled", suggested_units=2.0,
        )

    first = run_regrade(dry_run=False)
    assert first.n_grades_changed >= 1
    with session_scope() as s:
        n_audits_after_first = s.query(RegradeAudit).count()
    assert n_audits_after_first > 0

    second = run_regrade(dry_run=False)
    assert second.n_grades_changed == 0
    assert second.n_recs_touched == 0
    with session_scope() as s:
        assert s.query(RegradeAudit).count() == n_audits_after_first  # no new rows


def test_regrade_no_paired_odds_leaves_devig_fields_unchanged(tmp_path, monkeypatch):
    _init_db(tmp_path, monkeypatch, "noodds.db")

    with session_scope() as s:
        g = _make_game(s, 1)
        # No Odds rows seeded — regrade can't recover a paired quote.
        rec = _make_rec(
            s, game_id=g.id, market_prob=0.5, edge=0.1, ev=0.05,
            result="hit", status="settled",
        )
        rec_id = rec.id

    summary = run_regrade(dry_run=False)
    assert summary.n_recs_no_paired_odds >= 1

    with session_scope() as s:
        rec = s.get(Recommendation, rec_id)
        assert rec.market_prob == 0.5
        assert rec.edge == 0.1
        assert rec.ev == 0.05
