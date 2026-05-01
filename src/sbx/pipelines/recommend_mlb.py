from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import numpy as np
from sqlalchemy import select

from sbx.confidence import ConfidenceInput, compute_confidence, tier_label
from sbx.core.config import get_settings
from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.repo import (
    delete_ungraded_recs_for_date,
    latest_odds_per_game,
    list_games_for_date,
)
from sbx.data.schema import Recommendation
from sbx.edge.odds import american_to_decimal, american_to_implied, devig_two_way
from sbx.edge.value import ValueResult
from sbx.features.pipeline import build_features
from sbx.history import hit_rate_for_market
from sbx.models.mlb_moneyline import MlbMoneylineModel
from sbx.models.mlb_totals import MlbTotalsModel
from sbx.providers.base import OddsProvider, provider_registry
from sbx.risk.policy import compute_risk_score, final_gate
from sbx.risk.units import suggest_units
from sbx.schemas import GameDTO, OddsQuoteDTO

log = get_logger(__name__)
_MODEL_VERSION = "wave1-baseline-v1"


def _build_rec(
    *,
    game,
    market: str,
    side: str,
    line: float | None,
    model_prob: float,
    fair_prob: float,
    quote,
    expected_total: float,
    now: datetime,
) -> tuple[Recommendation, bool]:
    """Return (Recommendation, approved). Caller persists and tallies."""
    dec = american_to_decimal(quote.price_american)
    vr = ValueResult.compute(model_prob, dec)

    hr = hit_rate_for_market(market, side, last_n=50)
    ci = ConfidenceInput(
        calibration_score=0.70,
        model_agreement=0.80,
        uncertainty_width=0.12,
        data_completeness=0.90,
        data_freshness=0.85,
        historical_hit_rate=hr.rate if hr.total > 0 else 0.50,
        market_reliability=0.80,
    )
    conf = compute_confidence(ci)
    tier = tier_label(conf)
    risk = compute_risk_score(edge=vr.edge, confidence=conf, tier=tier)
    s_cfg = get_settings()
    units = suggest_units(tier=tier, edge=vr.edge, kelly_fraction=vr.kelly)
    stake = units * s_cfg.unit_size

    gate = final_gate(
        edge=vr.edge, ev=vr.ev, confidence=conf, tier=tier,
        suggested_units=units, risk_score=risk,
    )
    status = "proposed" if gate.approved else "rejected"

    rationale = {
        "model_prob": round(model_prob, 4),
        "fair_prob": round(fair_prob, 4),
        "market_prob": round(american_to_implied(quote.price_american), 4),
        "edge": round(vr.edge, 4),
        "ev": round(vr.ev, 4),
        "gate_reason": gate.reason,
        "hit_rate": {"total": hr.total, "hits": hr.hits, "rate": round(hr.rate, 3)} if hr.total > 0 else None,
        "expected_total": round(expected_total, 2),
    }

    rec = Recommendation(
        game_id=game.id, sport="MLB", market=market, side=side, line=line,
        price_american=quote.price_american,
        model_prob=round(model_prob, 6), market_prob=round(fair_prob, 6),
        edge=round(vr.edge, 6), ev=round(vr.ev, 6),
        kelly_fraction=round(vr.kelly, 6),
        suggested_units=round(units, 2), suggested_stake=round(stake, 2),
        confidence=conf, tier=tier, risk_score=risk,
        status=status, model_version=_MODEL_VERSION,
        rationale_json=rationale, created_at_utc=now,
    )
    return rec, gate.approved


@dataclass
class RecommendResult:
    total_evaluated: int = 0
    approved: int = 0
    rejected: int = 0
    errors: list[str] = field(default_factory=list)


def recommend_mlb_day(on_date: date) -> RecommendResult:
    result = RecommendResult()

    with session_scope() as s:
        games = list_games_for_date(s, on_date, sport="MLB")
        if not games:
            log.info("no_games", date=on_date.isoformat())
            return result

        parlays_cleared, recs_cleared = delete_ungraded_recs_for_date(
            s, on_date=on_date, sport="MLB", model_version=_MODEL_VERSION,
        )
        if recs_cleared or parlays_cleared:
            log.info(
                "recommend_cleared_stale",
                date=on_date.isoformat(),
                recs_cleared=recs_cleared,
                parlays_cleared=parlays_cleared,
            )

        # Build a set of (game_id, market, side, line) combos that already have
        # a graded rec — re-running recommend must not create a duplicate next
        # to the locked history. We check this at the per-combo level so that
        # a partially-graded game can still get recs for its ungraded combos.
        graded_combos: set[tuple[int, str, str, float | None]] = set()
        existing_graded = s.execute(
            select(
                Recommendation.game_id,
                Recommendation.market,
                Recommendation.side,
                Recommendation.line,
            ).where(
                Recommendation.game_id.in_([g.id for g in games]),
                Recommendation.model_version == _MODEL_VERSION,
                Recommendation.result.isnot(None),
            )
        ).all()
        for gid, mkt, side, line in existing_graded:
            graded_combos.add((gid, mkt, side, line))

        games_dto: list[GameDTO] = []
        for g in games:
            st = g.start_time_utc
            if st.tzinfo is None:
                st = st.replace(tzinfo=timezone.utc)
            games_dto.append(GameDTO(
                sport=g.sport, ext_id=g.ext_id, home_team=g.home_team,
                away_team=g.away_team, start_time_utc=st,
                status=g.status, venue=g.venue, source=g.source,
            ))

        odds_prov = provider_registry.get("odds", "MLB")
        assert isinstance(odds_prov, OddsProvider)
        odds_map = odds_prov.fetch_odds(games_dto)

        # Backfill from stored odds for any game the live provider didn't return
        # (OddsAPI silently drops games whose markets are temporarily inactive).
        missing_game_ids = [
            g.id for g, g_dto in zip(games, games_dto)
            if not odds_map.get(g_dto.ext_id or "")
        ]
        if missing_game_ids:
            stored = latest_odds_per_game(s, missing_game_ids)
            game_id_to_ext = {g.id: g_dto.ext_id for g, g_dto in zip(games, games_dto)}
            backfilled = 0
            for gid, rows in stored.items():
                if not rows:
                    continue
                ext = game_id_to_ext.get(gid)
                if not ext:
                    continue
                odds_map[ext] = [
                    OddsQuoteDTO(
                        market=r.market, side=r.side, line=r.line,
                        price_american=r.price_american, book=r.book,
                        captured_at_utc=(
                            r.captured_at_utc.replace(tzinfo=timezone.utc)
                            if r.captured_at_utc.tzinfo is None
                            else r.captured_at_utc
                        ),
                    )
                    for r in rows
                ]
                backfilled += 1
            if backfilled:
                log.info(
                    "recommend_used_stored_odds",
                    date=on_date.isoformat(),
                    games_backfilled=backfilled,
                )

        ml_model = MlbMoneylineModel()
        totals_model = MlbTotalsModel()

        all_feats = []
        valid_games = []
        for g, g_dto in zip(games, games_dto):
            try:
                fs = build_features(g_dto, odds_map, as_of=on_date, game_db_id=g.id)
                all_feats.append(fs)
                valid_games.append((g, g_dto))
            except Exception as e:
                result.errors.append(f"features failed for {g.ext_id}: {e}")

        if not all_feats:
            return result

        ml_feature_names = ml_model.feature_names()
        totals_feature_names = totals_model.feature_names()

        def build_X(feature_sets, names):
            X = np.zeros((len(feature_sets), len(names)))
            for i, fs in enumerate(feature_sets):
                for j, fn in enumerate(names):
                    X[i, j] = fs.features.get(fn, 0.0)
            return X

        X_ml = build_X(all_feats, ml_feature_names)
        X_tot = build_X(all_feats, totals_feature_names)

        rng = np.random.default_rng(42)
        n_synth = 300
        X_synth_ml = rng.standard_normal((n_synth, len(ml_feature_names)))
        # High-noise labels so LR learns near-zero weights → predict_proba ≈ 0.5.
        # This keeps edge/EV values honest until a real trained model is loaded.
        _signal = X_synth_ml[:, 0] + 0.3 * X_synth_ml[:, 1]
        y_synth_ml = (_signal + rng.standard_normal(n_synth) * 4.0 > 0).astype(float)
        ml_model.fit(X_synth_ml, y_synth_ml)

        X_synth_tot = rng.standard_normal((n_synth, len(totals_feature_names)))
        # Center on 8.7 — actual MLB baseline; tight variance so ridge intercept
        # lands near true scoring rates when real features are sparse.
        y_synth_tot = 8.7 + 0.4 * X_synth_tot[:, 0] + 0.3 * rng.standard_normal(n_synth)
        totals_model.fit(X_synth_tot, y_synth_tot)

        ml_probs = ml_model.predict_proba(X_ml)
        total_preds = totals_model.predict_total(X_tot)

        # Placeholder constraint: until a real trained model is loaded, clamp
        # probabilities to a realistic MLB range so synthetic training noise
        # doesn't produce false edge signals. Wave 2 LightGBM removes this.
        ml_probs = np.clip(ml_probs, 0.40, 0.62)

        for idx, ((g, g_dto), fs) in enumerate(zip(valid_games, all_feats)):
            result.total_evaluated += 1
            odds = odds_map.get(g_dto.ext_id or "", [])
            now = datetime.now(tz=timezone.utc)
            expected_total = float(total_preds[idx])

            # Moneyline home/away
            ml_home_q = next((o for o in odds if o.market == "moneyline" and o.side == "home"), None)
            ml_away_q = next((o for o in odds if o.market == "moneyline" and o.side == "away"), None)
            if ml_home_q and ml_away_q:
                home_prob = float(ml_probs[idx])
                home_impl = american_to_implied(ml_home_q.price_american)
                away_impl = american_to_implied(ml_away_q.price_american)
                fair_home, fair_away = devig_two_way(home_impl, away_impl)
                for side, mp, fp, q in [
                    ("home", home_prob, fair_home, ml_home_q),
                    ("away", 1.0 - home_prob, fair_away, ml_away_q),
                ]:
                    if (g.id, "moneyline", side, None) in graded_combos:
                        continue
                    rec, approved = _build_rec(
                        game=g, market="moneyline", side=side, line=None,
                        model_prob=mp, fair_prob=fp, quote=q,
                        expected_total=expected_total, now=now,
                    )
                    s.add(rec)
                    if approved: result.approved += 1
                    else: result.rejected += 1

            # Totals over/under — pick a line from available odds
            tot_over_q = next((o for o in odds if o.market == "total" and o.side == "over"), None)
            tot_under_q = next((o for o in odds if o.market == "total" and o.side == "under"), None)
            if tot_over_q and tot_under_q and tot_over_q.line is not None:
                line = float(tot_over_q.line)
                ou = totals_model.predict_over_under(X_tot[idx:idx+1], line)[0]
                p_over, p_under = float(ou[0]), float(ou[1])
                over_impl = american_to_implied(tot_over_q.price_american)
                under_impl = american_to_implied(tot_under_q.price_american)
                fair_over, fair_under = devig_two_way(over_impl, under_impl)
                for side, mp, fp, q in [
                    ("over", p_over, fair_over, tot_over_q),
                    ("under", p_under, fair_under, tot_under_q),
                ]:
                    if (g.id, "total", side, line) in graded_combos:
                        continue
                    rec, approved = _build_rec(
                        game=g, market="total", side=side, line=line,
                        model_prob=mp, fair_prob=fp, quote=q,
                        expected_total=expected_total, now=now,
                    )
                    s.add(rec)
                    if approved: result.approved += 1
                    else: result.rejected += 1

    log.info("recommend_complete", evaluated=result.total_evaluated,
             approved=result.approved, rejected=result.rejected)
    return result
