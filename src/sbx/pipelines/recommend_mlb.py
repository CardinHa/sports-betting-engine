from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import numpy as np

from sbx.confidence import ConfidenceInput, compute_confidence, tier_label
from sbx.core.config import get_settings
from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.repo import list_games_for_date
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


@dataclass
class RecommendResult:
    total_evaluated: int = 0
    approved: int = 0
    rejected: int = 0
    errors: list[str] = field(default_factory=list)


def recommend_mlb_day(on_date: date) -> RecommendResult:
    result = RecommendResult()
    s_cfg = get_settings()

    with session_scope() as s:
        games = list_games_for_date(s, on_date, sport="MLB")
        if not games:
            log.info("no_games", date=on_date.isoformat())
            return result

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
        y_synth_ml = (X_synth_ml[:, 0] + 0.3 * X_synth_ml[:, 1] > 0).astype(float)
        ml_model.fit(X_synth_ml, y_synth_ml)

        X_synth_tot = rng.standard_normal((n_synth, len(totals_feature_names)))
        y_synth_tot = 8.5 + X_synth_tot[:, 0] + 0.5 * rng.standard_normal(n_synth)
        totals_model.fit(X_synth_tot, y_synth_tot)

        ml_probs = ml_model.predict_proba(X_ml)
        total_preds = totals_model.predict_total(X_tot)

        now = datetime.now(tz=timezone.utc)

        for idx, ((g, g_dto), fs) in enumerate(zip(valid_games, all_feats)):
            result.total_evaluated += 1
            odds = odds_map.get(g_dto.ext_id or "", [])
            ml_home_quote = next((o for o in odds if o.market == "moneyline" and o.side == "home"), None)
            ml_away_quote = next((o for o in odds if o.market == "moneyline" and o.side == "away"), None)

            if not ml_home_quote or not ml_away_quote:
                continue

            home_prob = float(ml_probs[idx])
            home_dec = american_to_decimal(ml_home_quote.price_american)
            home_impl = american_to_implied(ml_home_quote.price_american)
            away_impl = american_to_implied(ml_away_quote.price_american)
            fair_home, fair_away = devig_two_way(home_impl, away_impl)

            vr = ValueResult.compute(home_prob, home_dec)

            hr = hit_rate_for_market("moneyline", "home", last_n=50)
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
            units = suggest_units(tier=tier, edge=vr.edge, kelly_fraction=vr.kelly)
            stake = units * s_cfg.unit_size

            gate = final_gate(
                edge=vr.edge, ev=vr.ev, confidence=conf, tier=tier,
                suggested_units=units, risk_score=risk,
            )
            status = "proposed" if gate.approved else "rejected"
            if gate.approved:
                result.approved += 1
            else:
                result.rejected += 1

            rationale = {
                "home_prob": round(home_prob, 4),
                "fair_home": round(fair_home, 4),
                "market_home": round(home_impl, 4),
                "edge": round(vr.edge, 4),
                "ev": round(vr.ev, 4),
                "gate_reason": gate.reason,
                "hit_rate": {"total": hr.total, "hits": hr.hits, "rate": round(hr.rate, 3)} if hr.total > 0 else None,
                "expected_total": round(float(total_preds[idx]), 2),
            }

            rec = Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=ml_home_quote.price_american,
                model_prob=round(home_prob, 6), market_prob=round(fair_home, 6),
                edge=round(vr.edge, 6), ev=round(vr.ev, 6),
                kelly_fraction=round(vr.kelly, 6),
                suggested_units=round(units, 2), suggested_stake=round(stake, 2),
                confidence=conf, tier=tier, risk_score=risk,
                status=status, model_version=_MODEL_VERSION,
                rationale_json=rationale, created_at_utc=now,
            )
            s.add(rec)

    log.info("recommend_complete", evaluated=result.total_evaluated,
             approved=result.approved, rejected=result.rejected)
    return result
