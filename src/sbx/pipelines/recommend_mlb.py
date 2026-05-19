from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from math import exp, lgamma, log as _log
from pathlib import Path

import numpy as np
from sqlalchemy import delete, select

from sbx.confidence import ConfidenceInput, compute_confidence, price_uncertainty_width, tier_label
from sbx.core.config import get_settings
from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.repo import (
    delete_ungraded_recs_for_date,
    latest_odds_per_game,
    list_games_for_date,
)
from sbx.data.schema import Feature, Recommendation
from sbx.edge.odds import american_to_decimal, american_to_implied, devig_shin
from sbx.edge.value import ValueResult
from sbx.features.pipeline import build_features
from sbx.history import hit_rate_for_market
from sbx.models.mlb_moneyline import MlbMoneylineModel
from sbx.models.mlb_totals import MlbTotalsModel
from sbx.models.mlb_runline import derive_runline_prob
from sbx.models.registry import ModelNotFound, _MODELS_DIR, load_moneyline, load_totals
from sbx.providers.base import OddsProvider, provider_registry
from sbx.bankroll import effective_bankroll
from sbx.risk.exposure import ExposureTracker
from sbx.risk.policy import compute_risk_score, final_gate
from sbx.risk.units import kelly_cap_for_price, suggest_units
from sbx.schemas import GameDTO, OddsQuoteDTO

log = get_logger(__name__)
_MODEL_VERSION = "mlb-lgbm-v3-20260511"
_WAVE1_VERSION = "wave1-baseline-v1"  # synthetic fallback (retired)


def _negbinom_ou(mu: float, line: float, dispersion: float = 1.3) -> tuple[float, float]:
    """Over/under probability using Negative Binomial distribution.

    MLB run totals are over-dispersed (variance > mean). NB with dispersion ~1.3
    fits empirically better than Poisson and widens the tails appropriately.
    Falls back to Poisson when dispersion == 1.0 (NB shape parameter diverges).
    """
    safe_mu = max(mu, 1e-9)
    if abs(dispersion - 1.0) < 1e-9:
        # Poisson fallback: dispersion = 1 means variance == mean
        p_under = sum(
            exp(-safe_mu + k * _log(safe_mu) - lgamma(k + 1))
            for k in range(int(line) + 1)
        )
        return (1.0 - p_under, p_under)
    r = safe_mu / (dispersion - 1.0)   # NB shape
    p = r / (r + safe_mu)              # NB success probability
    log_p = _log(p)
    log_1mp = _log(max(1.0 - p, 1e-300))
    log_r_lgamma = lgamma(r)
    p_under = 0.0
    for k in range(int(line) + 1):
        log_pmf = lgamma(k + r) - log_r_lgamma - lgamma(k + 1) + r * log_p + k * log_1mp
        p_under += exp(log_pmf)
    return (1.0 - p_under, p_under)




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
    model_version: str = _MODEL_VERSION,
    current_bankroll: float | None = None,
    calibration_score: float = 0.55,
    data_completeness: float = 0.80,
) -> tuple[Recommendation, bool]:
    """Return (Recommendation, approved). Caller persists and tallies."""
    dec = american_to_decimal(quote.price_american)
    s_cfg = get_settings()

    # Disciplined value: shrink toward the de-vigged market prior, edge vs fair.
    vr = ValueResult.compute(
        model_prob, dec,
        fair_prob=fair_prob,
        price_american=quote.price_american,
        shrink=s_cfg.disciplined_gate,
        w_longshot=s_cfg.prior_blend_w_longshot,
        w_dog=s_cfg.prior_blend_w_dog,
        w_near=s_cfg.prior_blend_w_near,
        w_heavy_fav=s_cfg.prior_blend_w_heavy_fav,
    )

    hr = hit_rate_for_market(market, side, last_n=50)
    # model_agreement: 1.0 when model equals market; falls off as gap widens (max ±40pp spread)
    _model_agreement = max(0.0, 1.0 - 2.5 * abs(model_prob - fair_prob))
    # market_reliability: near-even markets are most efficient; longshots are least
    _price_uw = price_uncertainty_width(quote.price_american)
    _market_reliability = min(0.90, 0.60 + (0.30 - _price_uw) * 1.5)
    ci = ConfidenceInput(
        calibration_score=calibration_score,
        model_agreement=_model_agreement,
        uncertainty_width=_price_uw,
        data_completeness=data_completeness,
        data_freshness=0.90,
        historical_hit_rate=hr.rate if hr.total > 0 else 0.50,
        market_reliability=_market_reliability,
    )
    conf = compute_confidence(ci)
    tier = tier_label(conf)
    risk = compute_risk_score(edge=vr.edge, confidence=conf, tier=tier, edge_ref=s_cfg.risk_score_edge_ref)
    units = suggest_units(
        tier=tier, edge=vr.edge, kelly_fraction=vr.kelly,
        kelly_cap=kelly_cap_for_price(quote.price_american),
        bankroll=current_bankroll,
    )
    stake = units * s_cfg.unit_size

    gate = final_gate(
        edge=vr.edge, ev=vr.ev, confidence=conf, tier=tier,
        suggested_units=units, risk_score=risk,
        price_american=quote.price_american,
        shrunk_prob=vr.prob,
        fair_prob=fair_prob,
        news_has_negative_flags=False,  # MLB has no news signal yet
    )
    status = "proposed" if gate.approved else "rejected"

    rationale = {
        "model_prob": round(model_prob, 4),         # raw model output
        "shrunk_prob": round(vr.prob, 4),           # what we actually bet on
        "fair_prob": round(fair_prob, 4),
        "market_prob": round(american_to_implied(quote.price_american), 4),
        "edge": round(vr.edge, 4),                  # edge vs fair, post-shrinkage
        "raw_edge": round(vr.raw_edge, 4),          # edge vs fair, pre-shrinkage
        "ev": round(vr.ev, 4),
        "gate_reason": gate.reason,
        "hit_rate": {"total": hr.total, "hits": hr.hits, "rate": round(hr.rate, 3)} if hr.total > 0 else None,
        "expected_total": round(expected_total, 2),
    }

    rec = Recommendation(
        game_id=game.id, sport="MLB", market=market, side=side, line=line,
        price_american=quote.price_american,
        model_prob=round(vr.prob, 6), market_prob=round(fair_prob, 6),
        edge=round(vr.edge, 6), ev=round(vr.ev, 6),
        kelly_fraction=round(vr.kelly, 6),
        suggested_units=round(units, 2), suggested_stake=round(stake, 2),
        confidence=conf, tier=tier, risk_score=risk,
        status=status, model_version=model_version,
        rationale_json=rationale, created_at_utc=now,
    )
    return rec, gate.approved


@dataclass
class RecommendResult:
    total_evaluated: int = 0
    approved: int = 0
    rejected: int = 0
    errors: list[str] = field(default_factory=list)


def recommend_mlb_day(on_date: date, model_version: str | None = None) -> RecommendResult:
    result = RecommendResult()

    # Dynamic Kelly: scale stakes to current realized bankroll with stop-loss
    eff_br = effective_bankroll()
    if eff_br == 0.0:
        log.warning("mlb_bankroll_stop_loss_triggered")
        return result

    exposure = ExposureTracker()

    with session_scope() as s:
        games = list_games_for_date(s, on_date, sport="MLB")
        if not games:
            log.info("no_games", date=on_date.isoformat())
            return result

        mv = model_version or _MODEL_VERSION
        parlays_cleared, recs_cleared = delete_ungraded_recs_for_date(
            s, on_date=on_date, sport="MLB", model_version=mv,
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
                Recommendation.model_version == mv,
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

        # Try to load LightGBM artifacts. Wave 1 falls back to synthetic path;
        # wave 2+ refuses to run without a real artifact (better to abstain).
        _lgbm_ml: dict | None = None
        _lgbm_tot: dict | None = None
        try:
            _lgbm_ml = load_moneyline(mv)
            _lgbm_tot = load_totals(mv)
        except ModelNotFound:
            if mv != _WAVE1_VERSION:
                log.warning("lgbm_artifact_not_found_skipping", model_version=mv)
                return result

        # Data-driven calibration score from model artifact metadata
        _meta_path = Path("models") / mv / "metadata.json"
        _meta = json.loads(_meta_path.read_text()) if _meta_path.exists() else {}
        _meta_brier = _meta.get("moneyline_metrics", {}).get("brier_score", None)
        if _meta_brier is not None:
            _cal_score = max(0.0, 1.0 - _meta_brier)
        else:
            _cal_score = 0.55  # default when artifact metadata is unavailable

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

        # Persist features so BREW CREW loader (and future tooling) can read them
        # from the Feature table without requiring a separate backfill run.
        _now_feat = datetime.now(tz=timezone.utc)
        for (g_feat, _), fs in zip(valid_games, all_feats):
            if not fs.features:
                continue
            s.execute(delete(Feature).where(Feature.game_id == g_feat.id))
            for key, val in fs.features.items():
                if isinstance(val, float) and (val != val):  # skip NaN
                    continue
                s.add(Feature(
                    game_id=g_feat.id,
                    feature_key=key,
                    feature_value=float(val),
                    computed_at_utc=_now_feat,
                ))

        if _lgbm_ml is not None:
            def _build_lgbm_matrix(feats_list: list, artifact: dict) -> np.ndarray:
                keys = artifact["feature_keys"]
                meds = artifact["medians"]
                X = np.zeros((len(feats_list), len(keys)), dtype=np.float32)
                for i, fs in enumerate(feats_list):
                    for j, k in enumerate(keys):
                        v = fs.features.get(k, float("nan"))
                        X[i, j] = float(meds.get(k, 0.0)) if (isinstance(v, float) and np.isnan(v)) else float(v)
                return X

            X_ml = _build_lgbm_matrix(all_feats, _lgbm_ml)
            X_tot = _build_lgbm_matrix(all_feats, _lgbm_tot)
            raw_ml = np.asarray(_lgbm_ml["model"].predict(X_ml), dtype=np.float64)
            ml_probs = np.clip(_lgbm_ml["calibrator"].predict(raw_ml), 0.05, 0.95)
            total_preds = np.clip(
                np.asarray(_lgbm_tot["model"].predict(X_tot), dtype=np.float64), 0.1, 30.0
            )
        else:
            # Wave 1 synthetic fallback — removed once real training data exists.
            ml_model = MlbMoneylineModel()
            totals_model = MlbTotalsModel()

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
            _signal = X_synth_ml[:, 0] + 0.3 * X_synth_ml[:, 1]
            y_synth_ml = (_signal + rng.standard_normal(n_synth) * 4.0 > 0).astype(float)
            ml_model.fit(X_synth_ml, y_synth_ml)

            X_synth_tot = rng.standard_normal((n_synth, len(totals_feature_names)))
            y_synth_tot = 8.7 + 0.4 * X_synth_tot[:, 0] + 0.3 * rng.standard_normal(n_synth)
            totals_model.fit(X_synth_tot, y_synth_tot)

            ml_probs = ml_model.predict_proba(X_ml)
            total_preds = totals_model.predict_total(X_tot)
            ml_probs = np.clip(ml_probs, 0.40, 0.62)

        for idx, ((g, g_dto), fs) in enumerate(zip(valid_games, all_feats)):
            result.total_evaluated += 1
            odds = odds_map.get(g_dto.ext_id or "", [])
            now = datetime.now(tz=timezone.utc)
            expected_total = float(total_preds[idx])
            game_key = g.ext_id or f"{g.home_team}_{g.away_team}"

            # Data-completeness: fraction of feature values that are non-NaN.
            # 0.0 is a valid feature value (e.g. zero HRs, zero SBs) — only NaN
            # indicates a genuinely missing input.
            _feat_vals = list(fs.features.values())
            if _feat_vals:
                _non_nan = sum(
                    1 for v in _feat_vals
                    if not (isinstance(v, float) and np.isnan(v))
                )
                _data_completeness = _non_nan / len(_feat_vals)
            else:
                _data_completeness = 0.80

            # Collect all recs for this game; flush at the end (dedup step).
            game_all: list[tuple[Recommendation, bool]] = []  # (rec, gate_approved)

            # Moneyline home/away
            ml_home_q = next((o for o in odds if o.market == "moneyline" and o.side == "home"), None)
            ml_away_q = next((o for o in odds if o.market == "moneyline" and o.side == "away"), None)
            if ml_home_q and ml_away_q:
                home_prob = float(ml_probs[idx])
                home_impl = american_to_implied(ml_home_q.price_american)
                away_impl = american_to_implied(ml_away_q.price_american)
                fair_home, fair_away = devig_shin(home_impl, away_impl)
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
                        model_version=mv, current_bankroll=eff_br,
                        calibration_score=_cal_score,
                        data_completeness=_data_completeness,
                    )
                    if approved and not exposure.can_add_for_game(game_key, rec.suggested_units):
                        rec.status = "rejected"
                        rec.rationale_json = {**rec.rationale_json, "gate_reason": "exposure_cap"}
                        approved = False
                    game_all.append((rec, approved))

            # Totals over/under — pick a line from available odds
            tot_over_q = next((o for o in odds if o.market == "total" and o.side == "over"), None)
            tot_under_q = next((o for o in odds if o.market == "total" and o.side == "under"), None)
            if tot_over_q and tot_under_q and tot_over_q.line is not None:
                line = float(tot_over_q.line)
                p_over, p_under = _negbinom_ou(expected_total, line)
                over_impl = american_to_implied(tot_over_q.price_american)
                under_impl = american_to_implied(tot_under_q.price_american)
                fair_over, fair_under = devig_shin(over_impl, under_impl)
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
                        model_version=mv, current_bankroll=eff_br,
                        calibration_score=_cal_score,
                        data_completeness=_data_completeness,
                    )
                    if approved and not exposure.can_add_for_game(game_key, rec.suggested_units):
                        rec.status = "rejected"
                        rec.rationale_json = {**rec.rationale_json, "gate_reason": "exposure_cap"}
                        approved = False
                    game_all.append((rec, approved))

            # Run-line (-1.5 home / +1.5 away)
            rl_home_q = next((o for o in odds if o.market == "runline" and o.side == "home"), None)
            rl_away_q = next((o for o in odds if o.market == "runline" and o.side == "away"), None)
            if rl_home_q and rl_away_q and ml_home_q and ml_away_q:
                home_prob = float(ml_probs[idx])
                rl_line_val = float(rl_home_q.line) if rl_home_q.line is not None else -1.5
                rl_home_prob = derive_runline_prob(
                    expected_total=expected_total,
                    home_win_prob=home_prob,
                    run_line=rl_line_val,
                )
                rl_away_prob = 1.0 - rl_home_prob
                rl_home_impl = american_to_implied(rl_home_q.price_american)
                rl_away_impl = american_to_implied(rl_away_q.price_american)
                fair_rl_home, fair_rl_away = devig_shin(rl_home_impl, rl_away_impl)
                rl_line = rl_line_val
                for side, mp, fp, q in [
                    ("home", rl_home_prob, fair_rl_home, rl_home_q),
                    ("away", rl_away_prob, fair_rl_away, rl_away_q),
                ]:
                    if (g.id, "runline", side, rl_line) in graded_combos:
                        continue
                    rec, approved = _build_rec(
                        game=g, market="runline", side=side, line=rl_line,
                        model_prob=mp, fair_prob=fp, quote=q,
                        expected_total=expected_total, now=now,
                        model_version=mv, current_bankroll=eff_br,
                        calibration_score=_cal_score,
                        data_completeness=_data_completeness,
                    )
                    if approved and not exposure.can_add_for_game(game_key, rec.suggested_units):
                        rec.status = "rejected"
                        rec.rationale_json = {**rec.rationale_json, "gate_reason": "exposure_cap"}
                        approved = False
                    game_all.append((rec, approved))

            # Persist at most one approved pick per game (highest edge wins).
            # The highest-edge rec overall determines the winner; only propose it
            # if it is also gate-approved. This guarantees no rejected rec ever
            # has a higher edge than the proposed rec for the same game.
            if game_all:
                best_rec, best_approved = max(game_all, key=lambda t: t[0].edge)
                game_approved = [(r, a) for r, a in game_all if a]
                if best_approved:
                    winner = best_rec
                    if len(game_approved) > 1:
                        winner.rationale_json = {
                            **winner.rationale_json,
                            "same_game_dedup_winner": True,
                        }
                    for rec, approved in game_all:
                        if rec is not winner:
                            rec.status = "rejected"
                            s.add(rec)
                            result.rejected += 1
                        else:
                            s.add(winner)
                            exposure.add(game_key, winner.suggested_units)
                            result.approved += 1
                else:
                    for rec, _ in game_all:
                        rec.status = "rejected"
                        if not rec.rationale_json.get("gate_reason"):
                            rec.rationale_json = {
                                **rec.rationale_json,
                                "gate_reason": "higher_edge_rec_blocked",
                            }
                        s.add(rec)
                        result.rejected += 1

    log.info("recommend_complete", evaluated=result.total_evaluated,
             approved=result.approved, rejected=result.rejected)
    return result
