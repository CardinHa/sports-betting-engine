"""UFC moneyline recommendation pipeline.

Mirrors recommend_mlb_day but for UFC fights:
  - Reads UFC games (sport="UFC") stored by OddsAPI ingest
  - Matches fighter names to Fighter DB records by name
  - Computes matchup_features() → LightGBM prediction
  - Stores Recommendation rows with sport="UFC"

Fighter name matching is fuzzy (lowercase strip). If a fighter can't
be matched, the bout is skipped with a warning.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from difflib import get_close_matches

import numpy as np
from sqlalchemy import select

from sbx.confidence import ConfidenceInput, compute_confidence, price_uncertainty_width, tier_label
from sbx.core.config import get_settings
from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.repo import delete_ungraded_recs_for_date, latest_odds_per_game, list_games_for_date
from sbx.data.schema import Fighter, Recommendation
from sbx.schemas import GameDTO, OddsQuoteDTO
from sbx.edge.odds import american_to_decimal, american_to_implied, devig_shin
from sbx.edge.value import ValueResult
from sbx.features.ufc_matchup import matchup_features
from sbx.bankroll import effective_bankroll
from sbx.history import hit_rate_for_market
from sbx.models.registry import ModelNotFound, _MODELS_DIR, load_moneyline
from sbx.providers.base import OddsProvider, provider_registry
from sbx.qa.news_analyzer import FighterNewsSignal, fetch_and_analyze
from sbx.risk.exposure import ExposureTracker
from sbx.risk.policy import compute_risk_score, final_gate
from sbx.risk.units import kelly_cap_for_price, suggest_units

log = get_logger(__name__)

_UFC_MODEL_VERSION = "ufc-v6-20260511"


@dataclass
class UfcRecommendResult:
    total_evaluated: int = 0
    approved: int = 0
    rejected: int = 0
    skipped_no_fighter: int = 0
    skipped_no_odds: int = 0
    errors: list[str] = field(default_factory=list)


def _load_fighter_name_map(session) -> dict[str, int]:
    """Return {lowercase_name: fighter_id} for all DB fighters."""
    fighters = list(session.scalars(select(Fighter)))
    return {f.name.lower().strip(): f.id for f in fighters}


def _match_fighter(name: str, name_map: dict[str, int]) -> int | None:
    """Try exact then fuzzy name match. Returns fighter_id or None."""
    key = name.lower().strip()
    if key in name_map:
        return name_map[key]
    # Fuzzy fallback — sequenceMatcherRatio >= 0.85
    candidates = get_close_matches(key, name_map.keys(), n=1, cutoff=0.85)
    if candidates:
        return name_map[candidates[0]]
    return None


def _calibration_score_from_brier(brier: float) -> float:
    """Map Brier score to [0, 1] calibration score.

    Brier 0.25 (random) → 0.0, Brier 0.20 (strong) → 1.0.
    """
    return max(0.0, min(1.0, (0.25 - brier) / 0.05))


def _build_rec(
    *,
    game,
    market: str,
    side: str,
    model_prob: float,
    fair_prob: float,
    price_american: int,
    now: datetime,
    model_version: str,
    fighter_a_name: str,
    fighter_b_name: str,
    calibration_score: float = 0.72,
    historical_hit_rate: float = 0.50,
    current_bankroll: float | None = None,
    news_signal: FighterNewsSignal | None = None,
    mov_probs: dict[str, float] | None = None,
    feat_row: dict[str, float] | None = None,
) -> tuple[Recommendation, bool]:
    dec = american_to_decimal(price_american)
    s_cfg = get_settings()

    # Disciplined value: shrink toward fair (de-vigged) market, edge vs fair.
    vr = ValueResult.compute(
        model_prob, dec,
        fair_prob=fair_prob,
        price_american=price_american,
        shrink=s_cfg.disciplined_gate,
        w_longshot=s_cfg.prior_blend_w_longshot,
        w_dog=s_cfg.prior_blend_w_dog,
        w_near=s_cfg.prior_blend_w_near,
        w_heavy_fav=s_cfg.prior_blend_w_heavy_fav,
    )

    # data_completeness: fraction of non-NaN features in the feature row
    if feat_row:
        _non_nan = sum(
            1 for v in feat_row.values()
            if v is not None and not (isinstance(v, float) and math.isnan(v))
        )
        _data_completeness = float(_non_nan) / max(len(feat_row), 1)
    else:
        _data_completeness = 0.85

    # model_agreement: high when model and market agree; capped to [0.5, 1.0]
    _model_agreement = float(max(0.5, min(1.0, 1.0 - abs(model_prob - fair_prob))))

    _price_uw = price_uncertainty_width(price_american)
    _market_reliability = min(0.90, 0.60 + (0.30 - _price_uw) * 1.5)
    ci = ConfidenceInput(
        calibration_score=calibration_score,
        model_agreement=_model_agreement,
        uncertainty_width=_price_uw,
        data_completeness=_data_completeness,
        data_freshness=0.90,
        historical_hit_rate=historical_hit_rate,
        market_reliability=_market_reliability,
    )
    conf = compute_confidence(ci)
    tier = tier_label(conf)
    risk = compute_risk_score(edge=vr.edge, confidence=conf, tier=tier, edge_ref=s_cfg.risk_score_edge_ref)
    units = suggest_units(
        tier=tier, edge=vr.edge, kelly_fraction=vr.kelly,
        kelly_cap=kelly_cap_for_price(price_american),
        bankroll=current_bankroll,
    )
    stake = units * s_cfg.unit_size

    news_negative = bool(
        news_signal is not None and news_signal.available and news_signal.has_risks
    )

    gate = final_gate(
        edge=vr.edge, ev=vr.ev, confidence=conf, tier=tier,
        suggested_units=units, risk_score=risk,
        price_american=price_american,
        shrunk_prob=vr.prob,
        fair_prob=fair_prob,
        news_has_negative_flags=news_negative,
    )
    status = "proposed" if gate.approved else "rejected"

    rationale: dict = {
        "sport": "UFC",
        "fighter_a": fighter_a_name,
        "fighter_b": fighter_b_name,
        "model_prob": round(model_prob, 4),         # raw model output
        "shrunk_prob": round(vr.prob, 4),           # what we actually bet on
        "fair_prob": round(fair_prob, 4),
        "market_prob": round(american_to_implied(price_american), 4),
        "edge": round(vr.edge, 4),                  # edge vs fair, post-shrinkage
        "raw_edge": round(vr.raw_edge, 4),          # edge vs fair, pre-shrinkage
        "ev": round(vr.ev, 4),
        "gate_reason": gate.reason,
    }
    if news_signal is not None and news_signal.available:
        rationale["news"] = news_signal.to_rationale_dict()
    if mov_probs is not None:
        rationale["method_probs"] = {k: round(v, 3) for k, v in mov_probs.items()}

    rec = Recommendation(
        game_id=game.id, sport="UFC", market=market, side=side, line=None,
        price_american=price_american,
        model_prob=round(vr.prob, 6), market_prob=round(fair_prob, 6),
        edge=round(vr.edge, 6), ev=round(vr.ev, 6),
        kelly_fraction=round(vr.kelly, 6),
        suggested_units=round(units, 2), suggested_stake=round(stake, 2),
        confidence=conf, tier=tier, risk_score=risk,
        status=status, model_version=model_version,
        rationale_json=rationale, created_at_utc=now,
    )
    return rec, gate.approved


def _load_mov_artifact(model_version: str) -> dict | None:
    """Load method.pkl artifact. Returns None if not yet trained."""
    mov_path = _MODELS_DIR / model_version / "method.pkl"
    if not mov_path.exists():
        return None
    import pickle as _pkl
    with open(mov_path, "rb") as f:
        return _pkl.load(f)


def _predict_mov(artifact: dict, X: np.ndarray) -> dict[str, float]:
    """Return {ko_tko, sub, dec} calibrated probabilities for one fight (X shape (1,n))."""
    model = artifact["model"]
    calibrators = artifact["calibrators"]
    raw = model.predict(X)  # shape (1, 3)
    cal_raw = np.array([calibrators[c].predict(raw[:, c]) for c in range(3)]).flatten()
    total = cal_raw.sum()
    if total > 0:
        cal_raw = cal_raw / total
    return {"ko_tko": float(cal_raw[0]), "sub": float(cal_raw[1]), "dec": float(cal_raw[2])}


def recommend_ufc_day(on_date: date, model_version: str | None = None) -> UfcRecommendResult:
    """Run UFC moneyline + goes-the-distance recommendations for a given date."""
    result = UfcRecommendResult()
    mv = model_version or _UFC_MODEL_VERSION

    eff_br = effective_bankroll()
    if eff_br == 0.0:
        log.warning("ufc_bankroll_stop_loss_triggered")
        return result

    # Load moneyline artifact (required)
    try:
        artifact = load_moneyline(mv)
    except ModelNotFound:
        log.warning("ufc_model_not_found", model_version=mv)
        result.errors.append(f"No UFC model found for version '{mv}'. Run `sbx train-ufc` first.")
        return result

    # Load MoV artifact (optional — enriches rationale and enables GtD picks)
    mov_artifact = _load_mov_artifact(mv)

    with session_scope() as s:
        games = list_games_for_date(s, on_date, sport="UFC")
        if not games:
            log.info("ufc_no_games", date=on_date.isoformat())
            return result

        delete_ungraded_recs_for_date(s, on_date=on_date, sport="UFC", model_version=mv)

        # Build fighter name → id index
        name_map = _load_fighter_name_map(s)

        # Build GameDTOs for odds fetch
        games_dto = []
        for g in games:
            st = g.start_time_utc
            if st.tzinfo is None:
                st = st.replace(tzinfo=timezone.utc)
            games_dto.append(GameDTO(
                sport="UFC", ext_id=g.ext_id,
                home_team=g.home_team, away_team=g.away_team,
                start_time_utc=st, status=g.status,
                venue=g.venue, source=g.source, raw=None,
            ))

        # Fetch live odds; fall back to stored odds for games the API dropped
        try:
            odds_prov = provider_registry.get("odds", "UFC")
            assert isinstance(odds_prov, OddsProvider)
            odds_map = odds_prov.fetch_odds(games_dto)
        except Exception as e:
            log.warning("ufc_odds_fetch_failed", error=str(e))
            odds_map = {}

        missing_game_ids = [
            g.id for g, g_dto in zip(games, games_dto)
            if not odds_map.get(g_dto.ext_id or "")
        ]
        if missing_game_ids:
            stored = latest_odds_per_game(s, missing_game_ids)
            game_id_to_ext = {g.id: g_dto.ext_id for g, g_dto in zip(games, games_dto)}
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

        feature_keys = artifact["feature_keys"]
        medians = artifact["medians"]
        model = artifact["model"]
        calibrator = artifact["calibrator"]

        # Data-driven confidence inputs from model metadata
        _meta_path = _MODELS_DIR / mv / "metadata.json"
        _meta = json.loads(_meta_path.read_text()) if _meta_path.exists() else {}
        meta_brier = _meta.get("moneyline_metrics", {}).get("brier_score", 0.243)
        cal_score = _calibration_score_from_brier(meta_brier)
        hr_record = hit_rate_for_market("moneyline", "home", sport="UFC", last_n=100, session=s)
        hist_hr = hr_record.rate if hr_record.total >= 10 else 0.50

        exposure = ExposureTracker()
        now = datetime.now(tz=timezone.utc)

        # Fetch news for all fighters on this card (before entering per-game loop)
        news_cache: dict[str, FighterNewsSignal] = {}

        _news_enabled = get_settings().ufc_news_enabled

        def _get_news(name: str) -> FighterNewsSignal:
            if not _news_enabled:
                return FighterNewsSignal(fighter_name=name, available=False)
            if name not in news_cache:
                try:
                    news_cache[name] = fetch_and_analyze(name)
                except Exception:
                    news_cache[name] = FighterNewsSignal(fighter_name=name, available=False)
            return news_cache[name]

        for g, g_dto in zip(games, games_dto):
            result.total_evaluated += 1

            # Match fighters
            fa_id = _match_fighter(g.home_team, name_map)
            fb_id = _match_fighter(g.away_team, name_map)
            if fa_id is None or fb_id is None:
                log.warning(
                    "ufc_fighter_match_failed",
                    home=g.home_team, away=g.away_team,
                )
                result.skipped_no_fighter += 1
                continue

            # Get odds — OddsAPI treats home_team as fighter A
            odds = odds_map.get(g_dto.ext_id or "", [])
            ml_home_q = next((o for o in odds if o.market == "moneyline" and o.side == "home"), None)
            ml_away_q = next((o for o in odds if o.market == "moneyline" and o.side == "away"), None)
            if not ml_home_q or not ml_away_q:
                result.skipped_no_odds += 1
                continue

            # Compute features
            try:
                bout_dt = datetime.combine(on_date, datetime.min.time()).replace(tzinfo=timezone.utc)
                feats = matchup_features(
                    fighter_a_id=fa_id,
                    fighter_b_id=fb_id,
                    bout_date=bout_dt,
                    is_title_fight=False,
                    scheduled_rounds=3,
                )
            except Exception as e:
                result.errors.append(f"features failed for {g.home_team} vs {g.away_team}: {e}")
                continue

            # Build feature vector
            X = np.zeros((1, len(feature_keys)), dtype=np.float32)
            for j, key in enumerate(feature_keys):
                X[0, j] = feats.get(key, medians.get(key, 0.0))

            raw_prob = float(model.predict(X)[0])
            cal_prob = float(np.clip(calibrator.predict(np.array([raw_prob]))[0], 0.15, 0.85))

            home_impl = american_to_implied(ml_home_q.price_american)
            away_impl = american_to_implied(ml_away_q.price_american)
            fair_home, fair_away = devig_shin(home_impl, away_impl)

            # MoV prediction (used to enrich rationale and drive GtD picks)
            mov_probs: dict[str, float] | None = None
            if mov_artifact is not None:
                try:
                    mov_probs = _predict_mov(mov_artifact, X)
                except Exception as e:
                    log.warning("ufc_mov_predict_failed", error=str(e))

            # Fetch news signals (non-fatal)
            news_a = _get_news(g.home_team)
            news_b = _get_news(g.away_team)

            game_key = g.ext_id or f"{g.home_team}_{g.away_team}"
            for side, mp, fp, price, news_sig in [
                ("home", cal_prob, fair_home, ml_home_q.price_american, news_a),
                ("away", 1.0 - cal_prob, fair_away, ml_away_q.price_american, news_b),
            ]:
                rec, approved = _build_rec(
                    game=g, market="moneyline", side=side,
                    model_prob=mp, fair_prob=fp, price_american=price,
                    now=now, model_version=mv,
                    fighter_a_name=g.home_team,
                    fighter_b_name=g.away_team,
                    calibration_score=cal_score,
                    historical_hit_rate=hist_hr,
                    current_bankroll=eff_br,
                    news_signal=news_sig,
                    mov_probs=mov_probs,
                    feat_row=feats,
                )
                # Finish-risk veto: if our pick is a plus-money dog AND the opponent
                # has high finish probability against them, require extra edge.
                if approved and price > 175 and mov_probs is not None:
                    p_finish_against = mov_probs.get("ko_tko", 0) + mov_probs.get("sub", 0)
                    edge_fair = rec.edge  # edge vs fair, post-shrinkage
                    if p_finish_against > 0.55 and edge_fair < 0.12:
                        rec.status = "rejected"
                        rec.rationale_json = {**rec.rationale_json, "gate_reason": "high_finish_risk_dog"}
                        approved = False
                # Exposure cap: only allow one side per fight within daily budget
                if approved and not exposure.can_add_for_game(game_key, rec.suggested_units):
                    rec.status = "rejected"
                    rec.rationale_json = {**rec.rationale_json, "gate_reason": "exposure_cap"}
                    approved = False
                elif approved:
                    exposure.add(game_key, rec.suggested_units)
                s.add(rec)
                if approved:
                    result.approved += 1
                else:
                    result.rejected += 1

            # --- Goes-the-distance picks ---
            if mov_probs is not None:
                tot_over_q = next((o for o in odds if o.market == "total" and o.side == "over"), None)
                tot_under_q = next((o for o in odds if o.market == "total" and o.side == "under"), None)
                if tot_over_q and tot_under_q and tot_over_q.line is not None:
                    line = float(tot_over_q.line)
                    # Only treat as "goes the distance" market when line is 2.5 or 4.5
                    # (full-round decision lines). Other lines are round-specific props.
                    if line in (2.5, 4.5):
                        p_dec = mov_probs["dec"]
                        p_finish = 1.0 - p_dec
                        over_impl = american_to_implied(tot_over_q.price_american)
                        under_impl = american_to_implied(tot_under_q.price_american)
                        fair_over, fair_under = devig_shin(over_impl, under_impl)
                        hr_gtd = hit_rate_for_market("goes_the_distance", "yes", sport="UFC", last_n=100, session=s)
                        hist_hr_gtd = hr_gtd.rate if hr_gtd.total >= 10 else 0.50
                        for side, mp, fp, q in [
                            ("yes", p_dec, fair_over, tot_over_q),
                            ("no", p_finish, fair_under, tot_under_q),
                        ]:
                            rec, approved = _build_rec(
                                game=g, market="goes_the_distance", side=side,
                                model_prob=mp, fair_prob=fp, price_american=q.price_american,
                                now=now, model_version=mv,
                                fighter_a_name=g.home_team,
                                fighter_b_name=g.away_team,
                                calibration_score=cal_score,
                                historical_hit_rate=hist_hr_gtd,
                                current_bankroll=eff_br,
                                mov_probs=mov_probs,
                                feat_row=feats,
                            )
                            if approved and not exposure.can_add_for_game(game_key, rec.suggested_units):
                                rec.status = "rejected"
                                rec.rationale_json = {**rec.rationale_json, "gate_reason": "exposure_cap"}
                                approved = False
                            elif approved:
                                exposure.add(game_key, rec.suggested_units)
                            s.add(rec)
                            if approved:
                                result.approved += 1
                            else:
                                result.rejected += 1

    log.info(
        "ufc_recommend_complete",
        evaluated=result.total_evaluated,
        approved=result.approved,
        rejected=result.rejected,
        skipped_no_fighter=result.skipped_no_fighter,
        skipped_no_odds=result.skipped_no_odds,
    )
    return result
