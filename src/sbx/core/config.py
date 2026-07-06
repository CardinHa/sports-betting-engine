from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


_ENV_FILE = Path(__file__).resolve().parents[3] / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SBX_", env_file=str(_ENV_FILE), extra="ignore")

    db_url: str = "sqlite:///data/sbx.db"
    data_dir: Path = Path("data")
    cache_dir: Path = Path("data/cache")
    # Model artifacts actually live at <repo_root>/models (see
    # sbx.models.registry._MODELS_DIR, which anchors to the repo root rather
    # than reading this setting — nothing currently wires this field up to
    # artifact loading). Default corrected to match reality; was "data/models".
    models_dir: Path = Path("models")

    use_mocks: bool = True
    odds_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_model: str = "qwen2.5:7b"
    ollama_url: str = "http://localhost:11434"
    ollama_timeout_s: float = 120.0
    http_timeout: float = 15.0

    bankroll: float = 1000.0
    unit_size: float = 10.0
    kelly_fraction: float = Field(0.25, ge=0.0, le=1.0)
    max_daily_units: float = 10.0
    max_per_game_units: float = 3.0

    tier_units_very_high_edge: float = 3.0
    tier_units_very_high: float = 2.0
    tier_units_high: float = 1.5
    tier_units_moderate: float = 1.0
    tier_units_low: float = 0.5

    parlay_unit_factor: float = 0.5
    parlay_min_joint_ev: float = 0.15   # raised from 0.10; model probs compound overconfidently
    parlay_max_pairwise_corr: float = 0.35
    parlay_min_joint_prob: float = 0.10
    parlay_max_model_market_gap: float = 0.30
    # Each leg's model_prob is discounted by this factor toward 0.5 before computing
    # joint probability in parlay builder. Accounts for compounding miscalibration.
    # E.g. 0.95 means 5% of the way toward 0.5: p_disc = 0.95*p + 0.05*0.5
    parlay_leg_prob_discount: float = 0.92

    tier_very_high: float = 80
    tier_high: float = 65
    tier_moderate: float = 50
    tier_low: float = 35

    min_edge: float = 0.01
    min_ev: float = 0.0
    min_confidence: float = 50
    max_underdog_price: int = 225   # underdogs priced above this are lottery tickets
    big_dog_min_edge: float = 0.05  # lottery-ticket underdogs need this much edge to pass

    # --- Disciplined plus-odds gating (Wave 3 review) ---
    # Default behavior: edge is computed against fair (de-vigged) probability,
    # the model is shrunk toward the market, and plus-odds picks face stricter
    # bars. Disable per-call by passing disciplined=False to final_gate.
    disciplined_gate: bool = True

    # Shrinkage weights (fraction of MODEL prob in blended estimate; rest goes to FAIR).
    # Heavier shrinkage = more deference to market = more conservative on dogs/longshots.
    prior_blend_w_longshot: float = 0.25  # price >= +300 (heavy market deference on dogs)
    prior_blend_w_dog: float = 0.50       # +175..+299
    prior_blend_w_near: float = 0.50      # -150..+174 (model signal is weak; defer more)
    prior_blend_w_heavy_fav: float = 0.65 # < -150 (vig is heaviest here, also defer)

    # Minimum edge over fair_prob, by price bucket.
    min_edge_longshot: float = 0.08
    min_edge_dog: float = 0.05
    min_edge_near: float = 0.025
    min_edge_heavy_fav: float = 0.025

    # Minimum EV (per 1u stake) by price bucket. Longshots need to clear a real bar.
    min_ev_longshot: float = 0.10
    min_ev_dog: float = 0.05
    min_ev_near: float = 0.0
    min_ev_heavy_fav: float = 0.0

    # Probability-ratio cap (shrunk_prob / fair_prob). Above this, treat as model error.
    max_prob_ratio_longshot: float = 1.35
    max_prob_ratio_dog: float = 1.60

    # News veto: refuse bets on any side flagged with negative news (applies both directions).
    news_veto_dog: bool = True

    # Risk score edge saturation reference. In disciplined mode edge is vs-fair (range ~0.02-0.06);
    # in legacy mode it's vigged edge (range ~0.03-0.10). Use 0.06 for disciplined callers.
    risk_score_edge_ref: float = 0.06

    # Set False to skip Ollama news analysis for UFC (fast mode for slow machines).
    ufc_news_enabled: bool = True

    # Kelly-cap multipliers by price bucket (apply to settings.kelly_fraction).
    kelly_cap_longshot_factor: float = 0.25
    kelly_cap_dog_factor: float = 0.50
    kelly_cap_near_factor: float = 1.00       # no reduction for near-even prices
    kelly_cap_heavy_fav_factor: float = 0.75  # heavy favs: deep drawdown risk on losses

    retrain_threshold_mlb: int = 200   # new graded MLB games before auto-retrain fires
    retrain_threshold_ufc: int = 50    # new graded UFC bouts before auto-retrain fires
    auto_retrain: bool = False         # set True to actually execute retrain (default: warn only)
    drift_window: int = 30             # rolling window for live Brier drift check
    drift_warn_threshold: float = 0.20 # 20% relative Brier increase → warn
    drift_alert_threshold: float = 0.40 # 40% relative Brier increase → alert

    log_level: str = "INFO"
    log_format: str = "console"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
