from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SBX_", env_file=".env", extra="ignore")

    db_url: str = "sqlite:///data/sbx.db"
    data_dir: Path = Path("data")
    cache_dir: Path = Path("data/cache")
    models_dir: Path = Path("data/models")

    use_mocks: bool = True
    odds_api_key: str = ""
    anthropic_api_key: str = ""
    ollama_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    ollama_timeout_s: float = 30.0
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
    parlay_min_joint_ev: float = 0.10
    parlay_max_pairwise_corr: float = 0.35
    parlay_min_joint_prob: float = 0.10
    parlay_max_model_market_gap: float = 0.30

    tier_very_high: float = 80
    tier_high: float = 65
    tier_moderate: float = 50
    tier_low: float = 35

    min_edge: float = 0.02
    min_ev: float = 0.0
    min_confidence: float = 50

    log_level: str = "INFO"
    log_format: str = "console"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
