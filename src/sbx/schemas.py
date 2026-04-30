from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=False)

    @classmethod
    def _require_tz(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("datetime must be timezone-aware")
        return v


class GameDTO(_Base):
    sport: Literal["MLB", "NBA", "NFL", "UFC", "Tennis"]
    ext_id: Optional[str] = None
    home_team: str
    away_team: str
    start_time_utc: datetime
    status: str = "scheduled"
    venue: Optional[str] = None
    source: str
    raw: Optional[dict] = None

    @field_validator("start_time_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class OddsQuoteDTO(_Base):
    market: Literal["moneyline", "runline", "spread", "total"]
    side: Literal["home", "away", "over", "under"]
    line: Optional[float] = None
    price_american: int
    book: str
    captured_at_utc: datetime

    @field_validator("captured_at_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class WeatherDTO(_Base):
    temperature_f: Optional[float] = None
    wind_mph: Optional[float] = None
    wind_dir_deg: Optional[float] = None
    precip_prob: Optional[float] = None
    humidity: Optional[float] = None
    source: str
    captured_at_utc: datetime

    @field_validator("captured_at_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class PlayerStatDTO(_Base):
    ext_id: Optional[str] = None
    name: str
    team_code: Optional[str] = None
    position: Optional[str] = None
    stat_date: datetime
    stats: dict[str, float] = Field(default_factory=dict)
    source: str

    @field_validator("stat_date")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class FeatureSetDTO(_Base):
    game_id: int
    sport: str
    features: dict[str, float] = Field(default_factory=dict)
    computed_at_utc: datetime

    @field_validator("computed_at_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class RecommendationDTO(_Base):
    game_id: int
    sport: str
    market: str
    side: str
    line: Optional[float] = None
    price_american: int
    model_prob: float
    market_prob: float
    edge: float
    ev: float
    kelly_fraction: float
    suggested_units: float
    suggested_stake: float
    confidence: float
    tier: str
    risk_score: float
    status: str = "proposed"
    model_version: str
    rationale: dict
    created_at_utc: datetime

    @field_validator("created_at_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class GameResultDTO(_Base):
    ext_id: str
    home_score: int
    away_score: int
    status: Literal["final", "postponed", "suspended"]
    source: str
    innings_played: Optional[float] = None
