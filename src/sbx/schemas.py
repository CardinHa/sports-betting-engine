from __future__ import annotations

from datetime import datetime
from typing import Literal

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
    ext_id: str | None = None
    home_team: str
    away_team: str
    start_time_utc: datetime
    status: str = "scheduled"
    venue: str | None = None
    source: str
    raw: dict | None = None

    @field_validator("start_time_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class OddsQuoteDTO(_Base):
    market: Literal["moneyline", "runline", "spread", "total"]
    side: Literal["home", "away", "over", "under"]
    line: float | None = None
    price_american: int
    book: str
    captured_at_utc: datetime

    @field_validator("captured_at_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class WeatherDTO(_Base):
    temperature_f: float | None = None
    wind_mph: float | None = None
    wind_dir_deg: float | None = None
    precip_prob: float | None = None
    humidity: float | None = None
    source: str
    captured_at_utc: datetime

    @field_validator("captured_at_utc")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class PlayerStatDTO(_Base):
    ext_id: str | None = None
    name: str
    team_code: str | None = None
    position: str | None = None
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
    line: float | None = None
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


# ---------------------------------------------------------------------------
# UFC DTOs
# ---------------------------------------------------------------------------

class FighterDTO(_Base):
    ext_id: str                       # UFCStats slug
    name: str
    height_in: float | None = None
    reach_in: float | None = None
    stance: str | None = None
    dob: datetime | None = None
    weight_class: str | None = None


class BoutDTO(_Base):
    ext_id: str                       # UFCStats fight slug
    event_name: str
    event_date: datetime
    fighter_a: FighterDTO
    fighter_b: FighterDTO
    weight_class: str | None = None
    scheduled_rounds: int = 3
    is_title_fight: bool = False
    status: str = "scheduled"
    source: str = "ufcstats"

    @field_validator("event_date")
    @classmethod
    def _tz(cls, v: datetime) -> datetime:
        return cls._require_tz(v)


class BoutResultDTO(_Base):
    bout_ext_id: str
    winner_ext_id: str | None = None   # None = draw / NC
    method: str | None = None          # KO/TKO, SUB, DEC, NC, DQ
    end_round: int | None = None
    end_time: str | None = None
    source: str = "ufcstats"


class BoutStatsDTO(_Base):
    bout_ext_id: str
    fighter_ext_id: str
    sig_strikes_landed: int | None = None
    sig_strikes_attempted: int | None = None
    total_strikes_landed: int | None = None
    takedowns_landed: int | None = None
    takedowns_attempted: int | None = None
    sub_attempts: int | None = None
    knockdowns: int | None = None
    ctrl_seconds: int | None = None


class GameResultDTO(_Base):
    ext_id: str
    home_score: int
    away_score: int
    status: Literal["final", "postponed", "suspended"]
    source: str
    innings_played: float | None = None
    home_team: str | None = None
    away_team: str | None = None
