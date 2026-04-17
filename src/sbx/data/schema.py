from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Team(Base):
    __tablename__ = "teams"
    code: Mapped[str] = mapped_column(String(8), primary_key=True)
    league: Mapped[str] = mapped_column(String(8), index=True)
    name: Mapped[str] = mapped_column(String(64))
    venue: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)


class Player(Base):
    __tablename__ = "players"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ext_id: Mapped[Optional[str]] = mapped_column(String(32), index=True, nullable=True)
    name: Mapped[str] = mapped_column(String(64))
    team_code: Mapped[Optional[str]] = mapped_column(String(8), index=True, nullable=True)
    position: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    bats: Mapped[Optional[str]] = mapped_column(String(2), nullable=True)
    throws: Mapped[Optional[str]] = mapped_column(String(2), nullable=True)


class Game(Base):
    __tablename__ = "games"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(8), index=True)
    ext_id: Mapped[Optional[str]] = mapped_column(String(32), unique=True, nullable=True)
    home_team: Mapped[str] = mapped_column(String(8), ForeignKey("teams.code"))
    away_team: Mapped[str] = mapped_column(String(8), ForeignKey("teams.code"))
    start_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(16), default="scheduled")
    venue: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(16))
    raw: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    odds: Mapped[list["Odds"]] = relationship(back_populates="game", cascade="all, delete-orphan")


class Odds(Base):
    __tablename__ = "odds"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[int] = mapped_column(Integer, ForeignKey("games.id", ondelete="CASCADE"), index=True)
    market: Mapped[str] = mapped_column(String(16))
    side: Mapped[str] = mapped_column(String(16))
    line: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    price_american: Mapped[int] = mapped_column(Integer)
    book: Mapped[str] = mapped_column(String(16))
    captured_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    game: Mapped[Game] = relationship(back_populates="odds")


class Weather(Base):
    __tablename__ = "weather"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[int] = mapped_column(Integer, ForeignKey("games.id"), unique=True)
    temperature_f: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    wind_mph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    wind_dir_deg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    precip_prob: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    humidity: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    source: Mapped[str] = mapped_column(String(16))
    captured_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class PlayerStat(Base):
    __tablename__ = "player_stats"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    player_id: Mapped[int] = mapped_column(Integer, ForeignKey("players.id"), index=True)
    stat_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    stat_key: Mapped[str] = mapped_column(String(24))
    stat_value: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(16))
    __table_args__ = (UniqueConstraint("player_id", "stat_date", "stat_key", name="uq_player_stat"),)


class Feature(Base):
    __tablename__ = "features"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[int] = mapped_column(Integer, ForeignKey("games.id"), index=True)
    feature_key: Mapped[str] = mapped_column(String(48))
    feature_value: Mapped[float] = mapped_column(Float)
    computed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("game_id", "feature_key", name="uq_feature"),)


class ModelArtifact(Base):
    __tablename__ = "model_artifacts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(8), index=True)
    market: Mapped[str] = mapped_column(String(16), index=True)
    version: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))
    metrics_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    artifact_path: Mapped[str] = mapped_column(String(256))
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    __table_args__ = (UniqueConstraint("sport", "market", "version", name="uq_model_version"),)


class Recommendation(Base):
    __tablename__ = "recommendations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[int] = mapped_column(Integer, ForeignKey("games.id"), index=True)
    sport: Mapped[str] = mapped_column(String(8), index=True)
    market: Mapped[str] = mapped_column(String(16))
    side: Mapped[str] = mapped_column(String(16))
    line: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    price_american: Mapped[int] = mapped_column(Integer)
    model_prob: Mapped[float] = mapped_column(Float)
    market_prob: Mapped[float] = mapped_column(Float)
    edge: Mapped[float] = mapped_column(Float)
    ev: Mapped[float] = mapped_column(Float)
    kelly_fraction: Mapped[float] = mapped_column(Float)
    suggested_units: Mapped[float] = mapped_column(Float)
    suggested_stake: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    tier: Mapped[str] = mapped_column(String(16))
    risk_score: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(16), default="proposed")
    model_version: Mapped[str] = mapped_column(String(32))
    rationale_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class ActualResult(Base):
    __tablename__ = "actual_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[int] = mapped_column(Integer, ForeignKey("games.id"), unique=True)
    home_score: Mapped[int] = mapped_column(Integer)
    away_score: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    settled_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source: Mapped[str] = mapped_column(String(16))


class CliAction(Base):
    __tablename__ = "cli_actions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    command: Mapped[str] = mapped_column(String(64))
    args_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    started_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ok: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
