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
    code: Mapped[str] = mapped_column(String(64), primary_key=True)
    league: Mapped[str] = mapped_column(String(16), index=True)
    name: Mapped[str] = mapped_column(String(128))
    venue: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)


class Player(Base):
    __tablename__ = "players"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ext_id: Mapped[Optional[str]] = mapped_column(String(32), index=True, nullable=True)
    name: Mapped[str] = mapped_column(String(64))
    team_code: Mapped[Optional[str]] = mapped_column(String(8), index=True, nullable=True)
    position: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    bats: Mapped[Optional[str]] = mapped_column(String(2), nullable=True)
    throws: Mapped[Optional[str]] = mapped_column(String(2), nullable=True)


class Fighter(Base):
    """UFC fighter. Reconstructed to match sbx.schemas.FighterDTO and the
    upsert_fighter/get_fighter_by_ext_id contracts in sbx.data.repo — this
    table (along with Bout/BoutResult/BoutStats below) was referenced
    throughout sbx.data.repo, sbx.features.ufc_matchup, sbx.features.elo,
    sbx.train.ufc_train and sbx.evaluation.ufc_grader but was missing from
    this module entirely, which broke `import sbx.cli.app` (and therefore
    every CLI command, MLB included) at import time.
    """
    __tablename__ = "fighters"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ext_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    name: Mapped[str] = mapped_column(String(128))
    height_in: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reach_in: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    stance: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    dob: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    weight_class: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)


class Bout(Base):
    """UFC bout/fight. See Fighter docstring above for why this exists."""
    __tablename__ = "bouts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ext_id: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    event_name: Mapped[str] = mapped_column(String(128))
    event_date: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    fighter_a_id: Mapped[int] = mapped_column(Integer, ForeignKey("fighters.id"), index=True)
    fighter_b_id: Mapped[int] = mapped_column(Integer, ForeignKey("fighters.id"), index=True)
    weight_class: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    scheduled_rounds: Mapped[int] = mapped_column(Integer, default=3)
    is_title_fight: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(16), default="scheduled")
    source: Mapped[str] = mapped_column(String(16), default="ufcstats")


class BoutResult(Base):
    """Result of a completed bout. See Fighter docstring above for why this exists."""
    __tablename__ = "bout_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bout_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("bouts.id", ondelete="CASCADE"), unique=True, index=True
    )
    winner_id: Mapped[Optional[int]] = mapped_column(Integer, ForeignKey("fighters.id"), nullable=True)
    method: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    end_round: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_time: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    source: Mapped[str] = mapped_column(String(16), default="ufcstats")


class BoutStats(Base):
    """Per-fighter, per-bout strike/grappling stats. See Fighter docstring above."""
    __tablename__ = "bout_stats"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bout_id: Mapped[int] = mapped_column(Integer, ForeignKey("bouts.id", ondelete="CASCADE"), index=True)
    fighter_id: Mapped[int] = mapped_column(Integer, ForeignKey("fighters.id"), index=True)
    sig_strikes_landed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sig_strikes_attempted: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_strikes_landed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    takedowns_landed: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    takedowns_attempted: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    sub_attempts: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    knockdowns: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    ctrl_seconds: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    __table_args__ = (UniqueConstraint("bout_id", "fighter_id", name="uq_bout_stats"),)


class FighterElo(Base):
    """Current Elo rating per fighter. See Fighter docstring above for why
    this table (and BoutEloSnapshot below) exists — required by
    sbx.features.elo and sbx.features.ufc_matchup."""
    __tablename__ = "fighter_elo"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fighter_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("fighters.id", ondelete="CASCADE"), unique=True, index=True
    )
    elo: Mapped[float] = mapped_column(Float)
    peak_elo: Mapped[float] = mapped_column(Float)
    bouts_counted: Mapped[int] = mapped_column(Integer, default=0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class BoutEloSnapshot(Base):
    """Pre/post-fight Elo snapshot for one fighter in one bout (no future
    leakage — features read the pre-fight snapshot, never the current
    FighterElo, for historical bouts). See Fighter docstring above."""
    __tablename__ = "bout_elo_snapshots"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    bout_id: Mapped[int] = mapped_column(Integer, ForeignKey("bouts.id", ondelete="CASCADE"), index=True)
    fighter_id: Mapped[int] = mapped_column(Integer, ForeignKey("fighters.id"), index=True)
    elo_before: Mapped[float] = mapped_column(Float)
    elo_after: Mapped[float] = mapped_column(Float)
    __table_args__ = (UniqueConstraint("bout_id", "fighter_id", name="uq_bout_elo_snapshot"),)


class Game(Base):
    __tablename__ = "games"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(16), index=True)
    ext_id: Mapped[Optional[str]] = mapped_column(String(64), unique=True, nullable=True)
    home_team: Mapped[str] = mapped_column(String(64), ForeignKey("teams.code"))
    away_team: Mapped[str] = mapped_column(String(64), ForeignKey("teams.code"))
    start_time_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    status: Mapped[str] = mapped_column(String(16), default="scheduled")
    venue: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    source: Mapped[str] = mapped_column(String(32))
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
    result: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    realized_units: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    graded_at_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class ActualResult(Base):
    __tablename__ = "actual_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    game_id: Mapped[int] = mapped_column(Integer, ForeignKey("games.id"), unique=True)
    home_score: Mapped[int] = mapped_column(Integer)
    away_score: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))
    settled_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    source: Mapped[str] = mapped_column(String(16))
    # 9.0 = full regulation, 8.5 = top-9 done & home leading & didn't bat,
    # <8.5 = shortened → void at grade time. None on legacy rows.
    innings_played: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class CliAction(Base):
    __tablename__ = "cli_actions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    command: Mapped[str] = mapped_column(String(64))
    args_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    started_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    ok: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)


class EvaluationRun(Base):
    __tablename__ = "evaluation_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(8), index=True)
    date_from: Mapped[datetime] = mapped_column(DateTime)
    date_to: Mapped[datetime] = mapped_column(DateTime)
    model_version: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    total_recs: Mapped[int] = mapped_column(Integer)
    total_graded: Mapped[int] = mapped_column(Integer)
    brier_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    hit_rate: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    roi_flat: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    roi_tiered: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metrics_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    calibration_points: Mapped[list["CalibrationPoint"]] = relationship(
        back_populates="eval_run", cascade="all, delete-orphan"
    )


class CalibrationPoint(Base):
    __tablename__ = "calibration_points"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    eval_run_id: Mapped[int] = mapped_column(Integer, ForeignKey("evaluation_runs.id", ondelete="CASCADE"), index=True)
    bin_lower: Mapped[float] = mapped_column(Float)
    bin_upper: Mapped[float] = mapped_column(Float)
    mean_predicted: Mapped[float] = mapped_column(Float)
    mean_observed: Mapped[float] = mapped_column(Float)
    count: Mapped[int] = mapped_column(Integer)
    eval_run: Mapped[EvaluationRun] = relationship(back_populates="calibration_points")


class Parlay(Base):
    __tablename__ = "parlays"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sport: Mapped[str] = mapped_column(String(8), index=True)
    template: Mapped[str] = mapped_column(String(16))
    num_legs: Mapped[int] = mapped_column(Integer)
    joint_prob: Mapped[float] = mapped_column(Float)
    market_joint_prob: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    corr_adjustment: Mapped[float] = mapped_column(Float)
    payout_decimal: Mapped[float] = mapped_column(Float)
    suggested_units: Mapped[float] = mapped_column(Float)
    suggested_stake: Mapped[float] = mapped_column(Float)
    confidence: Mapped[float] = mapped_column(Float)
    tier: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), default="proposed")
    result: Mapped[Optional[str]] = mapped_column(String(8), nullable=True)
    realized_units: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    realized_payout: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # The decimal odds actually paid at grading time. Equal to ``payout_decimal``
    # (the pregame quote) when every leg hits outright; when one or more legs
    # push/void, books drop those legs and re-price the parlay to the product
    # of the surviving legs' decimal odds — this column records that reduced
    # price so it's auditable separately from the original quote. None until
    # graded.
    graded_payout_decimal: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String(32))
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    graded_at_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    legs: Mapped[list["ParlayLeg"]] = relationship(back_populates="parlay", cascade="all, delete-orphan")


class RegradeAudit(Base):
    """Sidecar audit trail for ``sbx regrade``.

    Every value the regrade command overwrites is snapshotted here first —
    (table, record id, field, old value, new value, timestamp) — so a
    correction to devig math or grading rules is fully reversible and
    auditable, never a silent overwrite. ``old_value``/``new_value`` are
    stored as strings (the underlying fields are floats or short result
    labels) to keep this table generic across Recommendation and Parlay rows.
    """
    __tablename__ = "regrade_audit"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    table_name: Mapped[str] = mapped_column(String(32), index=True)
    record_id: Mapped[int] = mapped_column(Integer, index=True)
    field: Mapped[str] = mapped_column(String(32))
    old_value: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    new_value: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    regraded_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)


class ParlayLeg(Base):
    __tablename__ = "parlay_legs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    parlay_id: Mapped[int] = mapped_column(Integer, ForeignKey("parlays.id", ondelete="CASCADE"), index=True)
    recommendation_id: Mapped[int] = mapped_column(Integer, ForeignKey("recommendations.id"), index=True)
    leg_order: Mapped[int] = mapped_column(Integer)
    parlay: Mapped[Parlay] = relationship(back_populates="legs")
    __table_args__ = (UniqueConstraint("parlay_id", "leg_order", name="uq_parlay_leg"),)
