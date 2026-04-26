# Wave 2a: Result Ingestion + Grading + Evaluation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the feedback loop — ingest actual MLB results, grade recommendations, and compute evaluation metrics (Brier, hit rate, ROI, reliability curve) with parlay-ready schema.

**Architecture:** Extends Wave 1 with a results provider, grading engine, and evaluation module. Schema gains grading columns on Recommendation plus new EvaluationRun, CalibrationPoint, Parlay, and ParlayLeg tables. Shared outcome logic is refactored from history.py into evaluation/outcome.py.

**Tech Stack:** Python 3.12, SQLAlchemy 2.x, Pydantic v2, Typer, rich, pytest

---

### Task 1: Schema — add grading columns to Recommendation + new evaluation tables

**Files:**
- Modify: `src/sbx/data/schema.py:116-138`
- Test: `tests/unit/test_data_db.py`

- [ ] **Step 1: Write failing test**

Add to `tests/unit/test_data_db.py`:

```python
def test_migrate_creates_evaluation_tables():
    from sbx.data.db import get_engine, migrate
    migrate()
    engine = get_engine()
    from sqlalchemy import inspect
    insp = inspect(engine)
    tables = insp.get_table_names()
    assert "evaluation_runs" in tables
    assert "calibration_points" in tables
    assert "parlays" in tables
    assert "parlay_legs" in tables
    # Check grading columns on recommendations
    cols = {c["name"] for c in insp.get_columns("recommendations")}
    assert "result" in cols
    assert "realized_units" in cols
    assert "graded_at_utc" in cols
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_data_db.py::test_migrate_creates_evaluation_tables -v`
Expected: FAIL — columns/tables don't exist yet.

- [ ] **Step 3: Add grading columns to Recommendation**

In `src/sbx/data/schema.py`, add three columns to the `Recommendation` class after `created_at_utc` (line 138):

```python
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
```

- [ ] **Step 4: Add EvaluationRun table**

Add after the `CliAction` class at the bottom of `src/sbx/data/schema.py`:

```python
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
```

- [ ] **Step 5: Add Parlay and ParlayLeg tables**

Add after `CalibrationPoint` in `src/sbx/data/schema.py`:

```python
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
    model_version: Mapped[str] = mapped_column(String(32))
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    graded_at_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    legs: Mapped[list["ParlayLeg"]] = relationship(back_populates="parlay", cascade="all, delete-orphan")


class ParlayLeg(Base):
    __tablename__ = "parlay_legs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    parlay_id: Mapped[int] = mapped_column(Integer, ForeignKey("parlays.id", ondelete="CASCADE"), index=True)
    recommendation_id: Mapped[int] = mapped_column(Integer, ForeignKey("recommendations.id"), index=True)
    leg_order: Mapped[int] = mapped_column(Integer)
    parlay: Mapped[Parlay] = relationship(back_populates="legs")
    __table_args__ = (UniqueConstraint("parlay_id", "leg_order", name="uq_parlay_leg"),)
```

- [ ] **Step 6: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_data_db.py -v`
Expected: PASS

- [ ] **Step 7: Run full test suite to verify no regressions**

Run: `.venv/Scripts/pytest tests/ -v --tb=short`
Expected: All tests PASS (76 existing + 1 new = 77)

- [ ] **Step 8: Commit**

```bash
git add src/sbx/data/schema.py tests/unit/test_data_db.py
git commit -m "feat(schema): add grading columns, EvaluationRun, CalibrationPoint, Parlay, ParlayLeg"
```

---

### Task 2: DTO + provider protocol — GameResultDTO + ResultsProvider

**Files:**
- Modify: `src/sbx/schemas.py:92-117`
- Modify: `src/sbx/providers/base.py:1-72`
- Test: `tests/unit/test_schemas.py`

- [ ] **Step 1: Write failing test**

Add to `tests/unit/test_schemas.py`:

```python
def test_game_result_dto():
    from sbx.schemas import GameResultDTO
    r = GameResultDTO(ext_id="TEST-1", home_score=5, away_score=3, status="final", source="mock")
    assert r.home_score == 5
    assert r.status == "final"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_schemas.py::test_game_result_dto -v`
Expected: FAIL — `GameResultDTO` not found.

- [ ] **Step 3: Add GameResultDTO to schemas.py**

Add after `RecommendationDTO` at the end of `src/sbx/schemas.py`:

```python
class GameResultDTO(_Base):
    ext_id: str
    home_score: int
    away_score: int
    status: Literal["final", "postponed", "suspended"]
    source: str
```

- [ ] **Step 4: Add ResultsProvider protocol to providers/base.py**

In `src/sbx/providers/base.py`, add after the `PlayerStatsProvider` protocol (after line 28):

```python
@runtime_checkable
class ResultsProvider(Protocol):
    def fetch_results(self, on_date: date) -> list["GameResultDTO"]: ...
```

Also update the import at line 8 to include `GameResultDTO`:

```python
from sbx.schemas import GameDTO, GameResultDTO, OddsQuoteDTO, PlayerStatDTO, WeatherDTO
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_schemas.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/sbx/schemas.py src/sbx/providers/base.py tests/unit/test_schemas.py
git commit -m "feat(schemas): GameResultDTO + ResultsProvider protocol"
```

---

### Task 3: Mock results provider

**Files:**
- Create: `src/sbx/providers/mock/mock_results.py`
- Modify: `src/sbx/providers/base.py:51-72`
- Test: `tests/unit/test_mock_results.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_mock_results.py`:

```python
from datetime import date

from sbx.providers.mock.mock_results import MockResultsProvider


def test_mock_results_returns_five_games():
    prov = MockResultsProvider()
    results = prov.fetch_results(date(2026, 4, 17))
    assert len(results) == 5
    for r in results:
        assert r.status == "final"
        assert 0 <= r.home_score <= 15
        assert 0 <= r.away_score <= 15
        assert r.source == "mock"


def test_mock_results_deterministic():
    prov = MockResultsProvider()
    r1 = prov.fetch_results(date(2026, 4, 17))
    r2 = prov.fetch_results(date(2026, 4, 17))
    for a, b in zip(r1, r2):
        assert a.home_score == b.home_score
        assert a.away_score == b.away_score
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_mock_results.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement MockResultsProvider**

Create `src/sbx/providers/mock/mock_results.py`:

```python
from __future__ import annotations

import hashlib
from datetime import date

from sbx.providers.mock.mock_schedule import MockScheduleProvider
from sbx.schemas import GameResultDTO


class MockResultsProvider:
    def fetch_results(self, on_date: date) -> list[GameResultDTO]:
        games = MockScheduleProvider().fetch_schedule(on_date)
        results = []
        for g in games:
            if not g.ext_id:
                continue
            h = int(hashlib.sha256(g.ext_id.encode()).hexdigest()[:8], 16)
            home_score = (h % 8) + 1
            away_score = ((h >> 8) % 7) + 1
            if home_score == away_score:
                home_score += 1
            results.append(GameResultDTO(
                ext_id=g.ext_id,
                home_score=home_score,
                away_score=away_score,
                status="final",
                source="mock",
            ))
        return results
```

- [ ] **Step 4: Register MockResultsProvider in register_default_providers**

In `src/sbx/providers/base.py`, modify `register_default_providers` to register the results provider. In the `if s.use_mocks:` block (around line 55), add:

```python
        from sbx.providers.mock.mock_results import MockResultsProvider
        provider_registry.register("results", "MLB", MockResultsProvider())
```

And in the else block (around line 68), add the same:

```python
    from sbx.providers.mock.mock_results import MockResultsProvider
    provider_registry.register("results", "MLB", MockResultsProvider())
```

- [ ] **Step 5: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_mock_results.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/sbx/providers/mock/mock_results.py src/sbx/providers/base.py tests/unit/test_mock_results.py
git commit -m "feat(providers): mock results provider with deterministic seeded scores"
```

---

### Task 4: Repo helper — upsert_actual_result

**Files:**
- Modify: `src/sbx/data/repo.py:1-108`
- Test: `tests/unit/test_data_repo.py`

- [ ] **Step 1: Write failing test**

Add to `tests/unit/test_data_repo.py`:

```python
def test_upsert_actual_result_idempotent():
    from sbx.data.db import migrate, session_scope
    from sbx.data.repo import upsert_actual_result, upsert_game, upsert_team
    from sbx.data.schema import ActualResult
    from datetime import datetime, timezone

    migrate()
    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        g = upsert_game(s, sport="MLB", ext_id="RES-1", home_team="NYY", away_team="BOS",
                        start_time_utc=now, source="mock")
        r1 = upsert_actual_result(s, game_id=g.id, home_score=5, away_score=3,
                                   status="final", settled_at_utc=now, source="mock")
        assert r1.home_score == 5
        r2 = upsert_actual_result(s, game_id=g.id, home_score=6, away_score=2,
                                   status="final", settled_at_utc=now, source="mock")
        assert r2.home_score == 6
        assert s.query(ActualResult).count() == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_data_repo.py::test_upsert_actual_result_idempotent -v`
Expected: FAIL — `upsert_actual_result` not found.

- [ ] **Step 3: Implement upsert_actual_result**

Add to `src/sbx/data/repo.py` after `latest_odds_for_game`. Also add `ActualResult` to the import on line 8:

```python
from sbx.data.schema import ActualResult, Game, Odds, Team
```

Then add:

```python
def upsert_actual_result(
    session: Session,
    *,
    game_id: int,
    home_score: int,
    away_score: int,
    status: str,
    settled_at_utc: datetime,
    source: str,
) -> ActualResult:
    existing = session.scalar(select(ActualResult).where(ActualResult.game_id == game_id))
    if existing is None:
        ar = ActualResult(
            game_id=game_id, home_score=home_score, away_score=away_score,
            status=status, settled_at_utc=settled_at_utc, source=source,
        )
        session.add(ar)
    else:
        existing.home_score = home_score
        existing.away_score = away_score
        existing.status = status
        existing.settled_at_utc = settled_at_utc
        existing.source = source
        ar = existing
    session.flush()
    return ar
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_data_repo.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/data/repo.py tests/unit/test_data_repo.py
git commit -m "feat(repo): upsert_actual_result with idempotent upsert by game_id"
```

---

### Task 5: Results ingest pipeline

**Files:**
- Create: `src/sbx/pipelines/results_mlb.py`
- Test: `tests/unit/test_pipelines_results.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_pipelines_results.py`:

```python
from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import ActualResult
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


def test_ingest_results_stores_actual_results():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    result = ingest_results_mlb(date(2026, 4, 17))
    assert result.results_stored >= 3
    with session_scope() as s:
        assert s.query(ActualResult).count() == result.results_stored


def test_ingest_results_idempotent():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    r1 = ingest_results_mlb(date(2026, 4, 17))
    r2 = ingest_results_mlb(date(2026, 4, 17))
    assert r2.results_stored == r1.results_stored
    with session_scope() as s:
        assert s.query(ActualResult).count() == r1.results_stored
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_pipelines_results.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement ingest_results_mlb**

Create `src/sbx/pipelines/results_mlb.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from sbx.core.logging import get_logger
from sbx.data.db import migrate, session_scope
from sbx.data.repo import get_game_by_ext_id, upsert_actual_result
from sbx.providers.base import ResultsProvider, provider_registry

log = get_logger(__name__)


@dataclass
class ResultsIngestResult:
    results_stored: int = 0
    games_not_found: int = 0
    errors: list[str] = field(default_factory=list)


def ingest_results_mlb(on_date: date) -> ResultsIngestResult:
    migrate()
    result = ResultsIngestResult()
    prov = provider_registry.get("results", "MLB")
    assert isinstance(prov, ResultsProvider)
    game_results = prov.fetch_results(on_date)
    log.info("results_fetched", date=on_date.isoformat(), count=len(game_results))

    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        for gr in game_results:
            game = get_game_by_ext_id(s, gr.ext_id)
            if game is None:
                result.games_not_found += 1
                continue
            upsert_actual_result(
                s,
                game_id=game.id,
                home_score=gr.home_score,
                away_score=gr.away_score,
                status=gr.status,
                settled_at_utc=now,
                source=gr.source,
            )
            result.results_stored += 1

    log.info("results_ingested", stored=result.results_stored, not_found=result.games_not_found)
    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_pipelines_results.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/pipelines/results_mlb.py tests/unit/test_pipelines_results.py
git commit -m "feat(pipelines): MLB results ingestion — fetch scores, persist ActualResult"
```

---

### Task 6: Shared outcome logic — evaluation/outcome.py

**Files:**
- Create: `src/sbx/evaluation/__init__.py`
- Create: `src/sbx/evaluation/outcome.py`
- Test: `tests/unit/test_outcome.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_outcome.py`:

```python
from sbx.evaluation.outcome import determine_outcome


def test_moneyline_home_hit():
    assert determine_outcome("moneyline", "home", None, 5, 3, "final") == "hit"


def test_moneyline_home_miss():
    assert determine_outcome("moneyline", "home", None, 2, 5, "final") == "miss"


def test_moneyline_tie_push():
    assert determine_outcome("moneyline", "home", None, 4, 4, "final") == "push"


def test_moneyline_away_hit():
    assert determine_outcome("moneyline", "away", None, 2, 5, "final") == "hit"


def test_runline_home_hit():
    assert determine_outcome("runline", "home", -1.5, 5, 3, "final") == "hit"


def test_runline_home_miss():
    assert determine_outcome("runline", "home", -1.5, 4, 3, "final") == "miss"


def test_runline_push():
    assert determine_outcome("runline", "home", -2.0, 5, 3, "final") == "push"


def test_total_over_hit():
    assert determine_outcome("total", "over", 8.5, 5, 4, "final") == "hit"


def test_total_over_miss():
    assert determine_outcome("total", "over", 8.5, 4, 4, "final") == "miss"


def test_total_push():
    assert determine_outcome("total", "over", 9.0, 5, 4, "final") == "push"


def test_total_under_hit():
    assert determine_outcome("total", "under", 8.5, 4, 4, "final") == "hit"


def test_postponed_is_void():
    assert determine_outcome("moneyline", "home", None, 0, 0, "postponed") == "void"


def test_suspended_is_void():
    assert determine_outcome("moneyline", "home", None, 0, 0, "suspended") == "void"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_outcome.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement determine_outcome**

Create `src/sbx/evaluation/__init__.py` (empty).

Create `src/sbx/evaluation/outcome.py`:

```python
from __future__ import annotations


def determine_outcome(
    market: str,
    side: str,
    line: float | None,
    home_score: int,
    away_score: int,
    game_status: str,
) -> str:
    if game_status in ("postponed", "suspended"):
        return "void"

    if market == "moneyline":
        diff = home_score - away_score
        if diff == 0:
            return "push"
        if side == "home":
            return "hit" if diff > 0 else "miss"
        return "hit" if diff < 0 else "miss"

    elif market == "runline":
        rl = line if line is not None else -1.5
        diff = home_score - away_score
        if side == "home":
            margin = diff + rl
        else:
            margin = -diff + abs(rl)
        if margin == 0:
            return "push"
        return "hit" if margin > 0 else "miss"

    elif market == "total":
        total = home_score + away_score
        tl = line if line is not None else 8.5
        if total == tl:
            return "push"
        if side == "over":
            return "hit" if total > tl else "miss"
        return "hit" if total < tl else "miss"

    return "void"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_outcome.py -v`
Expected: PASS

- [ ] **Step 5: Refactor history.py to use determine_outcome**

Replace `_did_hit` in `src/sbx/history.py` with a call to `determine_outcome`:

```python
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Recommendation
from sbx.evaluation.outcome import determine_outcome


@dataclass(frozen=True)
class HitRate:
    total: int
    hits: int
    rate: float


def hit_rate_for_market(
    market: str,
    side: str,
    sport: str = "MLB",
    team_code: str | None = None,
    last_n: int | None = None,
) -> HitRate:
    with session_scope() as s:
        stmt = (
            select(Recommendation, ActualResult)
            .join(ActualResult, Recommendation.game_id == ActualResult.game_id)
            .where(Recommendation.sport == sport)
            .where(Recommendation.market == market)
            .where(Recommendation.side == side)
            .where(Recommendation.status == "settled")
        )
        rows = list(s.execute(stmt))
        if last_n:
            rows = rows[-last_n:]
        if not rows:
            return HitRate(total=0, hits=0, rate=0.0)
        hits = 0
        for rec, res in rows:
            outcome = determine_outcome(
                rec.market, rec.side, rec.line,
                res.home_score, res.away_score, res.status,
            )
            if outcome == "hit":
                hits += 1
        return HitRate(total=len(rows), hits=hits, rate=hits / len(rows))
```

- [ ] **Step 6: Run full test suite to verify refactor is clean**

Run: `.venv/Scripts/pytest tests/ -v --tb=short`
Expected: All PASS (existing history test still works)

- [ ] **Step 7: Commit**

```bash
git add src/sbx/evaluation/__init__.py src/sbx/evaluation/outcome.py src/sbx/history.py tests/unit/test_outcome.py
git commit -m "feat(evaluation): shared outcome logic, refactor history.py to use it"
```

---

### Task 7: Grading engine

**Files:**
- Create: `src/sbx/evaluation/grader.py`
- Test: `tests/unit/test_grader.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_grader.py`:

```python
from datetime import date, datetime, timezone

from sbx.data.db import migrate, session_scope
from sbx.data.repo import upsert_actual_result, upsert_game, upsert_team
from sbx.data.schema import Recommendation
from sbx.evaluation.grader import grade_recommendations


def _setup_graded_scenario():
    migrate()
    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        g = upsert_game(s, sport="MLB", ext_id="GRADE-1", home_team="NYY", away_team="BOS",
                        start_time_utc=now, source="mock")
        s.add(Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-140, model_prob=0.60, market_prob=0.55,
            edge=0.05, ev=0.05, kelly_fraction=0.10,
            suggested_units=1.5, suggested_stake=15.0,
            confidence=70, tier="High", risk_score=0.3,
            status="proposed", model_version="v1",
            rationale_json={}, created_at_utc=now,
        ))
        s.add(Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-140, model_prob=0.60, market_prob=0.55,
            edge=0.05, ev=0.05, kelly_fraction=0.10,
            suggested_units=0.0, suggested_stake=0.0,
            confidence=30, tier="Pass", risk_score=0.8,
            status="rejected", model_version="v1",
            rationale_json={}, created_at_utc=now,
        ))
        upsert_actual_result(s, game_id=g.id, home_score=5, away_score=3,
                             status="final", settled_at_utc=now, source="mock")


def test_grade_proposed_becomes_settled():
    _setup_graded_scenario()
    result = grade_recommendations(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total >= 1
    assert result.hits >= 1
    with session_scope() as s:
        settled = s.query(Recommendation).filter(Recommendation.status == "settled").all()
        assert len(settled) >= 1
        for r in settled:
            assert r.result == "hit"
            assert r.realized_units == 1.5
            assert r.graded_at_utc is not None


def test_grade_rejected_stays_rejected():
    _setup_graded_scenario()
    grade_recommendations(date(2026, 4, 17), date(2026, 4, 18))
    with session_scope() as s:
        rejected = s.query(Recommendation).filter(Recommendation.status == "rejected").all()
        for r in rejected:
            assert r.result == "hit"
            assert r.realized_units == 0.0


def test_grade_idempotent():
    _setup_graded_scenario()
    r1 = grade_recommendations(date(2026, 4, 17), date(2026, 4, 18))
    r2 = grade_recommendations(date(2026, 4, 17), date(2026, 4, 18))
    assert r2.total == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_grader.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement grader**

Create `src/sbx/evaluation/grader.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Game, Recommendation
from sbx.evaluation.outcome import determine_outcome


@dataclass
class GradeResult:
    total: int = 0
    hits: int = 0
    misses: int = 0
    pushes: int = 0
    voids: int = 0


def grade_recommendations(date_from: date, date_to: date) -> GradeResult:
    result = GradeResult()
    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc)
    now = datetime.now(tz=timezone.utc)

    with session_scope() as s:
        stmt = (
            select(Recommendation, ActualResult)
            .join(Game, Recommendation.game_id == Game.id)
            .join(ActualResult, Game.id == ActualResult.game_id)
            .where(Game.start_time_utc >= start)
            .where(Game.start_time_utc < end)
            .where(Recommendation.result.is_(None))
        )
        rows = list(s.execute(stmt))

        for rec, actual in rows:
            outcome = determine_outcome(
                rec.market, rec.side, rec.line,
                actual.home_score, actual.away_score, actual.status,
            )
            rec.result = outcome
            rec.graded_at_utc = now

            if rec.status == "proposed":
                if outcome == "hit":
                    rec.realized_units = rec.suggested_units
                elif outcome == "miss":
                    rec.realized_units = -rec.suggested_units
                else:
                    rec.realized_units = 0.0
                rec.status = "settled"
            else:
                rec.realized_units = 0.0

            result.total += 1
            if outcome == "hit":
                result.hits += 1
            elif outcome == "miss":
                result.misses += 1
            elif outcome == "push":
                result.pushes += 1
            else:
                result.voids += 1

    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_grader.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/grader.py tests/unit/test_grader.py
git commit -m "feat(evaluation): grading engine — join recs to outcomes, set result + realized_units"
```

---

### Task 8: Evaluation metrics — Brier, hit rate, ROI, reliability curve

**Files:**
- Create: `src/sbx/evaluation/metrics.py`
- Test: `tests/unit/test_metrics.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_metrics.py`:

```python
import pytest

from sbx.evaluation.metrics import (
    CalibrationBin,
    HitRateRow,
    RoiResult,
    brier_score,
    hit_rate_breakdown,
    reliability_curve,
    roi_flat,
    roi_tiered,
)


def _make_recs():
    return [
        {"model_prob": 0.70, "result": "hit", "market": "moneyline", "tier": "High",
         "suggested_units": 1.5, "status": "settled"},
        {"model_prob": 0.60, "result": "miss", "market": "moneyline", "tier": "Moderate",
         "suggested_units": 1.0, "status": "settled"},
        {"model_prob": 0.55, "result": "hit", "market": "total", "tier": "High",
         "suggested_units": 1.5, "status": "settled"},
        {"model_prob": 0.80, "result": "hit", "market": "moneyline", "tier": "Very High",
         "suggested_units": 2.0, "status": "settled"},
        {"model_prob": 0.50, "result": "miss", "market": "runline", "tier": "Low",
         "suggested_units": 0.5, "status": "settled"},
    ]


def test_brier_score_known():
    recs = _make_recs()
    b = brier_score(recs)
    assert 0.0 <= b <= 1.0
    expected = ((0.70 - 1)**2 + (0.60 - 0)**2 + (0.55 - 1)**2 + (0.80 - 1)**2 + (0.50 - 0)**2) / 5
    assert b == pytest.approx(expected, abs=0.001)


def test_hit_rate_by_market():
    recs = _make_recs()
    rows = hit_rate_breakdown(recs, "market")
    by_name = {r.group: r for r in rows}
    assert by_name["moneyline"].hits == 2
    assert by_name["moneyline"].total == 3
    assert by_name["total"].hits == 1


def test_hit_rate_by_tier():
    recs = _make_recs()
    rows = hit_rate_breakdown(recs, "tier")
    by_name = {r.group: r for r in rows}
    assert by_name["High"].hits == 2
    assert by_name["Very High"].hits == 1


def test_roi_flat():
    recs = _make_recs()
    r = roi_flat(recs)
    assert r.total_staked == 5.0
    assert r.total_returned == 3.0
    assert r.roi_pct == pytest.approx(-40.0)


def test_roi_tiered():
    recs = _make_recs()
    r = roi_tiered(recs)
    assert r.total_staked == pytest.approx(6.5)
    returned = 1.5 + 0 + 1.5 + 2.0 + 0
    assert r.total_returned == pytest.approx(returned)


def test_reliability_curve_bins():
    recs = _make_recs()
    bins = reliability_curve(recs, n_bins=5)
    assert len(bins) == 5
    for b in bins:
        assert b.bin_lower < b.bin_upper
    total_count = sum(b.count for b in bins)
    assert total_count == 5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_metrics.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement evaluation metrics**

Create `src/sbx/evaluation/metrics.py`:

```python
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class HitRateRow:
    group: str
    total: int
    hits: int
    rate: float


@dataclass(frozen=True)
class RoiResult:
    total_staked: float
    total_returned: float
    roi_pct: float


@dataclass(frozen=True)
class CalibrationBin:
    bin_lower: float
    bin_upper: float
    mean_predicted: float
    mean_observed: float
    count: int


def brier_score(recs: list[dict]) -> float:
    if not recs:
        return 0.0
    total = 0.0
    for r in recs:
        outcome = 1.0 if r["result"] == "hit" else 0.0
        total += (r["model_prob"] - outcome) ** 2
    return total / len(recs)


def hit_rate_breakdown(recs: list[dict], group_by: str) -> list[HitRateRow]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        if r.get("status") not in ("settled",):
            continue
        if group_by == "market":
            key = r["market"]
        elif group_by == "tier":
            key = r["tier"]
        elif group_by == "market_tier":
            key = f"{r['market']}/{r['tier']}"
        elif group_by == "model_version":
            key = r.get("model_version", "unknown")
        else:
            key = "all"
        groups[key].append(r)

    rows = []
    for name, group_recs in sorted(groups.items()):
        hits = sum(1 for r in group_recs if r["result"] == "hit")
        total = len(group_recs)
        rows.append(HitRateRow(group=name, total=total, hits=hits, rate=hits / total if total else 0.0))
    return rows


def roi_flat(recs: list[dict]) -> RoiResult:
    settled = [r for r in recs if r.get("status") == "settled"]
    staked = float(len(settled))
    returned = sum(1.0 if r["result"] == "hit" else 0.0 for r in settled)
    pct = ((returned - staked) / staked * 100) if staked > 0 else 0.0
    return RoiResult(total_staked=staked, total_returned=returned, roi_pct=round(pct, 2))


def roi_tiered(recs: list[dict]) -> RoiResult:
    settled = [r for r in recs if r.get("status") == "settled"]
    staked = sum(r["suggested_units"] for r in settled)
    returned = sum(r["suggested_units"] if r["result"] == "hit" else 0.0 for r in settled)
    pct = ((returned - staked) / staked * 100) if staked > 0 else 0.0
    return RoiResult(total_staked=round(staked, 4), total_returned=round(returned, 4), roi_pct=round(pct, 2))


def reliability_curve(recs: list[dict], n_bins: int = 10) -> list[CalibrationBin]:
    bins: list[CalibrationBin] = []
    width = 1.0 / n_bins
    for i in range(n_bins):
        lo = i * width
        hi = (i + 1) * width
        in_bin = [r for r in recs if lo <= r["model_prob"] < hi or (i == n_bins - 1 and r["model_prob"] == hi)]
        if not in_bin:
            bins.append(CalibrationBin(bin_lower=lo, bin_upper=hi, mean_predicted=0.0, mean_observed=0.0, count=0))
            continue
        mean_pred = sum(r["model_prob"] for r in in_bin) / len(in_bin)
        mean_obs = sum(1.0 if r["result"] == "hit" else 0.0 for r in in_bin) / len(in_bin)
        bins.append(CalibrationBin(bin_lower=lo, bin_upper=hi, mean_predicted=round(mean_pred, 4),
                                    mean_observed=round(mean_obs, 4), count=len(in_bin)))
    return bins
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_metrics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/metrics.py tests/unit/test_metrics.py
git commit -m "feat(evaluation): Brier score, hit rate breakdown, ROI, reliability curve metrics"
```

---

### Task 9: Parlay evaluation metrics

**Files:**
- Create: `src/sbx/evaluation/parlay_metrics.py`
- Test: `tests/unit/test_parlay_metrics.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_metrics.py`:

```python
from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
    parlay_correlation_flags,
    parlay_hit_rate_by_legs,
    parlay_payout_analysis,
    parlay_prob_analysis,
)


def _make_parlays():
    return [
        {"num_legs": 2, "template": "conservative", "result": "hit", "status": "settled",
         "joint_prob": 0.30, "market_joint_prob": 0.25, "corr_adjustment": 0.05,
         "payout_decimal": 3.5, "suggested_stake": 5.0, "realized_payout": 17.5},
        {"num_legs": 2, "template": "conservative", "result": "miss", "status": "settled",
         "joint_prob": 0.28, "market_joint_prob": 0.22, "corr_adjustment": 0.08,
         "payout_decimal": 4.0, "suggested_stake": 5.0, "realized_payout": 0.0},
        {"num_legs": 3, "template": "balanced", "result": "miss", "status": "settled",
         "joint_prob": 0.12, "market_joint_prob": 0.10, "corr_adjustment": 0.18,
         "payout_decimal": 8.0, "suggested_stake": 2.5, "realized_payout": 0.0},
    ]


def test_parlay_hit_rate_by_legs():
    rows = parlay_hit_rate_by_legs(_make_parlays())
    by_legs = {r.num_legs: r for r in rows}
    assert by_legs[2].hits == 1
    assert by_legs[2].total == 2
    assert by_legs[3].hits == 0


def test_parlay_payout_analysis():
    rows = parlay_payout_analysis(_make_parlays())
    by_tpl = {r.template: r for r in rows}
    assert "conservative" in by_tpl
    assert by_tpl["conservative"].total == 2


def test_parlay_prob_analysis():
    rows = parlay_prob_analysis(_make_parlays())
    assert len(rows) >= 1
    for r in rows:
        assert r.avg_model_prob > 0
        assert r.prob_gap == r.avg_model_prob - r.avg_market_prob


def test_parlay_correlation_flags():
    flags = parlay_correlation_flags(_make_parlays(), threshold=0.15)
    assert len(flags) == 1
    assert flags[0].corr_adjustment == 0.18


def test_empty_parlays_return_empty():
    assert parlay_hit_rate_by_legs([]) == []
    assert parlay_payout_analysis([]) == []
    assert parlay_prob_analysis([]) == []
    assert parlay_correlation_flags([]) == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_metrics.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement parlay metrics**

Create `src/sbx/evaluation/parlay_metrics.py`:

```python
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class ParlayHitRateRow:
    num_legs: int
    total: int
    hits: int
    rate: float


@dataclass(frozen=True)
class ParlayPayoutRow:
    template: str
    total: int
    expected_payout_avg: float
    realized_payout_avg: float
    edge_realized: float


@dataclass(frozen=True)
class ParlayProbRow:
    template: str
    num_legs: int
    avg_model_prob: float
    avg_market_prob: float
    prob_gap: float


@dataclass(frozen=True)
class CorrFlag:
    parlay_id: int
    corr_adjustment: float
    result: str
    note: str


def parlay_hit_rate_by_legs(parlays: list[dict]) -> list[ParlayHitRateRow]:
    if not parlays:
        return []
    groups: dict[int, list[dict]] = defaultdict(list)
    for p in parlays:
        if p.get("status") == "settled":
            groups[p["num_legs"]].append(p)
    rows = []
    for legs, group in sorted(groups.items()):
        hits = sum(1 for p in group if p["result"] == "hit")
        rows.append(ParlayHitRateRow(num_legs=legs, total=len(group), hits=hits,
                                      rate=hits / len(group) if group else 0.0))
    return rows


def parlay_payout_analysis(parlays: list[dict]) -> list[ParlayPayoutRow]:
    if not parlays:
        return []
    groups: dict[str, list[dict]] = defaultdict(list)
    for p in parlays:
        if p.get("status") == "settled":
            groups[p["template"]].append(p)
    rows = []
    for tpl, group in sorted(groups.items()):
        exp_avg = sum(p["payout_decimal"] * p["suggested_stake"] for p in group) / len(group)
        real_avg = sum(p["realized_payout"] for p in group) / len(group)
        edge = ((real_avg - exp_avg) / exp_avg * 100) if exp_avg > 0 else 0.0
        rows.append(ParlayPayoutRow(template=tpl, total=len(group),
                                     expected_payout_avg=round(exp_avg, 2),
                                     realized_payout_avg=round(real_avg, 2),
                                     edge_realized=round(edge, 2)))
    return rows


def parlay_prob_analysis(parlays: list[dict]) -> list[ParlayProbRow]:
    if not parlays:
        return []
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for p in parlays:
        if p.get("status") == "settled":
            groups[(p["template"], p["num_legs"])].append(p)
    rows = []
    for (tpl, legs), group in sorted(groups.items()):
        avg_model = sum(p["joint_prob"] for p in group) / len(group)
        avg_market = sum(p.get("market_joint_prob", 0.0) or 0.0 for p in group) / len(group)
        rows.append(ParlayProbRow(template=tpl, num_legs=legs,
                                   avg_model_prob=round(avg_model, 4),
                                   avg_market_prob=round(avg_market, 4),
                                   prob_gap=round(avg_model - avg_market, 4)))
    return rows


def parlay_correlation_flags(parlays: list[dict], threshold: float = 0.15) -> list[CorrFlag]:
    if not parlays:
        return []
    flags = []
    for i, p in enumerate(parlays):
        if p.get("status") != "settled":
            continue
        if p["corr_adjustment"] > threshold:
            pid = p.get("id", i)
            note = (f"high correlation adjustment ({p['corr_adjustment']:.2f}) and "
                    f"{'missed' if p['result'] == 'miss' else 'hit'} — "
                    f"{'independence assumption may be wrong' if p['result'] == 'miss' else 'correlation worked in favor'}")
            flags.append(CorrFlag(parlay_id=pid, corr_adjustment=p["corr_adjustment"],
                                   result=p["result"], note=note))
    return flags
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_metrics.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/parlay_metrics.py tests/unit/test_parlay_metrics.py
git commit -m "feat(evaluation): parlay metrics — hit rate by legs, payout, prob analysis, corr flags"
```

---

### Task 10: Evaluation report orchestrator

**Files:**
- Create: `src/sbx/evaluation/report.py`
- Test: `tests/unit/test_eval_report.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_eval_report.py`:

```python
from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import EvaluationRun, CalibrationPoint
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


def test_build_evaluation_report_end_to_end():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    recommend_mlb_day(date(2026, 4, 17))
    ingest_results_mlb(date(2026, 4, 17))

    report = build_evaluation_report(date(2026, 4, 17), date(2026, 4, 18))

    assert report.grade_result.total >= 1
    assert 0.0 <= report.brier <= 1.0
    assert len(report.hit_rates) >= 1
    assert report.roi_flat.total_staked > 0
    assert len(report.calibration) >= 1

    with session_scope() as s:
        runs = s.query(EvaluationRun).all()
        assert len(runs) == 1
        assert runs[0].brier_score is not None
        pts = s.query(CalibrationPoint).all()
        assert len(pts) == 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_eval_report.py -v`
Expected: FAIL — module doesn't exist.

- [ ] **Step 3: Implement evaluation report orchestrator**

Create `src/sbx/evaluation/report.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

from sbx.data.db import session_scope
from sbx.data.schema import (
    CalibrationPoint as CalibrationPointModel,
    EvaluationRun,
    Game,
    Parlay,
    Recommendation,
)
from sbx.evaluation.grader import GradeResult, grade_recommendations
from sbx.evaluation.metrics import (
    CalibrationBin,
    HitRateRow,
    RoiResult,
    brier_score,
    hit_rate_breakdown,
    reliability_curve,
    roi_flat,
    roi_tiered,
)
from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
    parlay_correlation_flags,
    parlay_hit_rate_by_legs,
    parlay_payout_analysis,
    parlay_prob_analysis,
)


@dataclass
class EvaluationReport:
    date_from: date
    date_to: date
    grade_result: GradeResult
    brier: float
    hit_rates: list[HitRateRow]
    roi_flat: RoiResult
    roi_tiered: RoiResult
    calibration: list[CalibrationBin]
    parlay_hit_rates: list[ParlayHitRateRow] = field(default_factory=list)
    parlay_payouts: list[ParlayPayoutRow] = field(default_factory=list)
    parlay_probs: list[ParlayProbRow] = field(default_factory=list)
    parlay_corr_flags: list[CorrFlag] = field(default_factory=list)


def build_evaluation_report(
    date_from: date,
    date_to: date,
    model_version: str | None = None,
) -> EvaluationReport:
    gr = grade_recommendations(date_from, date_to)

    start_dt = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end_dt = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc)

    with session_scope() as s:
        stmt = s.query(Recommendation).join(Game, Recommendation.game_id == Game.id).filter(
            Game.start_time_utc >= start_dt,
            Game.start_time_utc < end_dt,
            Recommendation.result.isnot(None),
        )
        if model_version:
            stmt = stmt.filter(Recommendation.model_version == model_version)
        recs_orm = stmt.all()

        rec_dicts = [
            {
                "model_prob": r.model_prob,
                "result": r.result,
                "market": r.market,
                "tier": r.tier,
                "suggested_units": r.suggested_units,
                "status": r.status,
                "model_version": r.model_version,
            }
            for r in recs_orm
        ]

        b = brier_score(rec_dicts)
        hr_market = hit_rate_breakdown(rec_dicts, "market")
        hr_tier = hit_rate_breakdown(rec_dicts, "tier")
        hit_rates = hr_market + hr_tier
        rf = roi_flat(rec_dicts)
        rt = roi_tiered(rec_dicts)
        cal = reliability_curve(rec_dicts, n_bins=10)

        parlay_orm = s.query(Parlay).filter(
            Parlay.created_at_utc >= start_dt,
            Parlay.created_at_utc < end_dt,
            Parlay.result.isnot(None),
        ).all()
        parlay_dicts = [
            {
                "id": p.id,
                "num_legs": p.num_legs,
                "template": p.template,
                "result": p.result,
                "status": p.status,
                "joint_prob": p.joint_prob,
                "market_joint_prob": p.market_joint_prob,
                "corr_adjustment": p.corr_adjustment,
                "payout_decimal": p.payout_decimal,
                "suggested_stake": p.suggested_stake,
                "realized_payout": p.realized_payout or 0.0,
            }
            for p in parlay_orm
        ]

        p_hr = parlay_hit_rate_by_legs(parlay_dicts)
        p_pay = parlay_payout_analysis(parlay_dicts)
        p_prob = parlay_prob_analysis(parlay_dicts)
        p_corr = parlay_correlation_flags(parlay_dicts)

        now = datetime.now(tz=timezone.utc)
        total_recs = len(rec_dicts)
        total_graded = sum(1 for r in rec_dicts if r["result"] is not None)
        overall_hr = sum(1 for r in rec_dicts if r["result"] == "hit" and r["status"] == "settled")
        settled_count = sum(1 for r in rec_dicts if r["status"] == "settled")

        run = EvaluationRun(
            sport="MLB",
            date_from=start_dt,
            date_to=end_dt,
            model_version=model_version,
            total_recs=total_recs,
            total_graded=total_graded,
            brier_score=round(b, 6),
            hit_rate=round(overall_hr / settled_count, 4) if settled_count > 0 else None,
            roi_flat=rf.roi_pct,
            roi_tiered=rt.roi_pct,
            metrics_json={
                "hit_rates_market": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_market],
                "hit_rates_tier": [{"group": r.group, "total": r.total, "hits": r.hits, "rate": r.rate} for r in hr_tier],
            },
            created_at_utc=now,
        )
        s.add(run)
        s.flush()

        for cb in cal:
            s.add(CalibrationPointModel(
                eval_run_id=run.id,
                bin_lower=cb.bin_lower,
                bin_upper=cb.bin_upper,
                mean_predicted=cb.mean_predicted,
                mean_observed=cb.mean_observed,
                count=cb.count,
            ))

    return EvaluationReport(
        date_from=date_from,
        date_to=date_to,
        grade_result=gr,
        brier=b,
        hit_rates=hit_rates,
        roi_flat=rf,
        roi_tiered=rt,
        calibration=cal,
        parlay_hit_rates=p_hr,
        parlay_payouts=p_pay,
        parlay_probs=p_prob,
        parlay_corr_flags=p_corr,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_eval_report.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/report.py tests/unit/test_eval_report.py
git commit -m "feat(evaluation): report orchestrator — grade, compute metrics, persist EvaluationRun"
```

---

### Task 11: Evaluation report formatter

**Files:**
- Modify: `src/sbx/reporting/formatter.py:1-57`
- Test: `tests/unit/test_reporting.py`

- [ ] **Step 1: Write failing test**

Add to `tests/unit/test_reporting.py`:

```python
def test_format_evaluation_text():
    from sbx.evaluation.grader import GradeResult
    from sbx.evaluation.metrics import CalibrationBin, HitRateRow, RoiResult
    from sbx.evaluation.report import EvaluationReport
    from sbx.reporting.formatter import format_evaluation_text
    from datetime import date

    report = EvaluationReport(
        date_from=date(2026, 4, 1),
        date_to=date(2026, 4, 17),
        grade_result=GradeResult(total=10, hits=6, misses=3, pushes=1, voids=0),
        brier=0.218,
        hit_rates=[
            HitRateRow(group="moneyline", total=8, hits=5, rate=0.625),
            HitRateRow(group="High", total=5, hits=3, rate=0.600),
        ],
        roi_flat=RoiResult(total_staked=10.0, total_returned=6.0, roi_pct=-40.0),
        roi_tiered=RoiResult(total_staked=15.0, total_returned=9.0, roi_pct=-40.0),
        calibration=[
            CalibrationBin(bin_lower=0.5, bin_upper=0.6, mean_predicted=0.55, mean_observed=0.52, count=4),
            CalibrationBin(bin_lower=0.6, bin_upper=0.7, mean_predicted=0.65, mean_observed=0.60, count=3),
        ],
    )
    text = format_evaluation_text(report)
    assert "EVALUATION REPORT" in text
    assert "Brier" in text
    assert "moneyline" in text
    assert "ROI" in text
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_reporting.py::test_format_evaluation_text -v`
Expected: FAIL — `format_evaluation_text` not found.

- [ ] **Step 3: Implement format_evaluation_text**

Add to the end of `src/sbx/reporting/formatter.py`:

```python
def format_evaluation_text(report) -> str:
    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"  EVALUATION REPORT — {report.date_from} to {report.date_to}")
    lines.append(f"{'='*60}")
    gr = report.grade_result
    lines.append(f"  Graded: {gr.total} recs ({gr.hits} hits, {gr.misses} misses, {gr.pushes} pushes, {gr.voids} voids)")
    lines.append(f"  Brier Score: {report.brier:.3f}")
    lines.append("")

    market_rows = [r for r in report.hit_rates if "/" not in r.group and r.group[0].islower()]
    tier_rows = [r for r in report.hit_rates if "/" not in r.group and r.group[0].isupper()]

    if market_rows:
        lines.append("  HIT RATE BY MARKET")
        lines.append(f"  {'─'*40}")
        for r in market_rows:
            lines.append(f"  {r.group:<14} {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")

    if tier_rows:
        lines.append("  HIT RATE BY TIER")
        lines.append(f"  {'─'*40}")
        for r in tier_rows:
            lines.append(f"  {r.group:<14} {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")

    lines.append("  ROI")
    lines.append(f"  {'─'*40}")
    rf = report.roi_flat
    rt = report.roi_tiered
    lines.append(f"  Flat (1u):   {rf.roi_pct:+.1f}%  ({rf.total_staked:.1f}u staked → {rf.total_returned:.1f}u returned)")
    lines.append(f"  Tiered:      {rt.roi_pct:+.1f}%  ({rt.total_staked:.1f}u staked → {rt.total_returned:.1f}u returned)")
    lines.append("")

    if report.calibration:
        lines.append("  RELIABILITY CURVE")
        lines.append(f"  {'─'*40}")
        for b in report.calibration:
            if b.count == 0:
                continue
            bar_len = int(b.mean_observed * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            lines.append(f"  {b.bin_lower:.2f}-{b.bin_upper:.2f}  {bar}  {b.mean_predicted:.0%} pred / {b.mean_observed:.0%} obs (n={b.count})")
        lines.append("")

    if report.parlay_hit_rates:
        lines.append("  PARLAY HIT RATE BY LEGS")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_hit_rates:
            lines.append(f"  {r.num_legs} legs: {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")
    else:
        lines.append("  PARLAYS: no data yet — available after Wave 2d")
        lines.append("")

    lines.append(f"{'='*60}")
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_reporting.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/reporting/formatter.py tests/unit/test_reporting.py
git commit -m "feat(reporting): evaluation report formatter with hit rates, ROI, reliability curve"
```

---

### Task 12: CLI commands — results, evaluate, grade

**Files:**
- Modify: `src/sbx/cli/app.py:1-130`
- Test: `tests/unit/test_cli.py`

- [ ] **Step 1: Write failing test**

Add to `tests/unit/test_cli.py`:

```python
def test_cli_results():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    result = runner.invoke(app, ["results", "--date", "2026-04-17"])
    assert result.exit_code == 0
    assert "results" in result.stdout.lower() or "stored" in result.stdout.lower()


def test_cli_evaluate():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    runner.invoke(app, ["results", "--date", "2026-04-17"])
    result = runner.invoke(app, ["evaluate", "--from", "2026-04-17", "--to", "2026-04-18"])
    assert result.exit_code == 0
    assert "evaluation" in result.stdout.lower() or "brier" in result.stdout.lower()


def test_cli_grade():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    runner.invoke(app, ["results", "--date", "2026-04-17"])
    result = runner.invoke(app, ["grade", "--from", "2026-04-17", "--to", "2026-04-18"])
    assert result.exit_code == 0
    assert "graded" in result.stdout.lower() or "hits" in result.stdout.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_cli.py::test_cli_results -v`
Expected: FAIL — no "results" command.

- [ ] **Step 3: Add results, evaluate, grade commands to CLI**

Add these commands to `src/sbx/cli/app.py` before the `main()` function. Also add required imports at the top:

```python
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.evaluation.grader import grade_recommendations
from sbx.evaluation.report import build_evaluation_report
from sbx.reporting.formatter import format_evaluation_text
```

Then add the commands:

```python
@app.command()
def results(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: yesterday UTC)"),
) -> None:
    """Ingest actual MLB results for a date."""
    _setup()
    d = _parse_date(date_str)
    console.print(f"Ingesting results for {d.isoformat()}...")
    result = ingest_results_mlb(d)
    console.print(f"[green]Done.[/] {result.results_stored} results stored, {result.games_not_found} games not found.")
    if result.errors:
        for e in result.errors:
            console.print(f"[yellow]Warning:[/] {e}")


@app.command()
def grade(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
) -> None:
    """Grade recommendations against actual results."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Grading recommendations from {df} to {dt}...")
    result = grade_recommendations(df, dt)
    console.print(
        f"[green]Done.[/] {result.total} graded: "
        f"{result.hits} hits, {result.misses} misses, "
        f"{result.pushes} pushes, {result.voids} voids."
    )


@app.command()
def evaluate(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
    model_version: Optional[str] = typer.Option(None, "--model-version", "-m"),
) -> None:
    """Grade + evaluate recommendations and display metrics report."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Evaluating recommendations from {df} to {dt}...")
    report = build_evaluation_report(df, dt, model_version=model_version)
    console.print(format_evaluation_text(report))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/Scripts/pytest tests/unit/test_cli.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/sbx/cli/app.py tests/unit/test_cli.py
git commit -m "feat(cli): add results, grade, evaluate commands"
```

---

### Task 13: Integration test — full evaluation pipeline

**Files:**
- Modify: `tests/integration/test_e2e_mock.py`

- [ ] **Step 1: Write integration test**

Add to `tests/integration/test_e2e_mock.py`:

```python
@pytest.mark.integration
def test_full_evaluation_pipeline_mock():
    """End-to-end: ingest → recommend → results → evaluate, using only mocks."""
    migrate()
    register_default_providers()
    d = date(2026, 4, 17)

    from sbx.pipelines.results_mlb import ingest_results_mlb
    from sbx.evaluation.report import build_evaluation_report
    from sbx.reporting.formatter import format_evaluation_text

    ingest_mlb_day(d)
    recommend_mlb_day(d)
    ingest_results_mlb(d)

    report = build_evaluation_report(d, date(2026, 4, 18))
    assert report.grade_result.total >= 1
    assert 0.0 <= report.brier <= 1.0
    assert len(report.hit_rates) >= 1
    assert report.roi_flat.total_staked > 0

    text = format_evaluation_text(report)
    assert "EVALUATION REPORT" in text
    assert "Brier" in text
    assert len(text) > 100

    from sbx.data.schema import EvaluationRun, CalibrationPoint
    with session_scope() as s:
        runs = s.query(EvaluationRun).all()
        assert len(runs) >= 1
        pts = s.query(CalibrationPoint).all()
        assert len(pts) >= 1

        settled = s.query(Recommendation).filter(Recommendation.status == "settled").all()
        assert len(settled) >= 1
        for r in settled:
            assert r.result in ("hit", "miss", "push", "void")
            assert r.realized_units is not None
```

- [ ] **Step 2: Run integration test**

Run: `.venv/Scripts/pytest tests/integration/test_e2e_mock.py -v -m integration`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/integration/test_e2e_mock.py
git commit -m "test(integration): full evaluation pipeline — ingest → recommend → results → evaluate"
```

---

### Task 14: Full test suite + smoke check

- [ ] **Step 1: Run full test suite**

Run: `.venv/Scripts/pytest tests/ -v --tb=short`
Expected: All PASS

- [ ] **Step 2: Run CLI smoke end-to-end**

```bash
.venv/Scripts/python -m sbx.cli.app doctor
.venv/Scripts/python -m sbx.cli.app ingest --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app recommend --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app results --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app evaluate --from 2026-04-17 --to 2026-04-18
```

Expected: Each command completes without error. `evaluate` prints a formatted evaluation report with Brier score, hit rates, ROI, and reliability curve.

- [ ] **Step 3: Commit any final fixes**

```bash
git add -A
git commit -m "chore: final wiring fixes from Wave 2a smoke run"
```

(Skip if no fixes needed.)

---

## Self-Review Checklist

### 1. Spec Coverage

| Spec Section | Tasks |
|---|---|
| §3.1 Modify Recommendation (grading cols) | Task 1 |
| §3.2 EvaluationRun table | Task 1 |
| §3.3 CalibrationPoint table | Task 1 |
| §3.4 Parlay table | Task 1 |
| §3.5 ParlayLeg table | Task 1 |
| §4 Result ingestion (DTO, protocol, mock, pipeline) | Tasks 2, 3, 5 |
| §4.6 Repo helper upsert_actual_result | Task 4 |
| §5 Grading engine | Tasks 6, 7 |
| §6 Evaluation metrics (Brier, hit rate, ROI, reliability) | Task 8 |
| §6.2 Parlay metrics | Task 9 |
| §7 Evaluation report orchestrator | Task 10 |
| §7.2 Evaluation report formatter | Task 11 |
| §8 CLI commands (results, evaluate, grade) | Task 12 |
| §9 Testing strategy | Tasks 1-13 (unit), Task 13 (integration) |

### 2. Placeholder Scan

No TBD, TODO, or "implement later" found. Every task has complete code.

### 3. Type Consistency

- `GradeResult` defined in Task 7, used in Task 10 and 11 — consistent.
- `EvaluationReport` defined in Task 10, consumed by `format_evaluation_text` in Task 11 — field names match.
- `determine_outcome` signature in Task 6 matches call sites in Task 7 (grader) and Task 6 (history refactor).
- `CalibrationBin` in metrics.py matches `CalibrationPoint` ORM model field names in Task 10.
- `GameResultDTO` in Task 2 matches `MockResultsProvider` output in Task 3 and pipeline consumption in Task 5.
- `ResultsIngestResult` in Task 5 matches CLI usage in Task 12.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-17-wave-2a-evaluation.md`. Two execution options:

**1. Subagent-Driven (recommended)** - I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** - Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
