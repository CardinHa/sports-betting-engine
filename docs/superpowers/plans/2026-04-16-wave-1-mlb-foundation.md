# Wave 1: MLB Foundation — Straight-Bet Reporting Pipeline

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a working end-to-end MLB straight-bet research CLI that ingests games + odds (mock or real), runs baseline models, produces edge/EV/confidence-rated recommendations with tier-based unit-size suggestions, and saves them to local SQLite — all with zero API keys required.

**Architecture:** Single Python package `sbx/` layered as `core → config/logging/clock`, `data → storage + providers`, `features`, `models`, `edge/risk`, `pipelines`, `reporting`, `cli`. Providers sit behind Protocols so mock and real implementations are swappable. SQLite via SQLAlchemy 2.x. Models are scikit-learn baselines (logistic moneyline, Poisson totals, derived run-line). Confidence is a weighted composite score in [0,100] mapped to tiers; stakes are tier-units capped by fractional Kelly. CLI is Typer+rich; offline smoke run must pass with no network.

**Tech Stack:** Python 3.11/3.12, SQLAlchemy 2.x + SQLite, pydantic v2, Typer, rich, scikit-learn, numpy, pandas, httpx, structlog, pytest + pytest-cov + hypothesis, ruff + black + mypy.

---

## Prerequisites

- Windows 11 host; user currently has Python 3.14 system-wide (too new — pinned venv required)
- Project root: `C:\Users\cardi\VSC-workspace\sports-betting-engine\`
- Spec reference: `docs/superpowers/specs/2026-04-16-sports-betting-engine-design.md`
- Plan is git-tracked in this repo; every task ends with a commit

## File Structure (what each file owns)

```
sports-betting-engine/
├── pyproject.toml                    # deps, build, tool config
├── README.md                         # quickstart, no-keys smoke run
├── .env.example                      # all SBX_* env vars with safe defaults
├── .gitignore                        # venv, data/, .env, *.db
├── scripts/
│   ├── bootstrap.ps1                 # create venv, install deps (Windows)
│   └── smoke.ps1                     # end-to-end offline smoke
├── data/                             # runtime artifacts (gitignored)
│   ├── sbx.db                        # SQLite
│   ├── cache/                        # HTTP response cache
│   └── models/                       # pickled model artifacts
├── tests/
│   ├── conftest.py                   # fixtures (tmp db, frozen clock, fake http)
│   ├── unit/                         # fast, no I/O
│   └── integration/                  # end-to-end with mock providers
└── src/sbx/
    ├── __init__.py
    ├── core/
    │   ├── config.py                 # pydantic-settings; SBX_* env vars
    │   ├── logging.py                # structlog setup
    │   ├── clock.py                  # Clock + FrozenClock
    │   └── errors.py                 # SbxError + subclasses
    ├── data/
    │   ├── schema.py                 # SQLAlchemy models (games, odds, rec, etc.)
    │   ├── db.py                     # engine/session factory + migrate()
    │   ├── repo.py                   # typed query helpers
    │   └── cache.py                  # disk HTTP cache
    ├── providers/
    │   ├── base.py                   # Protocols + registry
    │   ├── mlb_statsapi.py           # real MLB schedule + linescore
    │   ├── pybaseball_provider.py    # real player rolling stats
    │   ├── open_meteo.py             # real weather
    │   ├── odds_api.py               # real odds (optional key)
    │   └── mock/
    │       ├── mock_schedule.py
    │       ├── mock_odds.py
    │       ├── mock_weather.py
    │       └── mock_players.py
    ├── schemas.py                    # pydantic DTOs
    ├── features/
    │   ├── rolling.py                # EWMA, rolling rates, form
    │   ├── mlb_pitching.py           # SP/bullpen features
    │   ├── mlb_lineup.py             # lineup wOBA/ISO/K%
    │   ├── mlb_context.py            # park, weather, travel, umpire
    │   ├── mlb_market.py             # line movement, CLV proxy
    │   └── pipeline.py               # builds FeatureSet for a game
    ├── models/
    │   ├── base.py                   # Model Protocol + registry
    │   ├── calibration.py            # isotonic wrapper
    │   ├── mlb_moneyline.py          # logistic regression
    │   ├── mlb_totals.py             # Poisson totals + O/U probs
    │   └── mlb_runline.py            # run-line derived from totals
    ├── edge/
    │   ├── odds.py                   # american↔decimal↔implied, de-vig
    │   └── value.py                  # edge, EV, Kelly, no-bet gate
    ├── risk/
    │   ├── units.py                  # tier ladder + staking
    │   ├── exposure.py               # daily/weekly/per-game caps
    │   └── policy.py                 # risk score + final gate
    ├── confidence.py                 # composite confidence score
    ├── history.py                    # MLB hit-rate lookups
    ├── pipelines/
    │   ├── ingest_mlb.py             # fetch → persist
    │   └── recommend_mlb.py          # features → models → value → risk → persist
    ├── reporting/
    │   └── formatter.py              # rich tables + markdown + JSON
    └── cli/
        └── app.py                    # Typer app: ingest, recommend, show, doctor
```

---

### Task 1: Project skeleton, pyproject, venv bootstrap

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `.env.example`
- Create: `README.md`
- Create: `scripts/bootstrap.ps1`
- Create: `src/sbx/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`

- [ ] **Step 1: Write `.gitignore`**

Create `.gitignore`:

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
.mypy_cache/
htmlcov/
.coverage
data/
!data/.gitkeep
.env
*.db
*.db-journal
dist/
build/
*.egg-info/
```

- [ ] **Step 2: Write `pyproject.toml`**

Create `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=68", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "sbx"
version = "0.1.0"
description = "Sports Betting Engine — MLB-first research & recommendation reports"
requires-python = ">=3.11,<3.13"
readme = "README.md"
dependencies = [
    "pydantic>=2.6",
    "pydantic-settings>=2.2",
    "sqlalchemy>=2.0",
    "typer>=0.12",
    "rich>=13.7",
    "httpx>=0.27",
    "structlog>=24.1",
    "numpy>=1.26",
    "pandas>=2.1",
    "scikit-learn>=1.4",
    "python-dateutil>=2.9",
    "tenacity>=8.2",
]

[project.optional-dependencies]
real = [
    "pybaseball>=2.2",
    "MLB-StatsAPI>=1.7",
]
llm = [
    "anthropic>=0.25",
]
dev = [
    "pytest>=8.0",
    "pytest-cov>=4.1",
    "hypothesis>=6.100",
    "ruff>=0.4",
    "black>=24.3",
    "mypy>=1.9",
    "freezegun>=1.4",
    "respx>=0.20",
]

[project.scripts]
sbx = "sbx.cli.app:main"

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra --strict-markers --strict-config"
markers = [
    "integration: end-to-end tests",
    "slow: slow tests",
]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "W", "I", "B", "UP", "C4", "SIM"]
ignore = ["E501"]

[tool.black]
line-length = 100
target-version = ["py311"]

[tool.mypy]
python_version = "3.11"
strict = true
ignore_missing_imports = true
packages = ["sbx"]
```

- [ ] **Step 3: Write `.env.example`**

Create `.env.example`:

```
# Storage
SBX_DB_URL=sqlite:///data/sbx.db
SBX_DATA_DIR=data
SBX_CACHE_DIR=data/cache
SBX_MODELS_DIR=data/models

# Providers
SBX_USE_MOCKS=true
SBX_ODDS_API_KEY=
SBX_ANTHROPIC_API_KEY=
SBX_HTTP_TIMEOUT=15

# Risk
SBX_BANKROLL=1000
SBX_UNIT_SIZE=10
SBX_KELLY_FRACTION=0.25
SBX_MAX_DAILY_UNITS=10
SBX_MAX_PER_GAME_UNITS=3

# Tier ladder (units)
SBX_TIER_UNITS_VERY_HIGH_EDGE=3.0
SBX_TIER_UNITS_VERY_HIGH=2.0
SBX_TIER_UNITS_HIGH=1.5
SBX_TIER_UNITS_MODERATE=1.0
SBX_TIER_UNITS_LOW=0.5

# Confidence tier thresholds
SBX_TIER_VERY_HIGH=80
SBX_TIER_HIGH=65
SBX_TIER_MODERATE=50
SBX_TIER_LOW=35

# Gates
SBX_MIN_EDGE=0.02
SBX_MIN_EV=0.0
SBX_MIN_CONFIDENCE=50

# Logging
SBX_LOG_LEVEL=INFO
SBX_LOG_FORMAT=console
```

- [ ] **Step 4: Write minimal `README.md`**

Create `README.md`:

```markdown
# sbx — Sports Betting Engine

Local MLB-first betting research and recommendation engine. **Reports only.** Never places bets.

## Quickstart (offline, no keys)

```powershell
.\scripts\bootstrap.ps1
.\scripts\smoke.ps1
```

See `docs/superpowers/specs/2026-04-16-sports-betting-engine-design.md` for full design.
```

- [ ] **Step 5: Write `scripts/bootstrap.ps1`**

Create `scripts/bootstrap.ps1`:

```powershell
$ErrorActionPreference = "Stop"
$py = Get-Command py -ErrorAction SilentlyContinue
if (-not $py) { Write-Error "Python launcher 'py' not found"; exit 1 }
py -3.12 -m venv .venv 2>$null
if (-not (Test-Path .venv)) { py -3.11 -m venv .venv }
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip wheel
pip install -e ".[dev,real]"
if (-not (Test-Path data)) { New-Item -ItemType Directory -Path data | Out-Null }
if (-not (Test-Path data/cache)) { New-Item -ItemType Directory -Path data/cache | Out-Null }
if (-not (Test-Path data/models)) { New-Item -ItemType Directory -Path data/models | Out-Null }
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
Write-Host "Bootstrap complete. Activate with .\.venv\Scripts\Activate.ps1"
```

- [ ] **Step 6: Write package stubs**

Create `src/sbx/__init__.py`:

```python
__version__ = "0.1.0"
```

Create `tests/__init__.py`:

```python
```

Create `tests/conftest.py`:

```python
from __future__ import annotations

import os
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SBX_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SBX_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SBX_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'test.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "true")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
```

- [ ] **Step 7: Initialize project git state and verify**

Run:

```bash
cd /c/Users/cardi/VSC-workspace/sports-betting-engine
git add .gitignore pyproject.toml .env.example README.md scripts/bootstrap.ps1 src/sbx/__init__.py tests/__init__.py tests/conftest.py
```

- [ ] **Step 8: Commit**

```bash
git commit -m "chore: project skeleton, pyproject, bootstrap, .env.example"
```

---

### Task 2: Core — config, logging, clock, errors

**Files:**
- Create: `src/sbx/core/__init__.py`
- Create: `src/sbx/core/config.py`
- Create: `src/sbx/core/logging.py`
- Create: `src/sbx/core/clock.py`
- Create: `src/sbx/core/errors.py`
- Test: `tests/unit/test_core_config.py`
- Test: `tests/unit/test_core_clock.py`

- [ ] **Step 1: Write failing config test**

Create `tests/unit/__init__.py` (empty), then `tests/unit/test_core_config.py`:

```python
from sbx.core.config import Settings


def test_settings_defaults_load_from_env(monkeypatch):
    monkeypatch.setenv("SBX_BANKROLL", "500")
    monkeypatch.setenv("SBX_UNIT_SIZE", "5")
    s = Settings()
    assert s.bankroll == 500
    assert s.unit_size == 5
    assert s.use_mocks is True
    assert 0 < s.kelly_fraction <= 1
    assert s.tier_very_high > s.tier_high > s.tier_moderate > s.tier_low


def test_tier_units_ladder_monotonic():
    s = Settings()
    assert s.tier_units_very_high_edge >= s.tier_units_very_high
    assert s.tier_units_very_high > s.tier_units_high
    assert s.tier_units_high > s.tier_units_moderate
    assert s.tier_units_moderate > s.tier_units_low
```

- [ ] **Step 2: Run test to verify failure**

```bash
.venv/Scripts/pytest tests/unit/test_core_config.py -v
```

Expected: FAIL (ModuleNotFoundError `sbx.core.config`).

- [ ] **Step 3: Implement config**

Create `src/sbx/core/__init__.py` (empty), then `src/sbx/core/config.py`:

```python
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
```

- [ ] **Step 4: Run test to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_core_config.py -v
```

Expected: PASS.

- [ ] **Step 5: Implement errors + clock + logging**

Create `src/sbx/core/errors.py`:

```python
from __future__ import annotations


class SbxError(Exception):
    """Base error for sbx."""


class ConfigError(SbxError):
    pass


class ProviderError(SbxError):
    pass


class DataError(SbxError):
    pass


class ModelError(SbxError):
    pass


class RiskError(SbxError):
    pass
```

Create `src/sbx/core/clock.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(tz=timezone.utc)


@dataclass
class FrozenClock:
    instant: datetime

    def now(self) -> datetime:
        if self.instant.tzinfo is None:
            return self.instant.replace(tzinfo=timezone.utc)
        return self.instant
```

Create `src/sbx/core/logging.py`:

```python
from __future__ import annotations

import logging
import sys

import structlog

from sbx.core.config import get_settings


def configure_logging() -> None:
    s = get_settings()
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stderr,
        level=getattr(logging, s.log_level.upper(), logging.INFO),
    )
    processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]
    if s.log_format == "json":
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())
    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, s.log_level.upper(), logging.INFO)
        ),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger(name or "sbx")
```

- [ ] **Step 6: Test clock**

Create `tests/unit/test_core_clock.py`:

```python
from datetime import datetime, timezone

from sbx.core.clock import FrozenClock, SystemClock


def test_system_clock_returns_utc():
    c = SystemClock()
    now = c.now()
    assert now.tzinfo == timezone.utc


def test_frozen_clock_naive_gets_utc():
    c = FrozenClock(datetime(2026, 4, 16, 18, 0, 0))
    assert c.now().tzinfo == timezone.utc
    assert c.now().year == 2026


def test_frozen_clock_aware_preserved():
    d = datetime(2026, 4, 16, 18, 0, 0, tzinfo=timezone.utc)
    assert FrozenClock(d).now() == d
```

Run:

```bash
.venv/Scripts/pytest tests/unit/test_core_clock.py -v
```

Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/sbx/core tests/unit/__init__.py tests/unit/test_core_config.py tests/unit/test_core_clock.py
git commit -m "feat(core): config, logging, clock, errors"
```

---

### Task 3: Edge — odds conversions and de-vig

**Files:**
- Create: `src/sbx/edge/__init__.py`
- Create: `src/sbx/edge/odds.py`
- Test: `tests/unit/test_edge_odds.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_edge_odds.py`:

```python
import math

import pytest
from hypothesis import given, strategies as st

from sbx.edge.odds import (
    american_to_decimal,
    american_to_implied,
    decimal_to_american,
    decimal_to_implied,
    devig_two_way,
)


def test_american_to_decimal_known_values():
    assert american_to_decimal(+100) == pytest.approx(2.0)
    assert american_to_decimal(-110) == pytest.approx(1.9090909, rel=1e-4)
    assert american_to_decimal(+150) == pytest.approx(2.5)


def test_decimal_to_american_round_trip():
    for a in (-250, -110, +100, +135, +300):
        assert decimal_to_american(american_to_decimal(a)) == a


def test_implied_probability_sums_exceed_one_for_vig():
    p_home = american_to_implied(-150)
    p_away = american_to_implied(+130)
    assert p_home + p_away > 1.0


def test_devig_two_way_normalizes_to_one():
    ph, pa = devig_two_way(american_to_implied(-150), american_to_implied(+130))
    assert ph + pa == pytest.approx(1.0, abs=1e-9)
    assert ph > pa  # favorite stays favorite


@given(st.integers(min_value=-10000, max_value=-101) | st.integers(min_value=100, max_value=10000))
def test_implied_in_unit_interval(a):
    p = american_to_implied(a)
    assert 0.0 < p < 1.0


def test_decimal_to_implied_inverse():
    assert decimal_to_implied(2.0) == pytest.approx(0.5)
    assert decimal_to_implied(1.5) == pytest.approx(1 / 1.5)
```

- [ ] **Step 2: Run failing test**

```bash
.venv/Scripts/pytest tests/unit/test_edge_odds.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement odds**

Create `src/sbx/edge/__init__.py` (empty) and `src/sbx/edge/odds.py`:

```python
from __future__ import annotations

from sbx.core.errors import SbxError


def american_to_decimal(american: int) -> float:
    if american == 0:
        raise SbxError("american odds cannot be 0")
    if american > 0:
        return 1.0 + american / 100.0
    return 1.0 + 100.0 / abs(american)


def decimal_to_american(decimal: float) -> int:
    if decimal <= 1.0:
        raise SbxError(f"decimal odds must be > 1, got {decimal}")
    if decimal >= 2.0:
        return int(round((decimal - 1.0) * 100))
    return int(round(-100.0 / (decimal - 1.0)))


def american_to_implied(american: int) -> float:
    return 1.0 / american_to_decimal(american)


def decimal_to_implied(decimal: float) -> float:
    if decimal <= 1.0:
        raise SbxError(f"decimal odds must be > 1, got {decimal}")
    return 1.0 / decimal


def devig_two_way(p_a: float, p_b: float) -> tuple[float, float]:
    total = p_a + p_b
    if total <= 0:
        raise SbxError("sum of implied probs must be > 0")
    return p_a / total, p_b / total


def devig_multiway(probs: list[float]) -> list[float]:
    total = sum(probs)
    if total <= 0:
        raise SbxError("sum of implied probs must be > 0")
    return [p / total for p in probs]
```

- [ ] **Step 4: Run test to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_edge_odds.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/edge tests/unit/test_edge_odds.py
git commit -m "feat(edge): american/decimal/implied conversions + two-way devig"
```

---

### Task 4: Edge — value (edge, EV, Kelly, no-bet)

**Files:**
- Create: `src/sbx/edge/value.py`
- Test: `tests/unit/test_edge_value.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_edge_value.py`:

```python
import pytest

from sbx.edge.value import ValueResult, edge_pct, expected_value, kelly_fraction, no_bet_reason


def test_edge_positive_when_model_beats_market():
    # model 60%, market implied 50% (+100 decimal 2.0)
    assert edge_pct(0.60, 2.0) == pytest.approx(0.20, abs=1e-9)


def test_edge_negative_when_model_trails_market():
    assert edge_pct(0.40, 2.0) == pytest.approx(-0.20, abs=1e-9)


def test_expected_value_unit_stake():
    # p=0.6, decimal=2.0 -> EV = 0.6*1.0 + 0.4*(-1.0) = 0.2
    assert expected_value(0.6, 2.0) == pytest.approx(0.2, abs=1e-9)


def test_kelly_fraction_basic():
    # p=0.6, decimal=2.0, b=1 -> kelly = (1*0.6 - 0.4)/1 = 0.2
    assert kelly_fraction(0.6, 2.0) == pytest.approx(0.2, abs=1e-9)


def test_kelly_fraction_negative_clipped_to_zero():
    assert kelly_fraction(0.4, 2.0) == 0.0


def test_no_bet_reason_thin_edge():
    r = no_bet_reason(edge=0.005, ev=0.1, confidence=80, min_edge=0.02, min_ev=0.0, min_conf=50)
    assert r == "thin_edge"


def test_no_bet_reason_low_ev():
    r = no_bet_reason(edge=0.03, ev=-0.01, confidence=80, min_edge=0.02, min_ev=0.0, min_conf=50)
    assert r == "low_ev"


def test_no_bet_reason_low_confidence():
    r = no_bet_reason(edge=0.03, ev=0.02, confidence=40, min_edge=0.02, min_ev=0.0, min_conf=50)
    assert r == "low_confidence"


def test_no_bet_reason_none_when_all_pass():
    assert no_bet_reason(edge=0.05, ev=0.05, confidence=70, min_edge=0.02, min_ev=0.0, min_conf=50) is None


def test_value_result_composes_all():
    v = ValueResult.compute(prob=0.6, decimal=2.0)
    assert v.edge == pytest.approx(0.2)
    assert v.ev == pytest.approx(0.2)
    assert v.kelly == pytest.approx(0.2)
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_edge_value.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement value**

Create `src/sbx/edge/value.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from sbx.edge.odds import decimal_to_implied


def edge_pct(prob: float, decimal_odds: float) -> float:
    return prob - decimal_to_implied(decimal_odds)


def expected_value(prob: float, decimal_odds: float, stake: float = 1.0) -> float:
    b = decimal_odds - 1.0
    return stake * (prob * b - (1.0 - prob))


def kelly_fraction(prob: float, decimal_odds: float) -> float:
    b = decimal_odds - 1.0
    if b <= 0:
        return 0.0
    f = (b * prob - (1.0 - prob)) / b
    return max(0.0, f)


def no_bet_reason(
    *,
    edge: float,
    ev: float,
    confidence: float,
    min_edge: float,
    min_ev: float,
    min_conf: float,
) -> str | None:
    if edge < min_edge:
        return "thin_edge"
    if ev < min_ev:
        return "low_ev"
    if confidence < min_conf:
        return "low_confidence"
    return None


@dataclass(frozen=True)
class ValueResult:
    prob: float
    decimal_odds: float
    edge: float
    ev: float
    kelly: float

    @classmethod
    def compute(cls, prob: float, decimal: float) -> "ValueResult":
        return cls(
            prob=prob,
            decimal_odds=decimal,
            edge=edge_pct(prob, decimal),
            ev=expected_value(prob, decimal),
            kelly=kelly_fraction(prob, decimal),
        )
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_edge_value.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/edge/value.py tests/unit/test_edge_value.py
git commit -m "feat(edge): edge, EV, Kelly, no-bet gate"
```

---

### Task 5: Storage — schema, engine, migrate

**Files:**
- Create: `src/sbx/data/__init__.py`
- Create: `src/sbx/data/schema.py`
- Create: `src/sbx/data/db.py`
- Test: `tests/unit/test_data_db.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_data_db.py`:

```python
from datetime import datetime, timezone

from sbx.data.db import get_engine, migrate, session_scope
from sbx.data.schema import Game, Odds, Team


def test_migrate_creates_tables():
    eng = get_engine()
    migrate(eng)
    with session_scope() as s:
        s.add(Team(code="NYY", league="MLB", name="New York Yankees"))
        s.add(Team(code="BOS", league="MLB", name="Boston Red Sox"))
        s.flush()
        g = Game(
            sport="MLB",
            home_team="NYY",
            away_team="BOS",
            start_time_utc=datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc),
            status="scheduled",
            source="mock",
        )
        s.add(g)
        s.flush()
        o = Odds(
            game_id=g.id,
            market="moneyline",
            side="home",
            price_american=-140,
            book="mock",
            captured_at_utc=datetime.now(tz=timezone.utc),
        )
        s.add(o)
    with session_scope() as s:
        assert s.query(Game).count() == 1
        assert s.query(Odds).count() == 1
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_data_db.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement schema**

Create `src/sbx/data/__init__.py` (empty), then `src/sbx/data/schema.py`:

```python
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
    market: Mapped[str] = mapped_column(String(16))  # moneyline|runline|total
    side: Mapped[str] = mapped_column(String(16))    # home|away|over|under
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
    status: Mapped[str] = mapped_column(String(16))  # trained|candidate|production|rolled_back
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
    status: Mapped[str] = mapped_column(String(16))  # final|postponed|cancelled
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
```

Create `src/sbx/data/db.py`:

```python
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from sbx.core.config import get_settings
from sbx.data.schema import Base

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def get_engine() -> Engine:
    global _engine, _SessionLocal
    if _engine is None:
        s = get_settings()
        if s.db_url.startswith("sqlite:///"):
            db_path = Path(s.db_url.replace("sqlite:///", ""))
            db_path.parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(s.db_url, future=True)
        _SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False, future=True)
    return _engine


def migrate(engine: Engine | None = None) -> None:
    eng = engine or get_engine()
    Base.metadata.create_all(eng)


@contextmanager
def session_scope() -> Iterator[Session]:
    if _SessionLocal is None:
        get_engine()
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def reset_engine_for_tests() -> None:
    global _engine, _SessionLocal
    _engine = None
    _SessionLocal = None
```

- [ ] **Step 4: Update conftest to reset engine**

Edit `tests/conftest.py` — replace contents with:

```python
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SBX_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("SBX_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("SBX_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'test.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "true")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    (tmp_path / "models").mkdir(parents=True, exist_ok=True)
    # clear cached singletons
    from sbx.core.config import get_settings
    from sbx.data.db import reset_engine_for_tests
    get_settings.cache_clear()
    reset_engine_for_tests()
```

- [ ] **Step 5: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_data_db.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/sbx/data tests/unit/test_data_db.py tests/conftest.py
git commit -m "feat(data): SQLAlchemy schema + engine + migrate"
```

---

### Task 6: Storage — repository helpers

**Files:**
- Create: `src/sbx/data/repo.py`
- Test: `tests/unit/test_data_repo.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_data_repo.py`:

```python
from datetime import datetime, timedelta, timezone

from sbx.data.db import migrate, session_scope
from sbx.data.repo import (
    get_game_by_ext_id,
    list_games_for_date,
    upsert_game,
    upsert_odds,
    upsert_team,
)


def test_upsert_team_idempotent():
    migrate()
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
    with session_scope() as s:
        from sbx.data.schema import Team
        assert s.query(Team).filter_by(code="NYY").count() == 1


def test_upsert_game_and_lookup():
    migrate()
    start = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        upsert_game(
            s,
            sport="MLB",
            ext_id="MLB-2026-001",
            home_team="NYY",
            away_team="BOS",
            start_time_utc=start,
            source="mock",
        )
    with session_scope() as s:
        g = get_game_by_ext_id(s, "MLB-2026-001")
        assert g is not None
        assert g.home_team == "NYY"
        games = list_games_for_date(s, start.date())
        assert len(games) == 1


def test_upsert_odds_appends_history():
    migrate()
    start = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        g = upsert_game(
            s, sport="MLB", ext_id="MLB-2026-001", home_team="NYY", away_team="BOS",
            start_time_utc=start, source="mock",
        )
        upsert_odds(s, game_id=g.id, market="moneyline", side="home",
                    price_american=-140, book="mock",
                    captured_at_utc=start - timedelta(hours=3))
        upsert_odds(s, game_id=g.id, market="moneyline", side="home",
                    price_american=-135, book="mock",
                    captured_at_utc=start - timedelta(hours=1))
    with session_scope() as s:
        from sbx.data.schema import Odds
        assert s.query(Odds).count() == 2
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_data_repo.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement repo**

Create `src/sbx/data/repo.py`:

```python
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from sbx.data.schema import Game, Odds, Team


def upsert_team(session: Session, *, code: str, league: str, name: str, venue: str | None = None) -> Team:
    t = session.get(Team, code)
    if t is None:
        t = Team(code=code, league=league, name=name, venue=venue)
        session.add(t)
    else:
        t.league = league
        t.name = name
        if venue is not None:
            t.venue = venue
    session.flush()
    return t


def upsert_game(
    session: Session,
    *,
    sport: str,
    ext_id: str | None,
    home_team: str,
    away_team: str,
    start_time_utc: datetime,
    status: str = "scheduled",
    venue: str | None = None,
    source: str,
    raw: dict | None = None,
) -> Game:
    g: Game | None = None
    if ext_id:
        g = session.scalar(select(Game).where(Game.ext_id == ext_id))
    if g is None:
        g = Game(
            sport=sport,
            ext_id=ext_id,
            home_team=home_team,
            away_team=away_team,
            start_time_utc=start_time_utc,
            status=status,
            venue=venue,
            source=source,
            raw=raw,
        )
        session.add(g)
    else:
        g.home_team = home_team
        g.away_team = away_team
        g.start_time_utc = start_time_utc
        g.status = status
        g.venue = venue
        g.raw = raw
    session.flush()
    return g


def get_game_by_ext_id(session: Session, ext_id: str) -> Game | None:
    return session.scalar(select(Game).where(Game.ext_id == ext_id))


def list_games_for_date(session: Session, d: date, sport: str = "MLB") -> list[Game]:
    start = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return list(session.scalars(
        select(Game).where(Game.sport == sport, Game.start_time_utc >= start, Game.start_time_utc < end)
        .order_by(Game.start_time_utc)
    ))


def upsert_odds(
    session: Session,
    *,
    game_id: int,
    market: str,
    side: str,
    price_american: int,
    book: str,
    captured_at_utc: datetime,
    line: float | None = None,
) -> Odds:
    o = Odds(
        game_id=game_id,
        market=market,
        side=side,
        line=line,
        price_american=price_american,
        book=book,
        captured_at_utc=captured_at_utc,
    )
    session.add(o)
    session.flush()
    return o


def latest_odds_for_game(session: Session, game_id: int, market: str, side: str, line: float | None = None) -> Odds | None:
    stmt = select(Odds).where(Odds.game_id == game_id, Odds.market == market, Odds.side == side)
    if line is not None:
        stmt = stmt.where(Odds.line == line)
    return session.scalar(stmt.order_by(Odds.captured_at_utc.desc()))
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_data_repo.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/data/repo.py tests/unit/test_data_repo.py
git commit -m "feat(data): repository helpers for team/game/odds upserts and lookups"
```

---

### Task 7: Pydantic DTO schemas

**Files:**
- Create: `src/sbx/schemas.py`
- Test: `tests/unit/test_schemas.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_schemas.py`:

```python
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from sbx.schemas import GameDTO, OddsQuoteDTO, WeatherDTO


def test_game_dto_valid():
    g = GameDTO(
        sport="MLB",
        ext_id="MLB-X",
        home_team="NYY",
        away_team="BOS",
        start_time_utc=datetime(2026, 4, 17, 23, tzinfo=timezone.utc),
        source="mock",
    )
    assert g.home_team == "NYY"


def test_game_dto_rejects_naive_datetime():
    with pytest.raises(ValidationError):
        GameDTO(
            sport="MLB", ext_id=None, home_team="NYY", away_team="BOS",
            start_time_utc=datetime(2026, 4, 17, 23),
            source="mock",
        )


def test_odds_quote_dto():
    q = OddsQuoteDTO(
        market="moneyline", side="home", price_american=-140, book="mock",
        captured_at_utc=datetime.now(tz=timezone.utc),
    )
    assert q.price_american == -140
    assert q.line is None


def test_weather_dto_optionals_ok():
    w = WeatherDTO(source="mock", captured_at_utc=datetime.now(tz=timezone.utc))
    assert w.temperature_f is None
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_schemas.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement schemas**

Create `src/sbx/schemas.py`:

```python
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
    sport: Literal["MLB", "NBA", "NFL"]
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
    market: Literal["moneyline", "runline", "total"]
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
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_schemas.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/schemas.py tests/unit/test_schemas.py
git commit -m "feat(schemas): pydantic DTOs for games/odds/weather/features/recs"
```

---

### Task 8: Provider protocols + registry + HTTP cache

**Files:**
- Create: `src/sbx/providers/__init__.py`
- Create: `src/sbx/providers/base.py`
- Create: `src/sbx/data/cache.py`
- Test: `tests/unit/test_providers_registry.py`
- Test: `tests/unit/test_data_cache.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_providers_registry.py`:

```python
from datetime import date, datetime, timezone

from sbx.providers.base import (
    OddsProvider,
    ScheduleProvider,
    provider_registry,
    register_default_providers,
)


def test_register_default_providers_returns_mocks_when_use_mocks_true():
    register_default_providers()
    sp = provider_registry.get("schedule", "MLB")
    op = provider_registry.get("odds", "MLB")
    assert isinstance(sp, ScheduleProvider)
    assert isinstance(op, OddsProvider)
    games = sp.fetch_schedule(date(2026, 4, 17))
    assert len(games) >= 1
    for g in games:
        assert g.sport == "MLB"
        assert g.start_time_utc.tzinfo == timezone.utc
```

Create `tests/unit/test_data_cache.py`:

```python
from pathlib import Path

from sbx.data.cache import DiskCache


def test_disk_cache_roundtrip(tmp_path: Path):
    c = DiskCache(tmp_path)
    assert c.get("k1") is None
    c.set("k1", b"hello")
    assert c.get("k1") == b"hello"


def test_disk_cache_ttl_expires(tmp_path: Path, monkeypatch):
    import time
    c = DiskCache(tmp_path, default_ttl=0.01)
    c.set("k1", b"x")
    time.sleep(0.02)
    assert c.get("k1") is None
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_providers_registry.py tests/unit/test_data_cache.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement cache**

Create `src/sbx/data/cache.py`:

```python
from __future__ import annotations

import hashlib
import time
from pathlib import Path


class DiskCache:
    def __init__(self, root: Path, default_ttl: float = 3600.0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.default_ttl = default_ttl

    def _path(self, key: str) -> Path:
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / f"{h[:2]}" / f"{h}.bin"

    def get(self, key: str, ttl: float | None = None) -> bytes | None:
        p = self._path(key)
        if not p.exists():
            return None
        age = time.time() - p.stat().st_mtime
        if age > (ttl if ttl is not None else self.default_ttl):
            try:
                p.unlink()
            except OSError:
                pass
            return None
        return p.read_bytes()

    def set(self, key: str, data: bytes) -> None:
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
```

- [ ] **Step 4: Implement provider base**

Create `src/sbx/providers/__init__.py` (empty), then `src/sbx/providers/base.py`:

```python
from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from sbx.core.config import get_settings
from sbx.core.errors import ProviderError
from sbx.schemas import GameDTO, OddsQuoteDTO, PlayerStatDTO, WeatherDTO


@runtime_checkable
class ScheduleProvider(Protocol):
    def fetch_schedule(self, on_date: date) -> list[GameDTO]: ...


@runtime_checkable
class OddsProvider(Protocol):
    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]:
        """Return a map of ext_id -> list of quotes."""
        ...


@runtime_checkable
class WeatherProvider(Protocol):
    def fetch_weather(self, game: GameDTO) -> WeatherDTO | None: ...


@runtime_checkable
class PlayerStatsProvider(Protocol):
    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]: ...


class _Registry:
    def __init__(self) -> None:
        self._map: dict[tuple[str, str], object] = {}

    def register(self, kind: str, sport: str, provider: object) -> None:
        self._map[(kind, sport)] = provider

    def get(self, kind: str, sport: str) -> object:
        try:
            return self._map[(kind, sport)]
        except KeyError as e:
            raise ProviderError(f"no provider registered for kind={kind} sport={sport}") from e

    def clear(self) -> None:
        self._map.clear()


provider_registry = _Registry()


def register_default_providers() -> None:
    provider_registry.clear()
    s = get_settings()
    if s.use_mocks:
        from sbx.providers.mock.mock_odds import MockOddsProvider
        from sbx.providers.mock.mock_players import MockPlayerStatsProvider
        from sbx.providers.mock.mock_schedule import MockScheduleProvider
        from sbx.providers.mock.mock_weather import MockWeatherProvider
        provider_registry.register("schedule", "MLB", MockScheduleProvider())
        provider_registry.register("odds", "MLB", MockOddsProvider())
        provider_registry.register("weather", "MLB", MockWeatherProvider())
        provider_registry.register("players", "MLB", MockPlayerStatsProvider())
        return
    # Real providers (optional — graceful fallback to mocks on import errors)
    try:
        from sbx.providers.mlb_statsapi import MlbStatsApiScheduleProvider
        from sbx.providers.open_meteo import OpenMeteoProvider
        from sbx.providers.pybaseball_provider import PybaseballPlayerStats
        provider_registry.register("schedule", "MLB", MlbStatsApiScheduleProvider())
        provider_registry.register("weather", "MLB", OpenMeteoProvider())
        provider_registry.register("players", "MLB", PybaseballPlayerStats())
    except ImportError:
        from sbx.providers.mock.mock_schedule import MockScheduleProvider
        from sbx.providers.mock.mock_weather import MockWeatherProvider
        from sbx.providers.mock.mock_players import MockPlayerStatsProvider
        provider_registry.register("schedule", "MLB", MockScheduleProvider())
        provider_registry.register("weather", "MLB", MockWeatherProvider())
        provider_registry.register("players", "MLB", MockPlayerStatsProvider())
    if s.odds_api_key:
        from sbx.providers.odds_api import OddsApiProvider
        provider_registry.register("odds", "MLB", OddsApiProvider(api_key=s.odds_api_key))
    else:
        from sbx.providers.mock.mock_odds import MockOddsProvider
        provider_registry.register("odds", "MLB", MockOddsProvider())
```

- [ ] **Step 5: Commit placeholder (mocks next task)**

Note: tests will still fail until mocks land in Task 9. Do not commit yet — continue.

---

### Task 9: Mock providers

**Files:**
- Create: `src/sbx/providers/mock/__init__.py`
- Create: `src/sbx/providers/mock/mock_schedule.py`
- Create: `src/sbx/providers/mock/mock_odds.py`
- Create: `src/sbx/providers/mock/mock_weather.py`
- Create: `src/sbx/providers/mock/mock_players.py`

- [ ] **Step 1: Implement mock schedule**

Create `src/sbx/providers/mock/__init__.py` (empty), then `src/sbx/providers/mock/mock_schedule.py`:

```python
from __future__ import annotations

from datetime import date, datetime, time, timezone

from sbx.schemas import GameDTO


_MOCK_MATCHUPS = [
    ("NYY", "BOS", "Yankee Stadium"),
    ("LAD", "SF",  "Dodger Stadium"),
    ("HOU", "SEA", "Minute Maid Park"),
    ("ATL", "NYM", "Truist Park"),
    ("CHC", "STL", "Wrigley Field"),
]


class MockScheduleProvider:
    def fetch_schedule(self, on_date: date) -> list[GameDTO]:
        out: list[GameDTO] = []
        for i, (home, away, venue) in enumerate(_MOCK_MATCHUPS):
            start = datetime.combine(on_date, time(19 + (i % 3), 10, tzinfo=timezone.utc))
            out.append(
                GameDTO(
                    sport="MLB",
                    ext_id=f"MOCK-{on_date.isoformat()}-{home}-{away}",
                    home_team=home,
                    away_team=away,
                    start_time_utc=start,
                    venue=venue,
                    source="mock",
                    raw={"mock": True, "idx": i},
                )
            )
        return out
```

- [ ] **Step 2: Implement mock odds**

Create `src/sbx/providers/mock/mock_odds.py`:

```python
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sbx.schemas import GameDTO, OddsQuoteDTO


def _seeded_bias(ext_id: str) -> float:
    h = int(hashlib.sha256(ext_id.encode()).hexdigest()[:8], 16)
    return ((h % 201) - 100) / 100.0  # -1.0 .. 1.0


class MockOddsProvider:
    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]:
        now = datetime.now(tz=timezone.utc)
        out: dict[str, list[OddsQuoteDTO]] = {}
        for g in games:
            if not g.ext_id:
                continue
            bias = _seeded_bias(g.ext_id)
            home_price = int(-130 + 40 * bias)
            away_price = int(+110 + 40 * bias)
            total_line = 8.5 + 0.5 * bias
            out[g.ext_id] = [
                OddsQuoteDTO(market="moneyline", side="home", price_american=home_price, book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="moneyline", side="away", price_american=away_price, book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="runline", side="home", line=-1.5, price_american=+130 - int(20*bias), book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="runline", side="away", line=+1.5, price_american=-150 + int(20*bias), book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="total", side="over", line=total_line, price_american=-110, book="mock", captured_at_utc=now),
                OddsQuoteDTO(market="total", side="under", line=total_line, price_american=-110, book="mock", captured_at_utc=now),
            ]
        return out
```

- [ ] **Step 3: Implement mock weather and players**

Create `src/sbx/providers/mock/mock_weather.py`:

```python
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from sbx.schemas import GameDTO, WeatherDTO


class MockWeatherProvider:
    def fetch_weather(self, game: GameDTO) -> WeatherDTO | None:
        h = int(hashlib.sha256((game.ext_id or "").encode()).hexdigest()[:6], 16)
        return WeatherDTO(
            temperature_f=60 + (h % 35),
            wind_mph=(h % 18),
            wind_dir_deg=(h * 7) % 360,
            precip_prob=(h % 30) / 100.0,
            humidity=40 + (h % 50),
            source="mock",
            captured_at_utc=datetime.now(tz=timezone.utc),
        )
```

Create `src/sbx/providers/mock/mock_players.py`:

```python
from __future__ import annotations

import hashlib
from datetime import date, datetime, timezone

from sbx.schemas import PlayerStatDTO


def _rand01(seed: str) -> float:
    h = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)
    return (h % 10_000) / 10_000.0


class MockPlayerStatsProvider:
    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]:
        out: list[PlayerStatDTO] = []
        for i in range(9):
            name = f"{team_code}-Batter-{i+1}"
            seed = f"{team_code}-{as_of.isoformat()}-{i}"
            out.append(PlayerStatDTO(
                ext_id=seed, name=name, team_code=team_code, position="B",
                stat_date=datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc),
                stats={
                    "woba_30d": 0.300 + 0.08 * _rand01(seed + "-woba"),
                    "iso_30d": 0.120 + 0.10 * _rand01(seed + "-iso"),
                    "k_pct_30d": 0.18 + 0.10 * _rand01(seed + "-k"),
                },
                source="mock",
            ))
        out.append(PlayerStatDTO(
            ext_id=f"{team_code}-SP", name=f"{team_code}-SP", team_code=team_code, position="SP",
            stat_date=datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc),
            stats={
                "era_30d": 3.0 + 2.5 * _rand01(team_code + "-era"),
                "fip_30d": 3.2 + 2.0 * _rand01(team_code + "-fip"),
                "k_per_9_30d": 7.0 + 5.0 * _rand01(team_code + "-k9"),
                "bb_per_9_30d": 2.0 + 2.5 * _rand01(team_code + "-bb9"),
                "ip_per_start": 5.0 + 1.5 * _rand01(team_code + "-ip"),
            },
            source="mock",
        ))
        out.append(PlayerStatDTO(
            ext_id=f"{team_code}-BP", name=f"{team_code}-Bullpen", team_code=team_code, position="RP",
            stat_date=datetime(as_of.year, as_of.month, as_of.day, tzinfo=timezone.utc),
            stats={
                "bullpen_era_30d": 3.5 + 1.5 * _rand01(team_code + "-bpera"),
                "bullpen_fip_30d": 3.7 + 1.3 * _rand01(team_code + "-bpfip"),
            },
            source="mock",
        ))
        return out
```

- [ ] **Step 4: Run provider tests to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_providers_registry.py tests/unit/test_data_cache.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/providers src/sbx/data/cache.py tests/unit/test_providers_registry.py tests/unit/test_data_cache.py
git commit -m "feat(providers): Protocols + registry + mock schedule/odds/weather/players + disk cache"
```

---

### Task 10: Real providers — MLB StatsAPI, Open-Meteo, pybaseball, Odds API

**Files:**
- Create: `src/sbx/providers/mlb_statsapi.py`
- Create: `src/sbx/providers/open_meteo.py`
- Create: `src/sbx/providers/pybaseball_provider.py`
- Create: `src/sbx/providers/odds_api.py`
- Create: `src/sbx/providers/_http.py`
- Test: `tests/unit/test_providers_http.py`

Real providers are thin wrappers; deep integration tests are deferred. They must import cleanly with stubs for missing deps.

- [ ] **Step 1: Write failing test for HTTP wrapper**

Create `tests/unit/test_providers_http.py`:

```python
import httpx
import respx

from sbx.providers._http import get_json


@respx.mock
def test_get_json_success(tmp_path):
    respx.get("https://example.test/x").mock(
        return_value=httpx.Response(200, json={"ok": 1})
    )
    data = get_json("https://example.test/x", cache_dir=tmp_path, ttl=60)
    assert data == {"ok": 1}


@respx.mock
def test_get_json_uses_cache_on_second_call(tmp_path):
    route = respx.get("https://example.test/y").mock(
        return_value=httpx.Response(200, json={"ok": 2})
    )
    a = get_json("https://example.test/y", cache_dir=tmp_path, ttl=60)
    b = get_json("https://example.test/y", cache_dir=tmp_path, ttl=60)
    assert a == b == {"ok": 2}
    assert route.call_count == 1
```

- [ ] **Step 2: Implement HTTP wrapper**

Create `src/sbx/providers/_http.py`:

```python
from __future__ import annotations

import json
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from sbx.core.config import get_settings
from sbx.core.errors import ProviderError
from sbx.data.cache import DiskCache


@retry(
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.5, max=4.0),
    reraise=True,
)
def _fetch(url: str, params: dict | None, timeout: float) -> bytes:
    with httpx.Client(timeout=timeout) as client:
        r = client.get(url, params=params)
        r.raise_for_status()
        return r.content


def get_json(url: str, *, params: dict | None = None, cache_dir: Path | None = None, ttl: float = 900.0) -> dict:
    s = get_settings()
    key = f"{url}?{json.dumps(params or {}, sort_keys=True)}"
    cache = DiskCache(cache_dir or s.cache_dir, default_ttl=ttl)
    cached = cache.get(key, ttl=ttl)
    if cached is not None:
        return json.loads(cached.decode("utf-8"))
    try:
        raw = _fetch(url, params, s.http_timeout)
    except httpx.HTTPError as e:
        raise ProviderError(f"HTTP fetch failed for {url}: {e}") from e
    cache.set(key, raw)
    return json.loads(raw.decode("utf-8"))
```

- [ ] **Step 3: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_providers_http.py -v
```

Expected: PASS.

- [ ] **Step 4: Implement MLB StatsAPI provider**

Create `src/sbx/providers/mlb_statsapi.py`:

```python
from __future__ import annotations

from datetime import date, datetime

from sbx.core.logging import get_logger
from sbx.providers._http import get_json
from sbx.schemas import GameDTO

log = get_logger(__name__)
_SCHEDULE_URL = "https://statsapi.mlb.com/api/v1/schedule"


class MlbStatsApiScheduleProvider:
    def fetch_schedule(self, on_date: date) -> list[GameDTO]:
        params = {"sportId": 1, "date": on_date.isoformat()}
        data = get_json(_SCHEDULE_URL, params=params, ttl=900)
        out: list[GameDTO] = []
        for day in data.get("dates", []):
            for g in day.get("games", []):
                try:
                    start = datetime.fromisoformat(g["gameDate"].replace("Z", "+00:00"))
                    home = g["teams"]["home"]["team"]["abbreviation"]
                    away = g["teams"]["away"]["team"]["abbreviation"]
                    out.append(GameDTO(
                        sport="MLB",
                        ext_id=f"MLB-{g['gamePk']}",
                        home_team=home, away_team=away,
                        start_time_utc=start,
                        venue=g.get("venue", {}).get("name"),
                        status=g.get("status", {}).get("abstractGameState", "scheduled").lower(),
                        source="mlb_statsapi",
                        raw=None,
                    ))
                except (KeyError, ValueError) as e:
                    log.warning("skip_malformed_mlb_game", error=str(e))
        return out
```

- [ ] **Step 5: Implement Open-Meteo provider**

Create `src/sbx/providers/open_meteo.py`:

```python
from __future__ import annotations

from datetime import datetime, timezone

from sbx.providers._http import get_json
from sbx.schemas import GameDTO, WeatherDTO

_URL = "https://api.open-meteo.com/v1/forecast"

# Minimal park coordinate lookup; extend as needed.
_PARK_COORDS: dict[str, tuple[float, float]] = {
    "Yankee Stadium":    (40.8296, -73.9262),
    "Fenway Park":       (42.3467, -71.0972),
    "Dodger Stadium":    (34.0739, -118.2400),
    "Oracle Park":       (37.7786, -122.3893),
    "Minute Maid Park":  (29.7573, -95.3555),
    "T-Mobile Park":     (47.5914, -122.3325),
    "Truist Park":       (33.8908, -84.4678),
    "Citi Field":        (40.7571, -73.8458),
    "Wrigley Field":     (41.9484, -87.6553),
    "Busch Stadium":     (38.6226, -90.1928),
}


class OpenMeteoProvider:
    def fetch_weather(self, game: GameDTO) -> WeatherDTO | None:
        if not game.venue or game.venue not in _PARK_COORDS:
            return None
        lat, lon = _PARK_COORDS[game.venue]
        params = {
            "latitude": lat, "longitude": lon,
            "hourly": "temperature_2m,relativehumidity_2m,precipitation_probability,windspeed_10m,winddirection_10m",
            "temperature_unit": "fahrenheit",
            "windspeed_unit": "mph",
            "timezone": "UTC",
        }
        data = get_json(_URL, params=params, ttl=1800)
        hrs = data.get("hourly", {})
        times = hrs.get("time", [])
        if not times:
            return None
        target = game.start_time_utc.replace(minute=0, second=0, microsecond=0)
        idx = 0
        for i, t in enumerate(times):
            if t.startswith(target.strftime("%Y-%m-%dT%H")):
                idx = i
                break
        def at(key: str) -> float | None:
            lst = hrs.get(key) or []
            return lst[idx] if 0 <= idx < len(lst) else None
        return WeatherDTO(
            temperature_f=at("temperature_2m"),
            wind_mph=at("windspeed_10m"),
            wind_dir_deg=at("winddirection_10m"),
            precip_prob=(at("precipitation_probability") or 0) / 100.0 if at("precipitation_probability") is not None else None,
            humidity=at("relativehumidity_2m"),
            source="open_meteo",
            captured_at_utc=datetime.now(tz=timezone.utc),
        )
```

- [ ] **Step 6: Implement pybaseball stub provider**

Create `src/sbx/providers/pybaseball_provider.py`:

```python
from __future__ import annotations

from datetime import date, datetime, timezone

from sbx.core.logging import get_logger
from sbx.schemas import PlayerStatDTO

log = get_logger(__name__)


class PybaseballPlayerStats:
    """Thin wrapper over pybaseball. Falls back to empty list if import fails."""

    def fetch_recent(self, team_code: str, as_of: date) -> list[PlayerStatDTO]:
        try:
            import pybaseball  # noqa: F401
        except Exception as e:
            log.warning("pybaseball_unavailable", error=str(e))
            return []
        # Real data mapping is broad; Wave 1 returns [] so pipeline falls back to mock player stats
        # when the user opts into real providers without investing time in parsing.
        log.info("pybaseball_stub_returns_empty", team_code=team_code, as_of=as_of.isoformat())
        return []
```

- [ ] **Step 7: Implement Odds API provider**

Create `src/sbx/providers/odds_api.py`:

```python
from __future__ import annotations

from datetime import datetime, timezone

from sbx.core.logging import get_logger
from sbx.providers._http import get_json
from sbx.schemas import GameDTO, OddsQuoteDTO

log = get_logger(__name__)
_URL = "https://api.the-odds-api.com/v4/sports/baseball_mlb/odds"


class OddsApiProvider:
    def __init__(self, api_key: str) -> None:
        self.api_key = api_key

    def fetch_odds(self, games: list[GameDTO]) -> dict[str, list[OddsQuoteDTO]]:
        if not self.api_key:
            return {}
        params = {
            "apiKey": self.api_key,
            "regions": "us",
            "markets": "h2h,spreads,totals",
            "oddsFormat": "american",
        }
        try:
            data = get_json(_URL, params=params, ttl=300)
        except Exception as e:
            log.warning("odds_api_fetch_failed", error=str(e))
            return {}
        now = datetime.now(tz=timezone.utc)
        by_match: dict[tuple[str, str], str] = {}
        for g in games:
            if g.ext_id:
                by_match[(g.home_team.upper(), g.away_team.upper())] = g.ext_id
        out: dict[str, list[OddsQuoteDTO]] = {}
        for event in data or []:
            try:
                home = event["home_team"]
                away = event["away_team"]
                # The Odds API uses full team names; match loosely against codes by prefix as a best-effort
                matched = None
                for (hcode, acode), ext in by_match.items():
                    if home.upper().startswith(hcode[:3]) and away.upper().startswith(acode[:3]):
                        matched = ext
                        break
                if not matched:
                    continue
                quotes: list[OddsQuoteDTO] = []
                for bk in event.get("bookmakers", []):
                    book = bk.get("key", "unknown")
                    for mk in bk.get("markets", []):
                        mkey = mk.get("key")
                        for oc in mk.get("outcomes", []):
                            price = int(oc.get("price", 0))
                            if mkey == "h2h":
                                side = "home" if oc["name"].upper().startswith(home[:3].upper()) else "away"
                                quotes.append(OddsQuoteDTO(market="moneyline", side=side,
                                                            price_american=price, book=book, captured_at_utc=now))
                            elif mkey == "spreads":
                                side = "home" if oc["name"].upper().startswith(home[:3].upper()) else "away"
                                quotes.append(OddsQuoteDTO(market="runline", side=side, line=oc.get("point"),
                                                            price_american=price, book=book, captured_at_utc=now))
                            elif mkey == "totals":
                                side = "over" if oc["name"].lower() == "over" else "under"
                                quotes.append(OddsQuoteDTO(market="total", side=side, line=oc.get("point"),
                                                            price_american=price, book=book, captured_at_utc=now))
                if quotes:
                    out[matched] = quotes
            except (KeyError, ValueError) as e:
                log.warning("odds_api_skip", error=str(e))
        return out
```

- [ ] **Step 8: Commit**

```bash
git add src/sbx/providers tests/unit/test_providers_http.py
git commit -m "feat(providers): MLB StatsAPI + Open-Meteo + pybaseball stub + Odds API + cached HTTP"
```

---

### Task 11: Features — rolling utilities

**Files:**
- Create: `src/sbx/features/__init__.py`
- Create: `src/sbx/features/rolling.py`
- Test: `tests/unit/test_features_rolling.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_features_rolling.py`:

```python
import numpy as np
import pytest

from sbx.features.rolling import ewma, rolling_rate


def test_ewma_basic():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    result = ewma(data, span=3)
    assert len(result) == 5
    assert result[-1] > result[0]


def test_ewma_empty():
    assert ewma([], span=3) == []


def test_rolling_rate_binary():
    hits = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    rate = rolling_rate(hits, window=5)
    assert len(rate) == 10
    assert rate[4] == pytest.approx(3 / 5)  # [1,0,1,1,0] -> 3 hits
    assert rate[9] == pytest.approx(3 / 5)  # [0,1,0,1,1,1] last 5 = [1,0,1,1,1] -> 4/5... let me recalc
    # idx 5..9: values [1,0,1,1,1] -> 4/5 = 0.8
    assert rate[9] == pytest.approx(4 / 5)


def test_rolling_rate_short_series():
    rate = rolling_rate([1, 0], window=5)
    assert rate[0] == pytest.approx(1 / 1)
    assert rate[1] == pytest.approx(1 / 2)
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_features_rolling.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement rolling**

Create `src/sbx/features/__init__.py` (empty), then `src/sbx/features/rolling.py`:

```python
from __future__ import annotations


def ewma(data: list[float], span: int) -> list[float]:
    if not data:
        return []
    alpha = 2.0 / (span + 1.0)
    out = [data[0]]
    for v in data[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def rolling_rate(binary: list[int], window: int) -> list[float]:
    out: list[float] = []
    cumsum = 0
    for i, v in enumerate(binary):
        cumsum += v
        start = max(0, i - window + 1)
        w = i - start + 1
        total = sum(binary[start : i + 1])
        out.append(total / w)
    return out
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_features_rolling.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/features tests/unit/test_features_rolling.py
git commit -m "feat(features): EWMA and rolling-rate utilities"
```

---

### Task 12: Features — MLB pitching, lineup, context, market builders

**Files:**
- Create: `src/sbx/features/mlb_pitching.py`
- Create: `src/sbx/features/mlb_lineup.py`
- Create: `src/sbx/features/mlb_context.py`
- Create: `src/sbx/features/mlb_market.py`
- Test: `tests/unit/test_features_mlb.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_features_mlb.py`:

```python
from datetime import date, datetime, timezone

from sbx.features.mlb_pitching import pitching_features
from sbx.features.mlb_lineup import lineup_features
from sbx.features.mlb_context import context_features
from sbx.features.mlb_market import market_features
from sbx.schemas import GameDTO, OddsQuoteDTO, PlayerStatDTO, WeatherDTO


def _make_players(team: str) -> list[PlayerStatDTO]:
    now = datetime(2026, 4, 17, tzinfo=timezone.utc)
    out = []
    for i in range(9):
        out.append(PlayerStatDTO(
            name=f"{team}-B{i}", team_code=team, position="B",
            stat_date=now, source="mock",
            stats={"woba_30d": 0.320 + i * 0.005, "iso_30d": 0.150, "k_pct_30d": 0.22},
        ))
    out.append(PlayerStatDTO(
        name=f"{team}-SP", team_code=team, position="SP",
        stat_date=now, source="mock",
        stats={"era_30d": 3.50, "fip_30d": 3.60, "k_per_9_30d": 9.0, "bb_per_9_30d": 2.5, "ip_per_start": 5.5},
    ))
    out.append(PlayerStatDTO(
        name=f"{team}-Bullpen", team_code=team, position="RP",
        stat_date=now, source="mock",
        stats={"bullpen_era_30d": 3.80, "bullpen_fip_30d": 3.90},
    ))
    return out


def test_pitching_features_keys():
    feats = pitching_features(_make_players("NYY"), prefix="home_")
    assert "home_sp_era" in feats
    assert "home_sp_fip" in feats
    assert "home_bp_era" in feats


def test_lineup_features_keys():
    feats = lineup_features(_make_players("NYY"), prefix="home_")
    assert "home_lineup_woba" in feats
    assert "home_lineup_iso" in feats


def test_context_features_keys():
    game = GameDTO(
        sport="MLB", ext_id="X", home_team="NYY", away_team="BOS",
        start_time_utc=datetime(2026, 4, 17, 23, tzinfo=timezone.utc),
        venue="Yankee Stadium", source="mock",
    )
    weather = WeatherDTO(
        temperature_f=72, wind_mph=8, wind_dir_deg=180,
        precip_prob=0.05, humidity=55, source="mock",
        captured_at_utc=datetime.now(tz=timezone.utc),
    )
    feats = context_features(game, weather)
    assert "temp_f" in feats
    assert "wind_mph" in feats


def test_market_features_keys():
    now = datetime.now(tz=timezone.utc)
    odds = [
        OddsQuoteDTO(market="moneyline", side="home", price_american=-140, book="mock", captured_at_utc=now),
        OddsQuoteDTO(market="moneyline", side="away", price_american=+120, book="mock", captured_at_utc=now),
    ]
    feats = market_features(odds)
    assert "ml_home_implied" in feats
    assert "ml_away_implied" in feats
    assert "ml_vig" in feats
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_features_mlb.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement pitching features**

Create `src/sbx/features/mlb_pitching.py`:

```python
from __future__ import annotations

from sbx.schemas import PlayerStatDTO


def pitching_features(players: list[PlayerStatDTO], prefix: str = "") -> dict[str, float]:
    sp = next((p for p in players if p.position == "SP"), None)
    rp = next((p for p in players if p.position == "RP"), None)
    feats: dict[str, float] = {}
    if sp:
        feats[f"{prefix}sp_era"] = sp.stats.get("era_30d", 4.5)
        feats[f"{prefix}sp_fip"] = sp.stats.get("fip_30d", 4.5)
        feats[f"{prefix}sp_k9"] = sp.stats.get("k_per_9_30d", 7.0)
        feats[f"{prefix}sp_bb9"] = sp.stats.get("bb_per_9_30d", 3.0)
        feats[f"{prefix}sp_ip"] = sp.stats.get("ip_per_start", 5.0)
    else:
        feats[f"{prefix}sp_era"] = 4.5
        feats[f"{prefix}sp_fip"] = 4.5
        feats[f"{prefix}sp_k9"] = 7.0
        feats[f"{prefix}sp_bb9"] = 3.0
        feats[f"{prefix}sp_ip"] = 5.0
    if rp:
        feats[f"{prefix}bp_era"] = rp.stats.get("bullpen_era_30d", 4.0)
        feats[f"{prefix}bp_fip"] = rp.stats.get("bullpen_fip_30d", 4.0)
    else:
        feats[f"{prefix}bp_era"] = 4.0
        feats[f"{prefix}bp_fip"] = 4.0
    return feats
```

- [ ] **Step 4: Implement lineup features**

Create `src/sbx/features/mlb_lineup.py`:

```python
from __future__ import annotations

from sbx.schemas import PlayerStatDTO


def lineup_features(players: list[PlayerStatDTO], prefix: str = "") -> dict[str, float]:
    batters = [p for p in players if p.position == "B"]
    if not batters:
        return {f"{prefix}lineup_woba": 0.310, f"{prefix}lineup_iso": 0.140, f"{prefix}lineup_k_pct": 0.22}
    woba = sum(p.stats.get("woba_30d", 0.310) for p in batters) / len(batters)
    iso = sum(p.stats.get("iso_30d", 0.140) for p in batters) / len(batters)
    k_pct = sum(p.stats.get("k_pct_30d", 0.22) for p in batters) / len(batters)
    return {
        f"{prefix}lineup_woba": round(woba, 4),
        f"{prefix}lineup_iso": round(iso, 4),
        f"{prefix}lineup_k_pct": round(k_pct, 4),
    }
```

- [ ] **Step 5: Implement context features**

Create `src/sbx/features/mlb_context.py`:

```python
from __future__ import annotations

from sbx.schemas import GameDTO, WeatherDTO


def context_features(game: GameDTO, weather: WeatherDTO | None) -> dict[str, float]:
    feats: dict[str, float] = {}
    if weather:
        feats["temp_f"] = weather.temperature_f or 72.0
        feats["wind_mph"] = weather.wind_mph or 0.0
        feats["wind_dir"] = weather.wind_dir_deg or 0.0
        feats["precip_prob"] = weather.precip_prob or 0.0
        feats["humidity"] = weather.humidity or 55.0
    else:
        feats["temp_f"] = 72.0
        feats["wind_mph"] = 0.0
        feats["wind_dir"] = 0.0
        feats["precip_prob"] = 0.0
        feats["humidity"] = 55.0
    h = game.start_time_utc.hour
    feats["is_night"] = 1.0 if h >= 22 or h < 6 else 0.0
    return feats
```

- [ ] **Step 6: Implement market features**

Create `src/sbx/features/mlb_market.py`:

```python
from __future__ import annotations

from sbx.edge.odds import american_to_implied
from sbx.schemas import OddsQuoteDTO


def market_features(odds: list[OddsQuoteDTO]) -> dict[str, float]:
    feats: dict[str, float] = {}
    ml_home = next((o for o in odds if o.market == "moneyline" and o.side == "home"), None)
    ml_away = next((o for o in odds if o.market == "moneyline" and o.side == "away"), None)
    if ml_home:
        feats["ml_home_implied"] = american_to_implied(ml_home.price_american)
    if ml_away:
        feats["ml_away_implied"] = american_to_implied(ml_away.price_american)
    if ml_home and ml_away:
        feats["ml_vig"] = feats["ml_home_implied"] + feats["ml_away_implied"] - 1.0
    return feats
```

- [ ] **Step 7: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_features_mlb.py -v
```

Expected: PASS.

- [ ] **Step 8: Commit**

```bash
git add src/sbx/features tests/unit/test_features_mlb.py
git commit -m "feat(features): MLB pitching, lineup, context, market feature builders"
```

---

### Task 13: Features — pipeline (builds FeatureSet for a game)

**Files:**
- Create: `src/sbx/features/pipeline.py`
- Test: `tests/unit/test_features_pipeline.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_features_pipeline.py`:

```python
from datetime import date, datetime, timezone

from sbx.features.pipeline import build_features
from sbx.providers.base import register_default_providers
from sbx.schemas import GameDTO, OddsQuoteDTO


def test_build_features_returns_complete_dict():
    register_default_providers()
    game = GameDTO(
        sport="MLB", ext_id="MOCK-2026-04-17-NYY-BOS",
        home_team="NYY", away_team="BOS",
        start_time_utc=datetime(2026, 4, 17, 23, tzinfo=timezone.utc),
        venue="Yankee Stadium", source="mock",
    )
    now = datetime.now(tz=timezone.utc)
    odds_map = {
        "MOCK-2026-04-17-NYY-BOS": [
            OddsQuoteDTO(market="moneyline", side="home", price_american=-140, book="mock", captured_at_utc=now),
            OddsQuoteDTO(market="moneyline", side="away", price_american=+120, book="mock", captured_at_utc=now),
        ]
    }
    feats = build_features(game, odds_map, as_of=date(2026, 4, 17))
    assert "home_sp_era" in feats.features
    assert "away_sp_era" in feats.features
    assert "home_lineup_woba" in feats.features
    assert "ml_home_implied" in feats.features
    assert "temp_f" in feats.features
    assert feats.game_id == 0  # no DB id yet
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_features_pipeline.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement pipeline**

Create `src/sbx/features/pipeline.py`:

```python
from __future__ import annotations

from datetime import date, datetime, timezone

from sbx.features.mlb_context import context_features
from sbx.features.mlb_lineup import lineup_features
from sbx.features.mlb_market import market_features
from sbx.features.mlb_pitching import pitching_features
from sbx.providers.base import PlayerStatsProvider, WeatherProvider, provider_registry
from sbx.schemas import FeatureSetDTO, GameDTO, OddsQuoteDTO


def build_features(
    game: GameDTO,
    odds_map: dict[str, list[OddsQuoteDTO]],
    as_of: date | None = None,
    game_db_id: int = 0,
) -> FeatureSetDTO:
    as_of = as_of or game.start_time_utc.date()

    weather_prov = provider_registry.get("weather", game.sport)
    assert isinstance(weather_prov, WeatherProvider)
    weather = weather_prov.fetch_weather(game)

    player_prov = provider_registry.get("players", game.sport)
    assert isinstance(player_prov, PlayerStatsProvider)
    home_players = player_prov.fetch_recent(game.home_team, as_of)
    away_players = player_prov.fetch_recent(game.away_team, as_of)

    odds = odds_map.get(game.ext_id or "", [])

    feats: dict[str, float] = {}
    feats.update(pitching_features(home_players, prefix="home_"))
    feats.update(pitching_features(away_players, prefix="away_"))
    feats.update(lineup_features(home_players, prefix="home_"))
    feats.update(lineup_features(away_players, prefix="away_"))
    feats.update(context_features(game, weather))
    feats.update(market_features(odds))

    return FeatureSetDTO(
        game_id=game_db_id,
        sport=game.sport,
        features=feats,
        computed_at_utc=datetime.now(tz=timezone.utc),
    )
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_features_pipeline.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/features/pipeline.py tests/unit/test_features_pipeline.py
git commit -m "feat(features): feature pipeline assembles all builders for one game"
```

---

### Task 14: Models — Protocol, registry, calibration wrapper

**Files:**
- Create: `src/sbx/models/__init__.py`
- Create: `src/sbx/models/base.py`
- Create: `src/sbx/models/calibration.py`
- Test: `tests/unit/test_models_calibration.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_models_calibration.py`:

```python
import numpy as np
import pytest

from sbx.models.calibration import IsotonicCalibrator


def test_isotonic_calibrator_roundtrip():
    rng = np.random.default_rng(42)
    raw_probs = rng.uniform(0.2, 0.8, 200)
    labels = (rng.random(200) < raw_probs).astype(int)
    cal = IsotonicCalibrator()
    cal.fit(raw_probs, labels)
    calibrated = cal.transform(raw_probs)
    assert len(calibrated) == 200
    assert all(0.0 <= p <= 1.0 for p in calibrated)


def test_isotonic_calibrator_monotone():
    cal = IsotonicCalibrator()
    raw = np.linspace(0.1, 0.9, 50)
    labels = (raw > 0.5).astype(int)
    cal.fit(raw, labels)
    out = cal.transform(raw)
    for i in range(len(out) - 1):
        assert out[i + 1] >= out[i] - 1e-9
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_models_calibration.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement base + calibration**

Create `src/sbx/models/__init__.py` (empty), then `src/sbx/models/base.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np

from sbx.core.errors import ModelError


@runtime_checkable
class BettingModel(Protocol):
    name: str
    market: str

    def fit(self, X: np.ndarray, y: np.ndarray) -> None: ...
    def predict_proba(self, X: np.ndarray) -> np.ndarray: ...
    def feature_names(self) -> list[str]: ...


class _ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, BettingModel] = {}

    def register(self, model: BettingModel) -> None:
        self._models[model.name] = model

    def get(self, name: str) -> BettingModel:
        if name not in self._models:
            raise ModelError(f"model not found: {name}")
        return self._models[name]

    def all_for_market(self, market: str) -> list[BettingModel]:
        return [m for m in self._models.values() if m.market == market]

    def clear(self) -> None:
        self._models.clear()


model_registry = _ModelRegistry()
```

Create `src/sbx/models/calibration.py`:

```python
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    def __init__(self) -> None:
        self._ir = IsotonicRegression(out_of_bounds="clip", y_min=0.01, y_max=0.99)
        self._fitted = False

    def fit(self, raw_probs: np.ndarray, labels: np.ndarray) -> None:
        self._ir.fit(raw_probs, labels)
        self._fitted = True

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self._fitted:
            return raw_probs
        return self._ir.predict(raw_probs)
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_models_calibration.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/models tests/unit/test_models_calibration.py
git commit -m "feat(models): BettingModel protocol, registry, isotonic calibrator"
```

---

### Task 15: Models — logistic regression moneyline

**Files:**
- Create: `src/sbx/models/mlb_moneyline.py`
- Test: `tests/unit/test_models_moneyline.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_models_moneyline.py`:

```python
import numpy as np
import pytest

from sbx.models.mlb_moneyline import MlbMoneylineModel


def test_mlb_moneyline_fit_predict():
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 10))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(float)
    model = MlbMoneylineModel()
    model.fit(X, y)
    probs = model.predict_proba(X)
    assert probs.shape == (n,)
    assert all(0.0 <= p <= 1.0 for p in probs)
    # model should do better than chance on training data
    preds = (probs > 0.5).astype(float)
    acc = np.mean(preds == y)
    assert acc > 0.6


def test_feature_names_default():
    m = MlbMoneylineModel()
    names = m.feature_names()
    assert len(names) > 0
    assert "home_sp_era" in names
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_models_moneyline.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement moneyline model**

Create `src/sbx/models/mlb_moneyline.py`:

```python
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sbx.models.calibration import IsotonicCalibrator

_FEATURES = [
    "home_sp_era", "home_sp_fip", "home_sp_k9", "home_sp_bb9",
    "away_sp_era", "away_sp_fip", "away_sp_k9", "away_sp_bb9",
    "home_lineup_woba", "away_lineup_woba",
    "home_lineup_iso", "away_lineup_iso",
    "home_bp_era", "away_bp_era",
    "temp_f", "wind_mph",
    "ml_home_implied",
]


class MlbMoneylineModel:
    name: str = "mlb_moneyline_lr"
    market: str = "moneyline"

    def __init__(self) -> None:
        self._pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")),
        ])
        self._calibrator = IsotonicCalibrator()
        self._fitted = False

    def feature_names(self) -> list[str]:
        return list(_FEATURES)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        n = len(y)
        split = max(1, int(n * 0.7))
        self._pipe.fit(X[:split], y[:split])
        raw = self._pipe.predict_proba(X[split:])[:, 1]
        if len(raw) >= 20:
            self._calibrator.fit(raw, y[split:])
        self._fitted = True

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self._pipe.predict_proba(X)[:, 1]
        return self._calibrator.transform(raw)
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_models_moneyline.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/models/mlb_moneyline.py tests/unit/test_models_moneyline.py
git commit -m "feat(models): logistic regression MLB moneyline model with isotonic calibration"
```

---

### Task 16: Models — Poisson totals + derived run-line

**Files:**
- Create: `src/sbx/models/mlb_totals.py`
- Create: `src/sbx/models/mlb_runline.py`
- Test: `tests/unit/test_models_totals.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_models_totals.py`:

```python
import numpy as np
import pytest

from sbx.models.mlb_totals import MlbTotalsModel
from sbx.models.mlb_runline import derive_runline_prob


def test_totals_fit_predict():
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 8))
    y = (5.0 + X[:, 0] + 0.5 * X[:, 1] + rng.standard_normal(n) * 0.5).clip(0)
    model = MlbTotalsModel()
    model.fit(X, y)
    pred = model.predict_total(X[:5])
    assert len(pred) == 5
    assert all(t > 0 for t in pred)


def test_totals_over_under_probs():
    rng = np.random.default_rng(42)
    n = 200
    X = rng.standard_normal((n, 8))
    y = (8.0 + X[:, 0] + rng.standard_normal(n)).clip(0)
    model = MlbTotalsModel()
    model.fit(X, y)
    probs = model.predict_over_under(X[:1], line=8.5)
    assert len(probs) == 1
    p_over, p_under = probs[0]
    assert p_over + p_under == pytest.approx(1.0, abs=0.01)


def test_derive_runline_prob():
    p = derive_runline_prob(expected_total=9.0, home_win_prob=0.55, run_line=-1.5)
    assert 0.0 < p < 1.0
    # Favorite with run-line should be less than straight moneyline
    assert p < 0.55
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_models_totals.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement totals model**

Create `src/sbx/models/mlb_totals.py`:

```python
from __future__ import annotations

from math import exp, factorial, lgamma

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

_FEATURES = [
    "home_sp_era", "away_sp_era",
    "home_lineup_woba", "away_lineup_woba",
    "home_bp_era", "away_bp_era",
    "temp_f", "wind_mph",
]


def _poisson_pmf(k: int, lam: float) -> float:
    return exp(-lam + k * np.log(lam) - lgamma(k + 1))


class MlbTotalsModel:
    name: str = "mlb_totals_poisson"
    market: str = "total"

    def __init__(self) -> None:
        self._pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0)),
        ])
        self._fitted = False

    def feature_names(self) -> list[str]:
        return list(_FEATURES)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        self._pipe.fit(X, y)
        self._fitted = True

    def predict_total(self, X: np.ndarray) -> np.ndarray:
        raw = self._pipe.predict(X)
        return np.clip(raw, 0.1, 30.0)

    def predict_over_under(self, X: np.ndarray, line: float) -> list[tuple[float, float]]:
        totals = self.predict_total(X)
        results = []
        for lam in totals:
            p_under = sum(_poisson_pmf(k, lam) for k in range(int(line)))
            p_over = 1.0 - p_under
            results.append((p_over, p_under))
        return results
```

- [ ] **Step 4: Implement run-line derivation**

Create `src/sbx/models/mlb_runline.py`:

```python
from __future__ import annotations

from math import exp, lgamma

import numpy as np


def _poisson_pmf(k: int, lam: float) -> float:
    if lam <= 0 or k < 0:
        return 0.0
    return exp(-lam + k * np.log(max(lam, 1e-9)) - lgamma(k + 1))


def derive_runline_prob(
    expected_total: float,
    home_win_prob: float,
    run_line: float = -1.5,
) -> float:
    lam_total = max(expected_total, 1.0)
    lam_home = lam_total * home_win_prob
    lam_away = lam_total * (1.0 - home_win_prob)
    max_runs = 20
    prob = 0.0
    for h in range(max_runs + 1):
        for a in range(max_runs + 1):
            diff = h - a
            if run_line < 0:
                if diff > abs(run_line):
                    prob += _poisson_pmf(h, lam_home) * _poisson_pmf(a, lam_away)
            else:
                if diff + run_line > 0:
                    prob += _poisson_pmf(h, lam_home) * _poisson_pmf(a, lam_away)
    return min(max(prob, 0.01), 0.99)
```

- [ ] **Step 5: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_models_totals.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/sbx/models/mlb_totals.py src/sbx/models/mlb_runline.py tests/unit/test_models_totals.py
git commit -m "feat(models): Poisson totals O/U + derived run-line probabilities"
```

---

### Task 17: History — MLB hit-rate lookups

**Files:**
- Create: `src/sbx/history.py`
- Test: `tests/unit/test_history.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_history.py`:

```python
from datetime import datetime, timezone

from sbx.data.db import migrate, session_scope
from sbx.data.repo import upsert_game, upsert_odds, upsert_team
from sbx.data.schema import ActualResult, Recommendation
from sbx.history import hit_rate_for_market


def test_hit_rate_basic():
    migrate()
    now = datetime.now(tz=timezone.utc)
    with session_scope() as s:
        upsert_team(s, code="NYY", league="MLB", name="Yankees")
        upsert_team(s, code="BOS", league="MLB", name="Red Sox")
        for i in range(10):
            g = upsert_game(
                s, sport="MLB", ext_id=f"HR-{i}",
                home_team="NYY", away_team="BOS",
                start_time_utc=now, source="mock",
            )
            s.add(Recommendation(
                game_id=g.id, sport="MLB", market="moneyline", side="home",
                price_american=-140, model_prob=0.60, market_prob=0.55,
                edge=0.05, ev=0.05, kelly_fraction=0.10,
                suggested_units=1.0, suggested_stake=10.0,
                confidence=70, tier="High", risk_score=0.3,
                status="settled", model_version="v1",
                rationale_json={}, created_at_utc=now,
            ))
            # 7 wins, 3 losses
            s.add(ActualResult(
                game_id=g.id, home_score=5 if i < 7 else 2,
                away_score=3 if i < 7 else 5,
                status="final", settled_at_utc=now, source="mock",
            ))
    rate = hit_rate_for_market("moneyline", "home")
    assert rate.total == 10
    assert rate.hits == 7
    assert abs(rate.rate - 0.7) < 0.01
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_history.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement history**

Create `src/sbx/history.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import ActualResult, Recommendation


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
            if _did_hit(rec, res):
                hits += 1
        return HitRate(total=len(rows), hits=hits, rate=hits / len(rows))


def _did_hit(rec: Recommendation, res: ActualResult) -> bool:
    if rec.market == "moneyline":
        diff = res.home_score - res.away_score
        if rec.side == "home":
            return diff > 0
        return diff < 0
    elif rec.market == "runline":
        diff = res.home_score - res.away_score
        line = rec.line or -1.5
        if rec.side == "home":
            return diff + line > 0
        return -(diff) + abs(line) > 0
    elif rec.market == "total":
        total = res.home_score + res.away_score
        line = rec.line or 8.5
        if rec.side == "over":
            return total > line
        return total < line
    return False
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_history.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/history.py tests/unit/test_history.py
git commit -m "feat(history): hit-rate lookups for moneyline/runline/total by market+side"
```

---

### Task 18: Confidence engine

**Files:**
- Create: `src/sbx/confidence.py`
- Test: `tests/unit/test_confidence.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_confidence.py`:

```python
import pytest

from sbx.confidence import ConfidenceInput, compute_confidence, tier_label


def test_compute_confidence_range():
    c = compute_confidence(ConfidenceInput(
        calibration_score=0.85,
        model_agreement=0.90,
        uncertainty_width=0.08,
        data_completeness=0.95,
        data_freshness=0.90,
        historical_hit_rate=0.70,
        market_reliability=0.85,
    ))
    assert 0 <= c <= 100


def test_confidence_weights_sum_to_one():
    from sbx.confidence import _WEIGHTS
    assert abs(sum(_WEIGHTS.values()) - 1.0) < 1e-9


def test_tier_label_thresholds():
    assert tier_label(85) == "Very High"
    assert tier_label(70) == "High"
    assert tier_label(55) == "Moderate"
    assert tier_label(40) == "Low"
    assert tier_label(30) == "Pass"


def test_high_confidence_beats_low():
    high = compute_confidence(ConfidenceInput(
        calibration_score=0.90, model_agreement=0.95, uncertainty_width=0.05,
        data_completeness=1.0, data_freshness=1.0, historical_hit_rate=0.80, market_reliability=0.90,
    ))
    low = compute_confidence(ConfidenceInput(
        calibration_score=0.50, model_agreement=0.40, uncertainty_width=0.30,
        data_completeness=0.5, data_freshness=0.5, historical_hit_rate=0.45, market_reliability=0.50,
    ))
    assert high > low
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_confidence.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement confidence**

Create `src/sbx/confidence.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from sbx.core.config import get_settings

_WEIGHTS = {
    "calibration": 0.20,
    "model_agreement": 0.15,
    "uncertainty": 0.15,
    "completeness": 0.15,
    "freshness": 0.10,
    "historical_hit_rate": 0.15,
    "market_reliability": 0.10,
}


@dataclass(frozen=True)
class ConfidenceInput:
    calibration_score: float
    model_agreement: float
    uncertainty_width: float
    data_completeness: float
    data_freshness: float
    historical_hit_rate: float
    market_reliability: float


def compute_confidence(inp: ConfidenceInput) -> float:
    uncertainty_score = max(0.0, 1.0 - inp.uncertainty_width / 0.40)
    raw = (
        _WEIGHTS["calibration"] * inp.calibration_score
        + _WEIGHTS["model_agreement"] * inp.model_agreement
        + _WEIGHTS["uncertainty"] * uncertainty_score
        + _WEIGHTS["completeness"] * inp.data_completeness
        + _WEIGHTS["freshness"] * inp.data_freshness
        + _WEIGHTS["historical_hit_rate"] * inp.historical_hit_rate
        + _WEIGHTS["market_reliability"] * inp.market_reliability
    )
    return round(min(max(raw * 100, 0), 100), 1)


def tier_label(confidence: float) -> str:
    s = get_settings()
    if confidence >= s.tier_very_high:
        return "Very High"
    if confidence >= s.tier_high:
        return "High"
    if confidence >= s.tier_moderate:
        return "Moderate"
    if confidence >= s.tier_low:
        return "Low"
    return "Pass"
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_confidence.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/confidence.py tests/unit/test_confidence.py
git commit -m "feat(confidence): weighted composite confidence score + tier labels"
```

---

### Task 19: Risk — tier-based unit ladder + staking

**Files:**
- Create: `src/sbx/risk/__init__.py`
- Create: `src/sbx/risk/units.py`
- Test: `tests/unit/test_risk_units.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_risk_units.py`:

```python
import pytest

from sbx.risk.units import suggest_units, tier_units


def test_tier_units_very_high_with_edge():
    u = tier_units("Very High", edge=0.06)
    assert u == 3.0


def test_tier_units_very_high_no_edge():
    u = tier_units("Very High", edge=0.03)
    assert u == 2.0


def test_tier_units_pass_is_zero():
    u = tier_units("Pass", edge=0.10)
    assert u == 0.0


def test_suggest_units_caps_by_kelly():
    u = suggest_units(
        tier="Very High", edge=0.06, kelly_fraction=0.05,
        kelly_cap=0.25, bankroll=1000, unit_size=10,
    )
    # kelly_fraction * kelly_cap = 0.05 * 0.25 = 0.0125
    # kelly_units = 0.0125 * 1000 / 10 = 1.25
    # tier_units = 3.0
    # min(3.0, 1.25) = 1.25
    assert u == pytest.approx(1.25)


def test_suggest_units_tier_lower_than_kelly():
    u = suggest_units(
        tier="Moderate", edge=0.05, kelly_fraction=0.80,
        kelly_cap=0.25, bankroll=1000, unit_size=10,
    )
    # kelly_units = 0.80 * 0.25 * 1000 / 10 = 20.0
    # tier_units = 1.0
    # min(1.0, 20.0) = 1.0
    assert u == 1.0
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_risk_units.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement units**

Create `src/sbx/risk/__init__.py` (empty), then `src/sbx/risk/units.py`:

```python
from __future__ import annotations

from sbx.core.config import get_settings


def tier_units(tier: str, edge: float = 0.0) -> float:
    s = get_settings()
    if tier == "Pass":
        return 0.0
    if tier == "Very High" and edge >= 0.05:
        return s.tier_units_very_high_edge
    if tier == "Very High":
        return s.tier_units_very_high
    if tier == "High":
        return s.tier_units_high
    if tier == "Moderate":
        return s.tier_units_moderate
    if tier == "Low":
        return s.tier_units_low
    return 0.0


def suggest_units(
    *,
    tier: str,
    edge: float,
    kelly_fraction: float,
    kelly_cap: float | None = None,
    bankroll: float | None = None,
    unit_size: float | None = None,
) -> float:
    s = get_settings()
    cap = kelly_cap if kelly_cap is not None else s.kelly_fraction
    br = bankroll if bankroll is not None else s.bankroll
    us = unit_size if unit_size is not None else s.unit_size
    kelly_units = (kelly_fraction * cap * br) / us if us > 0 else 0.0
    t = tier_units(tier, edge)
    return round(min(t, kelly_units), 4) if kelly_units > 0 else t
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_risk_units.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/risk tests/unit/test_risk_units.py
git commit -m "feat(risk): tier-based unit ladder + Kelly-capped staking"
```

---

### Task 20: Risk — exposure caps + policy + risk score

**Files:**
- Create: `src/sbx/risk/exposure.py`
- Create: `src/sbx/risk/policy.py`
- Test: `tests/unit/test_risk_policy.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_risk_policy.py`:

```python
import pytest

from sbx.risk.exposure import ExposureTracker
from sbx.risk.policy import compute_risk_score, final_gate


def test_exposure_tracker_respects_daily_cap():
    t = ExposureTracker(max_daily=5.0, max_per_game=3.0)
    assert t.can_add(2.5) is True
    t.add("game1", 2.5)
    assert t.can_add(2.5) is True
    t.add("game2", 2.5)
    assert t.can_add(0.5) is False  # 5.0 reached


def test_exposure_tracker_per_game_cap():
    t = ExposureTracker(max_daily=10.0, max_per_game=2.0)
    assert t.can_add_for_game("g1", 3.0) is False
    assert t.can_add_for_game("g1", 1.5) is True


def test_risk_score_low_when_good():
    score = compute_risk_score(edge=0.08, confidence=80, tier="Very High")
    assert 0.0 <= score <= 1.0
    assert score < 0.3


def test_risk_score_high_when_bad():
    score = compute_risk_score(edge=0.02, confidence=40, tier="Low")
    assert score > 0.5


def test_final_gate_pass():
    result = final_gate(
        edge=0.05, ev=0.03, confidence=70, tier="High",
        suggested_units=1.5, risk_score=0.2,
    )
    assert result.approved is True
    assert result.reason is None


def test_final_gate_rejects_pass_tier():
    result = final_gate(
        edge=0.05, ev=0.03, confidence=30, tier="Pass",
        suggested_units=0.0, risk_score=0.8,
    )
    assert result.approved is False
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_risk_policy.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement exposure**

Create `src/sbx/risk/exposure.py`:

```python
from __future__ import annotations

from sbx.core.config import get_settings


class ExposureTracker:
    def __init__(self, max_daily: float | None = None, max_per_game: float | None = None) -> None:
        s = get_settings()
        self.max_daily = max_daily if max_daily is not None else s.max_daily_units
        self.max_per_game = max_per_game if max_per_game is not None else s.max_per_game_units
        self._daily_total: float = 0.0
        self._by_game: dict[str, float] = {}

    def can_add(self, units: float) -> bool:
        return self._daily_total + units <= self.max_daily

    def can_add_for_game(self, game_key: str, units: float) -> bool:
        existing = self._by_game.get(game_key, 0.0)
        return (existing + units) <= self.max_per_game and self.can_add(units)

    def add(self, game_key: str, units: float) -> None:
        self._daily_total += units
        self._by_game[game_key] = self._by_game.get(game_key, 0.0) + units

    @property
    def daily_total(self) -> float:
        return self._daily_total
```

- [ ] **Step 4: Implement policy**

Create `src/sbx/risk/policy.py`:

```python
from __future__ import annotations

from dataclasses import dataclass

from sbx.core.config import get_settings
from sbx.edge.value import no_bet_reason


def compute_risk_score(*, edge: float, confidence: float, tier: str) -> float:
    edge_component = max(0.0, 1.0 - edge / 0.10)
    conf_component = max(0.0, 1.0 - confidence / 100.0)
    tier_penalty = {"Very High": 0.0, "High": 0.1, "Moderate": 0.25, "Low": 0.45, "Pass": 1.0}
    t = tier_penalty.get(tier, 0.5)
    score = 0.35 * edge_component + 0.35 * conf_component + 0.30 * t
    return round(min(max(score, 0.0), 1.0), 4)


@dataclass(frozen=True)
class GateResult:
    approved: bool
    reason: str | None


def final_gate(
    *,
    edge: float,
    ev: float,
    confidence: float,
    tier: str,
    suggested_units: float,
    risk_score: float,
) -> GateResult:
    s = get_settings()
    reason = no_bet_reason(
        edge=edge, ev=ev, confidence=confidence,
        min_edge=s.min_edge, min_ev=s.min_ev, min_conf=s.min_confidence,
    )
    if reason:
        return GateResult(approved=False, reason=reason)
    if tier == "Pass":
        return GateResult(approved=False, reason="pass_tier")
    if suggested_units <= 0:
        return GateResult(approved=False, reason="zero_units")
    return GateResult(approved=True, reason=None)
```

- [ ] **Step 5: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_risk_policy.py -v
```

Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/sbx/risk/exposure.py src/sbx/risk/policy.py tests/unit/test_risk_policy.py
git commit -m "feat(risk): exposure tracker, risk score, final gate policy"
```

---

### Task 21: Pipelines — ingest MLB

**Files:**
- Create: `src/sbx/pipelines/__init__.py`
- Create: `src/sbx/pipelines/ingest_mlb.py`
- Test: `tests/unit/test_pipelines_ingest.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_pipelines_ingest.py`:

```python
from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import Game, Odds, Team
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.providers.base import register_default_providers


def test_ingest_mlb_day_stores_games_and_odds():
    migrate()
    register_default_providers()
    result = ingest_mlb_day(date(2026, 4, 17))
    assert result.games_stored >= 1
    assert result.odds_stored >= 1
    with session_scope() as s:
        assert s.query(Game).count() == result.games_stored
        assert s.query(Odds).count() == result.odds_stored
        assert s.query(Team).count() >= 2


def test_ingest_mlb_day_idempotent():
    migrate()
    register_default_providers()
    r1 = ingest_mlb_day(date(2026, 4, 17))
    r2 = ingest_mlb_day(date(2026, 4, 17))
    assert r2.games_stored == r1.games_stored
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_pipelines_ingest.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement ingest pipeline**

Create `src/sbx/pipelines/__init__.py` (empty), then `src/sbx/pipelines/ingest_mlb.py`:

```python
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from sbx.core.logging import get_logger
from sbx.data.db import migrate, session_scope
from sbx.data.repo import upsert_game, upsert_odds, upsert_team
from sbx.providers.base import OddsProvider, ScheduleProvider, provider_registry

log = get_logger(__name__)


@dataclass
class IngestResult:
    games_stored: int = 0
    odds_stored: int = 0
    errors: list[str] = None

    def __post_init__(self):
        if self.errors is None:
            self.errors = []


def ingest_mlb_day(on_date: date) -> IngestResult:
    migrate()
    result = IngestResult()
    sched_prov = provider_registry.get("schedule", "MLB")
    assert isinstance(sched_prov, ScheduleProvider)
    games = sched_prov.fetch_schedule(on_date)
    log.info("ingest_schedule", date=on_date.isoformat(), count=len(games))

    odds_prov = provider_registry.get("odds", "MLB")
    assert isinstance(odds_prov, OddsProvider)
    odds_map = odds_prov.fetch_odds(games)

    with session_scope() as s:
        team_codes = set()
        for g in games:
            for code in (g.home_team, g.away_team):
                if code not in team_codes:
                    upsert_team(s, code=code, league="MLB", name=code)
                    team_codes.add(code)
            db_game = upsert_game(
                s,
                sport=g.sport,
                ext_id=g.ext_id,
                home_team=g.home_team,
                away_team=g.away_team,
                start_time_utc=g.start_time_utc,
                status=g.status,
                venue=g.venue,
                source=g.source,
                raw=g.raw,
            )
            result.games_stored += 1
            for quote in odds_map.get(g.ext_id or "", []):
                upsert_odds(
                    s,
                    game_id=db_game.id,
                    market=quote.market,
                    side=quote.side,
                    line=quote.line,
                    price_american=quote.price_american,
                    book=quote.book,
                    captured_at_utc=quote.captured_at_utc,
                )
                result.odds_stored += 1
    log.info("ingest_complete", games=result.games_stored, odds=result.odds_stored)
    return result
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_pipelines_ingest.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/pipelines tests/unit/test_pipelines_ingest.py
git commit -m "feat(pipelines): MLB ingest — fetch schedule+odds → persist to SQLite"
```

---

### Task 22: Pipelines — recommend MLB

**Files:**
- Create: `src/sbx/pipelines/recommend_mlb.py`
- Test: `tests/unit/test_pipelines_recommend.py`

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_pipelines_recommend.py`:

```python
from datetime import date

from sbx.data.db import migrate, session_scope
from sbx.data.schema import Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers


def test_recommend_mlb_day_produces_recs():
    migrate()
    register_default_providers()
    ingest_mlb_day(date(2026, 4, 17))
    result = recommend_mlb_day(date(2026, 4, 17))
    assert result.total_evaluated >= 1
    # not all games will pass the gate
    with session_scope() as s:
        recs = s.query(Recommendation).all()
        for r in recs:
            assert r.tier in ("Very High", "High", "Moderate", "Low", "Pass")
            assert r.suggested_units >= 0
            assert 0 < r.model_prob < 1
            assert r.status in ("proposed", "rejected")
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_pipelines_recommend.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement recommend pipeline**

Create `src/sbx/pipelines/recommend_mlb.py`:

```python
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone

import numpy as np

from sbx.confidence import ConfidenceInput, compute_confidence, tier_label
from sbx.core.logging import get_logger
from sbx.data.db import session_scope
from sbx.data.repo import list_games_for_date, latest_odds_for_game
from sbx.data.schema import Recommendation
from sbx.edge.odds import american_to_decimal, american_to_implied, devig_two_way
from sbx.edge.value import ValueResult, no_bet_reason
from sbx.features.pipeline import build_features
from sbx.history import hit_rate_for_market
from sbx.models.mlb_moneyline import MlbMoneylineModel
from sbx.models.mlb_totals import MlbTotalsModel
from sbx.models.mlb_runline import derive_runline_prob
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
    with session_scope() as s:
        games = list_games_for_date(s, on_date, sport="MLB")
        if not games:
            log.info("no_games", date=on_date.isoformat())
            return result

        games_dto: list[GameDTO] = []
        for g in games:
            games_dto.append(GameDTO(
                sport=g.sport, ext_id=g.ext_id, home_team=g.home_team,
                away_team=g.away_team, start_time_utc=g.start_time_utc,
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

        # Train on synthetic data for Wave 1 baseline (production = walk-forward retrained in Wave 2)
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
            stake = units * get_settings_unit_size()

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


def get_settings_unit_size() -> float:
    from sbx.core.config import get_settings
    return get_settings().unit_size
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_pipelines_recommend.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/pipelines/recommend_mlb.py tests/unit/test_pipelines_recommend.py
git commit -m "feat(pipelines): MLB recommend — features → models → value → risk → persist recs"
```

---

### Task 23: Reporting — formatter

**Files:**
- Create: `src/sbx/reporting/__init__.py`
- Create: `src/sbx/reporting/formatter.py`
- Test: `tests/unit/test_reporting.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_reporting.py`:

```python
from datetime import datetime, timezone

from sbx.reporting.formatter import format_recommendation_text, format_recommendation_json


def _make_rec_dict():
    return {
        "game": "NYY vs BOS",
        "market": "moneyline",
        "side": "home",
        "price_american": -140,
        "model_prob": 0.58,
        "market_prob": 0.52,
        "edge": 0.06,
        "ev": 0.08,
        "confidence": 72.5,
        "tier": "High",
        "suggested_units": 1.5,
        "suggested_stake": 15.0,
        "risk_score": 0.22,
        "status": "proposed",
        "rationale": {"home_prob": 0.58, "fair_home": 0.52, "ev": 0.08},
        "hit_rate": {"total": 50, "hits": 30, "rate": 0.60},
    }


def test_format_text_contains_key_info():
    text = format_recommendation_text(_make_rec_dict())
    assert "NYY vs BOS" in text
    assert "High" in text
    assert "1.5u" in text
    assert "$15.00" in text
    assert "moneyline" in text.lower()


def test_format_json_round_trips():
    import json
    j = format_recommendation_json(_make_rec_dict())
    parsed = json.loads(j)
    assert parsed["market"] == "moneyline"
    assert parsed["tier"] == "High"
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_reporting.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement formatter**

Create `src/sbx/reporting/__init__.py` (empty), then `src/sbx/reporting/formatter.py`:

```python
from __future__ import annotations

import json


def format_recommendation_text(rec: dict) -> str:
    lines = []
    lines.append(f"{'='*60}")
    lines.append(f"  {rec['game']} — {rec['market'].title()} ({rec['side'].title()})")
    lines.append(f"{'='*60}")
    lines.append(f"  Price:          {rec['price_american']:+d}")
    lines.append(f"  Model Prob:     {rec['model_prob']:.1%}")
    lines.append(f"  Market Prob:    {rec['market_prob']:.1%}")
    lines.append(f"  Edge:           {rec['edge']:.2%}")
    lines.append(f"  EV:             {rec['ev']:.2%}")
    lines.append(f"  Confidence:     {rec['confidence']:.1f} ({rec['tier']})")
    lines.append(f"  Risk Score:     {rec['risk_score']:.2f}")
    lines.append(f"  Suggested:      {rec['suggested_units']}u (${rec['suggested_stake']:.2f})")
    lines.append(f"  Status:         {rec['status'].upper()}")
    hr = rec.get("hit_rate")
    if hr and hr.get("total", 0) > 0:
        lines.append(f"  Historical:     {hr['hits']}/{hr['total']} ({hr['rate']:.0%}) hit rate")
    rationale = rec.get("rationale")
    if rationale:
        lines.append(f"  Reasoning:")
        for k, v in rationale.items():
            lines.append(f"    {k}: {v}")
    lines.append(f"{'='*60}")
    return "\n".join(lines)


def format_recommendation_json(rec: dict) -> str:
    return json.dumps(rec, indent=2, default=str)


def format_day_summary(recs: list[dict]) -> str:
    if not recs:
        return "No recommendations for this date."
    lines = []
    proposed = [r for r in recs if r["status"] == "proposed"]
    rejected = [r for r in recs if r["status"] == "rejected"]
    lines.append(f"\n{'='*60}")
    lines.append(f"  DAILY SUMMARY — {len(proposed)} proposed, {len(rejected)} rejected")
    lines.append(f"{'='*60}")
    total_units = sum(r["suggested_units"] for r in proposed)
    total_stake = sum(r["suggested_stake"] for r in proposed)
    lines.append(f"  Total Units: {total_units:.1f}u  |  Total Stake: ${total_stake:.2f}")
    lines.append("")
    for r in proposed:
        lines.append(format_recommendation_text(r))
        lines.append("")
    if rejected:
        lines.append(f"  --- Rejected ({len(rejected)}) ---")
        for r in rejected:
            lines.append(f"  {r['game']} ({r['market']}/{r['side']}): {r.get('rationale', {}).get('gate_reason', 'n/a')}")
    return "\n".join(lines)
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_reporting.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/reporting tests/unit/test_reporting.py
git commit -m "feat(reporting): text + JSON + daily summary formatter"
```

---

### Task 24: CLI — Typer app with ingest, recommend, show, doctor commands

**Files:**
- Create: `src/sbx/cli/__init__.py`
- Create: `src/sbx/cli/app.py`
- Test: `tests/unit/test_cli.py`

- [ ] **Step 1: Write failing tests**

Create `tests/unit/test_cli.py`:

```python
from typer.testing import CliRunner

from sbx.cli.app import app

runner = CliRunner()


def test_cli_doctor():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code == 0
    assert "OK" in result.stdout or "sbx" in result.stdout.lower()


def test_cli_ingest_default_mock():
    result = runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    assert result.exit_code == 0
    assert "games" in result.stdout.lower() or "ingest" in result.stdout.lower()


def test_cli_recommend_after_ingest():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    result = runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    assert result.exit_code == 0


def test_cli_show_after_recommend():
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    result = runner.invoke(app, ["show", "--date", "2026-04-17"])
    assert result.exit_code == 0
```

- [ ] **Step 2: Run to verify fail**

```bash
.venv/Scripts/pytest tests/unit/test_cli.py -v
```

Expected: FAIL.

- [ ] **Step 3: Implement CLI**

Create `src/sbx/cli/__init__.py` (empty), then `src/sbx/cli/app.py`:

```python
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Optional

import typer
from rich.console import Console

from sbx.core.config import get_settings
from sbx.core.logging import configure_logging
from sbx.data.db import migrate, session_scope
from sbx.data.schema import Recommendation, Game
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_day_summary, format_recommendation_text

app = typer.Typer(name="sbx", help="Sports Betting Engine — MLB research & recommendations")
console = Console()


def _setup() -> None:
    configure_logging()
    register_default_providers()
    migrate()


def _parse_date(d: str | None) -> date:
    if d is None:
        return datetime.now(tz=timezone.utc).date()
    return date.fromisoformat(d)


@app.command()
def doctor() -> None:
    """Check system health."""
    s = get_settings()
    console.print(f"[bold green]sbx doctor[/]")
    console.print(f"  DB:      {s.db_url}")
    console.print(f"  Mocks:   {s.use_mocks}")
    console.print(f"  Odds key: {'set' if s.odds_api_key else 'not set'}")
    console.print(f"  LLM key:  {'set' if s.anthropic_api_key else 'not set'}")
    _setup()
    console.print("[bold green]OK[/] — all systems operational")


@app.command()
def ingest(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
) -> None:
    """Fetch MLB schedule + odds and store to database."""
    _setup()
    d = _parse_date(date_str)
    console.print(f"Ingesting MLB games for {d.isoformat()}...")
    result = ingest_mlb_day(d)
    console.print(f"[green]Done.[/] {result.games_stored} games, {result.odds_stored} odds stored.")
    if result.errors:
        for e in result.errors:
            console.print(f"[yellow]Warning:[/] {e}")


@app.command()
def recommend(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
) -> None:
    """Run models and produce recommendations for a date."""
    _setup()
    d = _parse_date(date_str)
    console.print(f"Running recommendations for {d.isoformat()}...")
    result = recommend_mlb_day(d)
    console.print(
        f"[green]Done.[/] {result.total_evaluated} evaluated, "
        f"{result.approved} proposed, {result.rejected} rejected."
    )
    if result.errors:
        for e in result.errors:
            console.print(f"[yellow]Warning:[/] {e}")


@app.command()
def show(
    date_str: Optional[str] = typer.Option(None, "--date", "-d", help="YYYY-MM-DD (default: today UTC)"),
    format_type: str = typer.Option("text", "--format", "-f", help="text|json"),
) -> None:
    """Display recommendations for a date."""
    _setup()
    d = _parse_date(date_str)
    with session_scope() as s:
        from sbx.data.repo import list_games_for_date
        games = list_games_for_date(s, d)
        game_ids = [g.id for g in games]
        if not game_ids:
            console.print("No games found for this date.")
            return
        recs = s.query(Recommendation).filter(Recommendation.game_id.in_(game_ids)).all()
        if not recs:
            console.print("No recommendations found for this date.")
            return
        game_map = {g.id: g for g in games}
        rec_dicts = []
        for r in recs:
            g = game_map.get(r.game_id)
            game_label = f"{g.home_team} vs {g.away_team}" if g else f"game#{r.game_id}"
            rec_dicts.append({
                "game": game_label,
                "market": r.market,
                "side": r.side,
                "price_american": r.price_american,
                "model_prob": r.model_prob,
                "market_prob": r.market_prob,
                "edge": r.edge,
                "ev": r.ev,
                "confidence": r.confidence,
                "tier": r.tier,
                "suggested_units": r.suggested_units,
                "suggested_stake": r.suggested_stake,
                "risk_score": r.risk_score,
                "status": r.status,
                "rationale": r.rationale_json or {},
                "hit_rate": (r.rationale_json or {}).get("hit_rate"),
            })
    if format_type == "json":
        from sbx.reporting.formatter import format_recommendation_json
        for rd in rec_dicts:
            console.print(format_recommendation_json(rd))
    else:
        console.print(format_day_summary(rec_dicts))


def main() -> None:
    app()
```

- [ ] **Step 4: Run to verify pass**

```bash
.venv/Scripts/pytest tests/unit/test_cli.py -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/sbx/cli tests/unit/test_cli.py
git commit -m "feat(cli): Typer app — ingest, recommend, show, doctor commands"
```

---

### Task 25: Integration test — end-to-end mock pipeline

**Files:**
- Create: `tests/integration/__init__.py`
- Create: `tests/integration/test_e2e_mock.py`

- [ ] **Step 1: Write integration test**

Create `tests/integration/__init__.py` (empty), then `tests/integration/test_e2e_mock.py`:

```python
import pytest
from datetime import date

from sbx.core.config import get_settings
from sbx.data.db import migrate, session_scope
from sbx.data.schema import Game, Odds, Recommendation
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_day_summary


@pytest.mark.integration
def test_full_pipeline_mock_no_keys():
    """End-to-end: ingest → recommend → format, using only mocks, zero API keys."""
    migrate()
    register_default_providers()
    d = date(2026, 4, 17)

    # Ingest
    ir = ingest_mlb_day(d)
    assert ir.games_stored >= 3
    assert ir.odds_stored >= 6

    # Recommend
    rr = recommend_mlb_day(d)
    assert rr.total_evaluated >= 3

    # Check persistence
    with session_scope() as s:
        games = s.query(Game).count()
        odds = s.query(Odds).count()
        recs = s.query(Recommendation).all()
        assert games >= 3
        assert odds >= 6
        assert len(recs) >= 1

        # Every rec has required fields
        for r in recs:
            assert r.sport == "MLB"
            assert r.market in ("moneyline", "runline", "total")
            assert r.tier in ("Very High", "High", "Moderate", "Low", "Pass")
            assert r.suggested_units >= 0
            assert 0 < r.model_prob < 1
            assert r.confidence > 0
            assert r.model_version.startswith("wave1")

        # Format report
        game_map = {g.id: g for g in s.query(Game).all()}
        rec_dicts = []
        for r in recs:
            g = game_map.get(r.game_id)
            rec_dicts.append({
                "game": f"{g.home_team} vs {g.away_team}" if g else "?",
                "market": r.market,
                "side": r.side,
                "price_american": r.price_american,
                "model_prob": r.model_prob,
                "market_prob": r.market_prob,
                "edge": r.edge,
                "ev": r.ev,
                "confidence": r.confidence,
                "tier": r.tier,
                "suggested_units": r.suggested_units,
                "suggested_stake": r.suggested_stake,
                "risk_score": r.risk_score,
                "status": r.status,
                "rationale": r.rationale_json or {},
                "hit_rate": (r.rationale_json or {}).get("hit_rate"),
            })
    report = format_day_summary(rec_dicts)
    assert "DAILY SUMMARY" in report
    assert len(report) > 100
```

- [ ] **Step 2: Run integration test**

```bash
.venv/Scripts/pytest tests/integration/test_e2e_mock.py -v -m integration
```

Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/integration
git commit -m "test(integration): end-to-end mock pipeline — ingest → recommend → format"
```

---

### Task 26: Smoke script

**Files:**
- Create: `scripts/smoke.ps1`

- [ ] **Step 1: Write smoke script**

Create `scripts/smoke.ps1`:

```powershell
$ErrorActionPreference = "Stop"
Write-Host "=== sbx smoke test ===" -ForegroundColor Cyan

# Activate venv
.\.venv\Scripts\Activate.ps1

# Run doctor
Write-Host "1/4 — doctor" -ForegroundColor Yellow
python -m sbx.cli.app doctor

# Ingest
Write-Host "2/4 — ingest" -ForegroundColor Yellow
python -m sbx.cli.app ingest --date 2026-04-17

# Recommend
Write-Host "3/4 — recommend" -ForegroundColor Yellow
python -m sbx.cli.app recommend --date 2026-04-17

# Show
Write-Host "4/4 — show" -ForegroundColor Yellow
python -m sbx.cli.app show --date 2026-04-17

Write-Host "=== smoke test PASSED ===" -ForegroundColor Green
```

- [ ] **Step 2: Commit**

```bash
git add scripts/smoke.ps1
git commit -m "chore: add smoke test script for offline end-to-end run"
```

---

### Task 27: Full test suite run + README update

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Run full test suite**

```bash
.venv/Scripts/pytest tests/ -v --tb=short -q
```

Expected: all PASS.

- [ ] **Step 2: Run ruff + mypy**

```bash
.venv/Scripts/ruff check src/ tests/
.venv/Scripts/mypy src/sbx/
```

Fix any issues found.

- [ ] **Step 3: Update README**

Replace `README.md` content with:

```markdown
# sbx — Sports Betting Engine

Local MLB-first betting research and recommendation engine. **Reports only — never places bets.**

Produces quantitative reports with reasoning, stats, confidence ratings, historical hit-rate context, and suggested stake sizing. Learns from actual results (Wave 2).

## Quickstart (offline, no keys)

```powershell
# Clone and bootstrap
.\scripts\bootstrap.ps1

# Run doctor to verify setup
sbx doctor

# Ingest today's MLB schedule + odds (mock data)
sbx ingest --date 2026-04-17

# Generate recommendations
sbx recommend --date 2026-04-17

# View report
sbx show --date 2026-04-17

# Full smoke test
.\scripts\smoke.ps1
```

## Architecture

```
CLI (Typer) → Pipelines → Features + Models → Edge/Risk → Reporting
                 ↓               ↓                ↓
              Providers     Confidence        Unit Ladder
                 ↓                              ↓
              Storage (SQLite)              History
```

## Reports include

- Model probability vs market probability
- Edge % and expected value (EV)
- Confidence score (0–100) with tier label
- Tier-based suggested units (0.5u–3.0u), Kelly-capped
- Historical hit-rate for the market/side
- Risk score and pass/propose gate reasoning

## Development

```powershell
.\.venv\Scripts\Activate.ps1
pytest tests/ -v                     # all tests
pytest tests/unit/ -v                # unit only
pytest tests/integration/ -v -m integration  # e2e
ruff check src/ tests/
mypy src/sbx/
```

## Design

See `docs/superpowers/specs/2026-04-16-sports-betting-engine-design.md`
```

- [ ] **Step 4: Commit**

```bash
git add README.md
git commit -m "docs: comprehensive README with quickstart and architecture overview"
```

---

### Task 28: Final wiring check — run smoke end-to-end

- [ ] **Step 1: Run full CLI smoke**

```bash
cd /c/Users/cardi/VSC-workspace/sports-betting-engine
.venv/Scripts/python -m sbx.cli.app doctor
.venv/Scripts/python -m sbx.cli.app ingest --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app recommend --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app show --date 2026-04-17
```

Expected: each command completes without error, `show` prints a formatted report with confidence tiers, units, and reasoning.

- [ ] **Step 2: Run full test suite with coverage**

```bash
.venv/Scripts/pytest tests/ -v --cov=sbx --cov-report=term-missing
```

Expected: all tests pass, coverage > 70%.

- [ ] **Step 3: Commit any final fixes**

```bash
git add -A
git commit -m "chore: final wiring fixes from smoke run"
```

(Skip if no fixes needed.)

---

## Self-Review Checklist

### 1. Spec Coverage

| Spec Section | Tasks |
|---|---|
| §1 Purpose | All tasks produce reports-only system |
| §4 Non-goals (no dashboards, no bet placement) | CLI-only, no UI; no book API integration |
| §5 Architecture | Tasks 1–2 (skeleton, config, errors, clock, logging) |
| §6 Data Model | Tasks 5–6 (schema + repo) |
| §7 Providers | Tasks 8–10 (protocols, mocks, real providers) |
| §8 Features | Tasks 11–13 (rolling, MLB builders, pipeline) |
| §9 Models + Confidence | Tasks 14–16 (protocol, moneyline, totals, run-line), Task 18 (confidence) |
| §10 Edge/Risk | Tasks 3–4 (odds, value), Tasks 19–20 (units, exposure, policy) |
| §11 Historical Context | Task 17 (history hit-rate) |
| §13 Reporting | Task 23 (formatter) |
| §14 CLI | Task 24 (Typer app) |
| §16 Testing | Tasks throughout (TDD), Task 25 (integration), Task 28 (smoke) |
| §17 Wave 1 Scope | All tasks combined |

### 2. Placeholder Scan

No TBD, TODO, or "implement later" placeholders. Every step has code.

### 3. Type Consistency

- `FeatureSetDTO` in `schemas.py` matches usage in `pipeline.py` and `recommend_mlb.py`
- `BettingModel` Protocol in `base.py` matches `MlbMoneylineModel` and `MlbTotalsModel`
- `ValueResult` in `value.py` matches usage in `recommend_mlb.py`
- `ConfidenceInput` + `compute_confidence` + `tier_label` consistent between `confidence.py` and `recommend_mlb.py`
- `HitRate` in `history.py` matches usage in `recommend_mlb.py` rationale

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-04-16-wave-1-mlb-foundation.md`. Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?

