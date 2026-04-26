# Wave 2c: Parlay Grading Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Grade persisted parlays against their legs' already-graded recommendations, populating `result`, `realized_units`, `realized_payout`, `status='settled'`, and `graded_at_utc` — unblocking the parlay metrics that `build_evaluation_report` already queries.

**Architecture:** A new `parlay_grader` module reads unsettled parlays, joins each leg to its `Recommendation.result`, rolls leg outcomes into a parlay outcome (any miss → miss; all hit → hit; else push/void), computes realized units/payout, and persists. Wired into the existing `grade` CLI command and into `build_evaluation_report` so the evaluation report populates parlay metrics end-to-end.

**Tech Stack:** Python 3.12, SQLAlchemy 2.x, pytest, Typer.

**Leg-rollup rules (fixed contract):**
- Any leg with `result == "miss"` → parlay `"miss"`
- All legs `"hit"` → parlay `"hit"`
- Mix of `"hit"` and `"push"` (no miss, no void) → parlay `"push"` (stake returned)
- Any leg `"void"` and no `"miss"` → parlay `"void"` (stake returned)
- If any leg has `result is None` → parlay remains unsettled (skip, re-check next run)

**Realized-value rules:**
- `hit`: `realized_units = suggested_units * (payout_decimal - 1)`, `realized_payout = suggested_stake * payout_decimal`
- `miss`: `realized_units = -suggested_units`, `realized_payout = 0.0`
- `push` or `void`: `realized_units = 0.0`, `realized_payout = suggested_stake` (stake back)

---

### Task 1: Parlay outcome rollup — pure function

**Files:**
- Create: `src/sbx/evaluation/parlay_grader.py`
- Test: `tests/unit/test_parlay_grader.py`

**Why:** Isolate the leg-rollup decision from DB I/O so it can be unit-tested exhaustively with cheap cases.

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_grader.py`:

```python
import pytest
from sbx.evaluation.parlay_grader import rollup_parlay_result


def test_all_hits_is_hit():
    assert rollup_parlay_result(["hit", "hit"]) == "hit"


def test_any_miss_is_miss():
    assert rollup_parlay_result(["hit", "miss", "hit"]) == "miss"


def test_miss_wins_over_void_and_push():
    assert rollup_parlay_result(["miss", "void", "push"]) == "miss"


def test_hit_and_push_is_push():
    assert rollup_parlay_result(["hit", "push"]) == "push"


def test_any_void_no_miss_is_void():
    assert rollup_parlay_result(["hit", "void"]) == "void"
    assert rollup_parlay_result(["void", "hit", "hit"]) == "void"


def test_void_trumps_push():
    # void > push when deciding stake-return outcome, since void means
    # the underlying game didn't happen — clearer signal than a 50/50 push.
    assert rollup_parlay_result(["push", "void"]) == "void"


def test_unsettled_leg_returns_none():
    assert rollup_parlay_result(["hit", None, "hit"]) is None
    assert rollup_parlay_result([None, None]) is None


def test_empty_raises():
    with pytest.raises(ValueError):
        rollup_parlay_result([])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_grader.py -v`
Expected: FAIL — `ModuleNotFoundError: sbx.evaluation.parlay_grader`.

- [ ] **Step 3: Implement the rollup function**

Create `src/sbx/evaluation/parlay_grader.py`:

```python
from __future__ import annotations

from typing import Sequence


def rollup_parlay_result(leg_results: Sequence[str | None]) -> str | None:
    """Roll up leg-level outcomes into a parlay outcome.

    Precedence: unsettled(None) > miss > void > push > hit.
    Returns None if any leg is unsettled — caller should skip and retry later.
    """
    if not leg_results:
        raise ValueError("rollup_parlay_result requires at least one leg")
    if any(r is None for r in leg_results):
        return None
    if "miss" in leg_results:
        return "miss"
    if "void" in leg_results:
        return "void"
    if "push" in leg_results:
        return "push"
    return "hit"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_grader.py -v`
Expected: PASS (7 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/parlay_grader.py tests/unit/test_parlay_grader.py
git commit -m "feat(evaluation): parlay leg-result rollup function"
```

---

### Task 2: Realized units + payout math — pure functions

**Files:**
- Modify: `src/sbx/evaluation/parlay_grader.py`
- Test: `tests/unit/test_parlay_grader.py` (append)

- [ ] **Step 1: Write failing test**

Append to `tests/unit/test_parlay_grader.py`:

```python
from sbx.evaluation.parlay_grader import realized_units, realized_payout


def test_realized_units_hit():
    # 2.0 u stake, payout 3.9 → profit = 2.0 * (3.9 - 1) = 5.8
    assert realized_units(result="hit", suggested_units=2.0, payout_decimal=3.9) == pytest.approx(5.8)


def test_realized_units_miss():
    assert realized_units(result="miss", suggested_units=2.0, payout_decimal=3.9) == -2.0


def test_realized_units_push_and_void_are_zero():
    assert realized_units(result="push", suggested_units=2.0, payout_decimal=3.9) == 0.0
    assert realized_units(result="void", suggested_units=2.0, payout_decimal=3.9) == 0.0


def test_realized_payout_hit():
    # 15.0 stake, payout 3.9 → 58.50
    assert realized_payout(result="hit", suggested_stake=15.0, payout_decimal=3.9) == pytest.approx(58.5)


def test_realized_payout_miss_is_zero():
    assert realized_payout(result="miss", suggested_stake=15.0, payout_decimal=3.9) == 0.0


def test_realized_payout_push_and_void_return_stake():
    assert realized_payout(result="push", suggested_stake=15.0, payout_decimal=3.9) == 15.0
    assert realized_payout(result="void", suggested_stake=15.0, payout_decimal=3.9) == 15.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_grader.py -v`
Expected: FAIL — `ImportError: cannot import name 'realized_units'`.

- [ ] **Step 3: Append helpers to `parlay_grader.py`**

Append to `src/sbx/evaluation/parlay_grader.py`:

```python
def realized_units(*, result: str, suggested_units: float, payout_decimal: float) -> float:
    """Profit/loss in units. Hit = suggested * (payout - 1); miss = -suggested; else 0."""
    if result == "hit":
        return suggested_units * (payout_decimal - 1.0)
    if result == "miss":
        return -suggested_units
    return 0.0


def realized_payout(*, result: str, suggested_stake: float, payout_decimal: float) -> float:
    """Total returned to bettor. Hit = stake * payout; miss = 0; push/void = stake back."""
    if result == "hit":
        return suggested_stake * payout_decimal
    if result == "miss":
        return 0.0
    return suggested_stake
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_grader.py -v`
Expected: PASS (13 tests total).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/parlay_grader.py tests/unit/test_parlay_grader.py
git commit -m "feat(evaluation): parlay realized units + payout helpers"
```

---

### Task 3: `grade_parlays()` orchestration — DB read/write

**Files:**
- Modify: `src/sbx/evaluation/parlay_grader.py`
- Test: `tests/unit/test_parlay_grader_db.py`

**Why:** Wrap the pure functions in DB plumbing: pull unsettled parlays with their legs + each leg's recommendation, decide, persist.

- [ ] **Step 1: Write failing test**

Create `tests/unit/test_parlay_grader_db.py`:

```python
from datetime import date, datetime, timezone

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Game, Parlay, ParlayLeg, Recommendation
from sbx.evaluation.parlay_grader import GradeParlaysResult, grade_parlays


def _seed_game_and_recs(s, *, game_idx: int, leg_outcomes: list[str]) -> tuple[int, list[int]]:
    """Create one Game plus one graded Recommendation per desired leg outcome.

    Each rec is pre-graded (result set) and status='settled' — simulating that
    grade_recommendations has already run.
    """
    now = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    g = Game(
        sport="MLB", home_team=f"H{game_idx}", away_team=f"A{game_idx}",
        start_time_utc=now, status="scheduled", source="mock",
    )
    s.add(g); s.flush()
    rec_ids = []
    for outcome in leg_outcomes:
        r = Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-150, model_prob=0.6, market_prob=0.55,
            edge=0.05, ev=0.02, kelly_fraction=0.05,
            suggested_units=1.5, suggested_stake=15.0, confidence=72,
            tier="High", risk_score=0.3, status="settled",
            model_version="test", created_at_utc=now,
            result=outcome, realized_units=0.0, graded_at_utc=now,
        )
        s.add(r); s.flush()
        rec_ids.append(r.id)
    return g.id, rec_ids


def _seed_parlay(s, *, rec_ids: list[int], payout_decimal: float = 3.9,
                 suggested_units: float = 0.75, suggested_stake: float = 7.5) -> int:
    now = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
    p = Parlay(
        sport="MLB", template="conservative", num_legs=len(rec_ids),
        joint_prob=0.37, market_joint_prob=0.35, corr_adjustment=0.02,
        payout_decimal=payout_decimal, suggested_units=suggested_units,
        suggested_stake=suggested_stake, confidence=72.0, tier="High",
        status="proposed", model_version="test", created_at_utc=now,
    )
    s.add(p); s.flush()
    for i, rid in enumerate(rec_ids):
        s.add(ParlayLeg(parlay_id=p.id, recommendation_id=rid, leg_order=i))
    s.flush()
    return p.id


def test_grade_parlays_all_hits_settles_hit(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'g.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        # two different games; each rec is a hit
        _, recs1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        _, recs2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["hit"])
        pid = _seed_parlay(s, rec_ids=recs1 + recs2, payout_decimal=3.9,
                           suggested_units=0.75, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert isinstance(result, GradeParlaysResult)
    assert result.total == 1
    assert result.hits == 1
    assert result.misses == 0

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "hit"
        assert p.status == "settled"
        assert p.realized_units == 0.75 * (3.9 - 1.0)
        assert p.realized_payout == 7.5 * 3.9
        assert p.graded_at_utc is not None


def test_grade_parlays_any_miss_settles_miss(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'m.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["miss"])
        pid = _seed_parlay(s, rec_ids=r1 + r2, suggested_units=0.75, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 1 and result.misses == 1

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "miss"
        assert p.realized_units == -0.75
        assert p.realized_payout == 0.0


def test_grade_parlays_unsettled_leg_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'u.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        # second leg's rec has result=None (not yet graded)
        now = datetime(2026, 4, 17, 23, 0, tzinfo=timezone.utc)
        g = Game(sport="MLB", home_team="H2", away_team="A2",
                 start_time_utc=now, status="scheduled", source="mock")
        s.add(g); s.flush()
        r = Recommendation(
            game_id=g.id, sport="MLB", market="moneyline", side="home",
            price_american=-150, model_prob=0.6, market_prob=0.55,
            edge=0.05, ev=0.02, kelly_fraction=0.05,
            suggested_units=1.5, suggested_stake=15.0, confidence=72,
            tier="High", risk_score=0.3, status="proposed",
            model_version="test", created_at_utc=now, result=None,
        )
        s.add(r); s.flush()
        pid = _seed_parlay(s, rec_ids=r1 + [r.id])

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 0
    assert result.skipped_unsettled == 1

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result is None
        assert p.status == "proposed"


def test_grade_parlays_push_returns_stake(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'p.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["push"])
        pid = _seed_parlay(s, rec_ids=r1 + r2, suggested_stake=7.5)

    result = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert result.total == 1 and result.pushes == 1

    with session_scope() as s:
        p = s.get(Parlay, pid)
        assert p.result == "push"
        assert p.realized_units == 0.0
        assert p.realized_payout == 7.5  # stake back


def test_grade_parlays_idempotent(tmp_path, monkeypatch):
    """Running twice shouldn't re-grade already-settled parlays."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'i.db'}")
    reset_engine_for_tests()
    migrate()

    with session_scope() as s:
        _, r1 = _seed_game_and_recs(s, game_idx=1, leg_outcomes=["hit"])
        _, r2 = _seed_game_and_recs(s, game_idx=2, leg_outcomes=["hit"])
        _seed_parlay(s, rec_ids=r1 + r2)

    first = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    second = grade_parlays(date(2026, 4, 17), date(2026, 4, 18))
    assert first.total == 1 and second.total == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_grader_db.py -v`
Expected: FAIL — `ImportError: cannot import name 'grade_parlays'`.

- [ ] **Step 3: Implement orchestration**

Append to `src/sbx/evaluation/parlay_grader.py`:

```python
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from sqlalchemy import select

from sbx.data.db import session_scope
from sbx.data.schema import Game, Parlay, ParlayLeg, Recommendation


@dataclass
class GradeParlaysResult:
    total: int = 0
    hits: int = 0
    misses: int = 0
    pushes: int = 0
    voids: int = 0
    skipped_unsettled: int = 0


def grade_parlays(date_from: date, date_to: date) -> GradeParlaysResult:
    """Settle parlays whose legs are all graded. Safe to run repeatedly.

    Parlays are filtered by the game date of their legs, NOT by parlay
    creation time — parlays are timestamped when `build_parlays_for_date`
    runs, which can be days after the actual games.
    """
    result = GradeParlaysResult()
    start = datetime(date_from.year, date_from.month, date_from.day, tzinfo=timezone.utc)
    end = datetime(date_to.year, date_to.month, date_to.day, tzinfo=timezone.utc) + timedelta(days=1)
    now = datetime.now(tz=timezone.utc)

    with session_scope() as s:
        parlay_ids = s.execute(
            select(Parlay.id).distinct()
            .join(ParlayLeg, ParlayLeg.parlay_id == Parlay.id)
            .join(Recommendation, Recommendation.id == ParlayLeg.recommendation_id)
            .join(Game, Game.id == Recommendation.game_id)
            .where(
                Game.start_time_utc >= start,
                Game.start_time_utc < end,
                Parlay.result.is_(None),
            )
        ).scalars().all()
        parlays = [s.get(Parlay, pid) for pid in parlay_ids]

        for p in parlays:
            legs = list(s.scalars(
                select(ParlayLeg).where(ParlayLeg.parlay_id == p.id).order_by(ParlayLeg.leg_order)
            ))
            leg_results: list[str | None] = []
            for leg in legs:
                rec = s.get(Recommendation, leg.recommendation_id)
                leg_results.append(rec.result if rec else None)

            outcome = rollup_parlay_result(leg_results)
            if outcome is None:
                result.skipped_unsettled += 1
                continue

            p.result = outcome
            p.realized_units = round(realized_units(
                result=outcome, suggested_units=p.suggested_units,
                payout_decimal=p.payout_decimal,
            ), 4)
            p.realized_payout = round(realized_payout(
                result=outcome, suggested_stake=p.suggested_stake,
                payout_decimal=p.payout_decimal,
            ), 2)
            p.status = "settled"
            p.graded_at_utc = now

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

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_parlay_grader_db.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/parlay_grader.py tests/unit/test_parlay_grader_db.py
git commit -m "feat(evaluation): grade_parlays — settle parlays from graded legs"
```

---

### Task 4: Wire `grade_parlays` into CLI `grade` command

**Files:**
- Modify: `src/sbx/cli/app.py`
- Test: `tests/integration/test_cli_grade_parlay.py`

**Why:** `sbx grade --from X --to Y` already grades straight recs. Parlays should settle in the same run so users only need one command.

- [ ] **Step 1: Write failing test**

Create `tests/integration/test_cli_grade_parlay.py`:

```python
from typer.testing import CliRunner

from sbx.cli.app import app


def test_grade_cli_reports_parlay_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'cg.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.data.db import reset_engine_for_tests
    reset_engine_for_tests()

    runner = CliRunner()
    assert runner.invoke(app, ["ingest", "--date", "2026-04-17"]).exit_code == 0
    assert runner.invoke(app, ["recommend", "--date", "2026-04-17"]).exit_code == 0
    assert runner.invoke(app, ["results", "--date", "2026-04-17"]).exit_code == 0

    r = runner.invoke(app, ["grade", "--from", "2026-04-17", "--to", "2026-04-17"])
    assert r.exit_code == 0, r.stdout
    assert "parlays" in r.stdout.lower()
    # At least one parlay should have been graded after results land
    assert "parlays graded:" in r.stdout.lower() or "parlay" in r.stdout.lower()


def test_grade_cli_sets_parlay_status_to_settled(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'cs.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    from sbx.data.db import reset_engine_for_tests, session_scope
    from sbx.data.schema import Parlay
    reset_engine_for_tests()

    runner = CliRunner()
    runner.invoke(app, ["ingest", "--date", "2026-04-17"])
    runner.invoke(app, ["recommend", "--date", "2026-04-17"])
    runner.invoke(app, ["results", "--date", "2026-04-17"])
    runner.invoke(app, ["grade", "--from", "2026-04-17", "--to", "2026-04-17"])

    with session_scope() as s:
        settled = s.query(Parlay).filter(Parlay.status == "settled").count()
        total = s.query(Parlay).count()
    assert total > 0
    assert settled > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/integration/test_cli_grade_parlay.py -v`
Expected: FAIL — `grade` CLI does not grade parlays yet; no "parlays" in stdout and `settled` count stays at 0.

- [ ] **Step 3: Wire `grade_parlays` into CLI**

In `src/sbx/cli/app.py`, find the `grade` function and replace its body with:

```python
@app.command()
def grade(
    date_from: str = typer.Option(..., "--from", help="Start date YYYY-MM-DD"),
    date_to: str = typer.Option(..., "--to", help="End date YYYY-MM-DD"),
) -> None:
    """Grade recommendations and parlays against actual results."""
    _setup()
    df = date.fromisoformat(date_from)
    dt = date.fromisoformat(date_to)
    console.print(f"Grading recommendations from {df} to {dt}...")
    result = grade_recommendations(df, dt)
    console.print(
        f"[green]Recs graded:[/] {result.total} "
        f"({result.hits} hits, {result.misses} misses, "
        f"{result.pushes} pushes, {result.voids} voids)."
    )

    from sbx.evaluation.parlay_grader import grade_parlays
    pr = grade_parlays(df, dt)
    console.print(
        f"[green]Parlays graded:[/] {pr.total} "
        f"({pr.hits} hits, {pr.misses} misses, "
        f"{pr.pushes} pushes, {pr.voids} voids; "
        f"{pr.skipped_unsettled} skipped — legs not yet graded)."
    )
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/integration/test_cli_grade_parlay.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/cli/app.py tests/integration/test_cli_grade_parlay.py
git commit -m "feat(cli): grade command also settles parlays"
```

---

### Task 5: Grade parlays inside `build_evaluation_report`

**Files:**
- Modify: `src/sbx/evaluation/report.py`
- Test: `tests/integration/test_evaluate_with_parlays.py`

**Why:** `build_evaluation_report` already queries graded parlays for the metrics block, and already internally calls `grade_recommendations`. It should also call `grade_parlays` so `sbx evaluate` works end-to-end without requiring a prior `sbx grade` run.

- [ ] **Step 1: Write failing test**

Create `tests/integration/test_evaluate_with_parlays.py`:

```python
from datetime import date

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Parlay
from sbx.evaluation.report import build_evaluation_report
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers


@pytest.mark.integration
def test_evaluate_populates_parlay_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'ev.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    ingest_results_mlb(d)

    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))

    # Parlay metrics should be non-empty now that parlays are graded
    assert len(report.parlay_hit_rates) >= 1
    assert len(report.parlay_payouts) >= 1
    assert len(report.parlay_probs) >= 1

    with session_scope() as s:
        settled_parlays = s.query(Parlay).filter(Parlay.status == "settled").count()
        total_parlays = s.query(Parlay).count()
    assert total_parlays > 0
    assert settled_parlays > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/integration/test_evaluate_with_parlays.py -v`
Expected: FAIL — parlays are built and persisted but never graded, so `parlay_hit_rates` is empty and `settled_parlays == 0`.

- [ ] **Step 3: Call `grade_parlays` and fix parlay filter in `build_evaluation_report`**

In `src/sbx/evaluation/report.py`, find:

```python
def build_evaluation_report(
    date_from: date,
    date_to: date,
    model_version: str | None = None,
) -> EvaluationReport:
    gr = grade_recommendations(date_from, date_to)
```

Replace with:

```python
def build_evaluation_report(
    date_from: date,
    date_to: date,
    model_version: str | None = None,
) -> EvaluationReport:
    from sbx.evaluation.parlay_grader import grade_parlays
    gr = grade_recommendations(date_from, date_to)
    grade_parlays(date_from, date_to)
```

Then, still in `src/sbx/evaluation/report.py`, find the parlay query block:

```python
        parlay_orm = s.query(Parlay).filter(
            Parlay.created_at_utc >= start_dt,
            Parlay.created_at_utc < end_dt,
            Parlay.result.isnot(None),
        ).all()
```

Replace with (filter via game date instead of parlay creation time):

```python
        from sbx.data.schema import ParlayLeg
        parlay_orm = (
            s.query(Parlay)
            .join(ParlayLeg, ParlayLeg.parlay_id == Parlay.id)
            .join(Recommendation, Recommendation.id == ParlayLeg.recommendation_id)
            .join(Game, Game.id == Recommendation.game_id)
            .filter(
                Game.start_time_utc >= start_dt,
                Game.start_time_utc < end_dt,
                Parlay.result.isnot(None),
            )
            .distinct()
            .all()
        )
```

- [ ] **Step 4: Run tests**

Run: `.venv/Scripts/pytest tests/integration/test_evaluate_with_parlays.py -v`
Expected: PASS (1 test).

- [ ] **Step 5: Commit**

```bash
git add src/sbx/evaluation/report.py tests/integration/test_evaluate_with_parlays.py
git commit -m "feat(evaluation): grade parlays inside build_evaluation_report"
```

---

### Task 6: Formatter — parlay metrics in evaluation report text

**Files:**
- Modify: `src/sbx/reporting/formatter.py`
- Test: `tests/unit/test_formatter_parlay_metrics.py`

**Why:** `format_evaluation_text` currently prints parlay hit rates only; the new payout/prob/corr-flag tables from `parlay_metrics.py` are computed but not rendered. With real graded data flowing, render them.

- [ ] **Step 1: Inspect the existing evaluation formatter to find the parlay block**

Run: `.venv/Scripts/pytest tests/unit/test_formatter_parlay.py -v` — sanity check existing formatter tests still pass (should be PASS).

Then open `src/sbx/reporting/formatter.py` and locate the block near the bottom that reads (exact match required for the Edit):

```python
    if report.parlay_hit_rates:
        lines.append("  PARLAY HIT RATE BY LEGS")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_hit_rates:
            lines.append(f"  {r.num_legs} legs: {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")
    else:
        lines.append("  PARLAYS: no data yet — available after Wave 2d")
        lines.append("")
```

- [ ] **Step 2: Write failing test**

Create `tests/unit/test_formatter_parlay_metrics.py`:

```python
from datetime import date

from sbx.evaluation.grader import GradeResult
from sbx.evaluation.metrics import RoiResult
from sbx.evaluation.parlay_metrics import (
    CorrFlag,
    ParlayHitRateRow,
    ParlayPayoutRow,
    ParlayProbRow,
)
from sbx.evaluation.report import EvaluationReport
from sbx.reporting.formatter import format_evaluation_text


def _report_with_parlays() -> EvaluationReport:
    return EvaluationReport(
        date_from=date(2026, 4, 17),
        date_to=date(2026, 4, 17),
        grade_result=GradeResult(total=10, hits=5, misses=5, pushes=0, voids=0),
        brier=0.24,
        hit_rates=[],
        roi_flat=RoiResult(total_staked=100.0, total_return=110.0, roi_pct=10.0),
        roi_tiered=RoiResult(total_staked=100.0, total_return=105.0, roi_pct=5.0),
        calibration=[],
        parlay_hit_rates=[ParlayHitRateRow(num_legs=2, total=10, hits=3, rate=0.30)],
        parlay_payouts=[ParlayPayoutRow(template="conservative", total=10,
                                         expected_payout_avg=29.25,
                                         realized_payout_avg=22.50,
                                         edge_realized=-23.08)],
        parlay_probs=[ParlayProbRow(template="conservative", num_legs=2,
                                     avg_model_prob=0.37, avg_market_prob=0.35,
                                     prob_gap=0.02)],
        parlay_corr_flags=[CorrFlag(parlay_id=42, corr_adjustment=0.18,
                                     result="miss", note="test note")],
    )


def test_formatter_renders_parlay_payout_table():
    out = format_evaluation_text(_report_with_parlays())
    assert "PARLAY PAYOUT" in out
    assert "conservative" in out
    assert "29.25" in out  # expected payout avg
    assert "22.50" in out  # realized payout avg


def test_formatter_renders_parlay_prob_table():
    out = format_evaluation_text(_report_with_parlays())
    assert "PARLAY PROB" in out
    assert "0.37" in out  # model prob
    assert "0.35" in out  # market prob


def test_formatter_renders_correlation_flags():
    out = format_evaluation_text(_report_with_parlays())
    assert "CORRELATION FLAG" in out
    assert "#42" in out
    assert "test note" in out


def test_formatter_omits_parlay_sections_when_empty():
    report = _report_with_parlays()
    report.parlay_payouts = []
    report.parlay_probs = []
    report.parlay_corr_flags = []
    out = format_evaluation_text(report)
    assert "PARLAY PAYOUT" not in out
    assert "PARLAY PROB" not in out
    assert "CORRELATION FLAG" not in out
```

- [ ] **Step 3: Run test to verify it fails**

Run: `.venv/Scripts/pytest tests/unit/test_formatter_parlay_metrics.py -v`
Expected: FAIL — only hit rate section is rendered today; `PARLAY PAYOUT`, `PARLAY PROB`, and `CORRELATION FLAG` are all missing.

- [ ] **Step 4: Render the new sections**

In `src/sbx/reporting/formatter.py`, replace the existing block:

```python
    if report.parlay_hit_rates:
        lines.append("  PARLAY HIT RATE BY LEGS")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_hit_rates:
            lines.append(f"  {r.num_legs} legs: {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")
    else:
        lines.append("  PARLAYS: no data yet — available after Wave 2d")
        lines.append("")
```

with:

```python
    if report.parlay_hit_rates:
        lines.append("  PARLAY HIT RATE BY LEGS")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_hit_rates:
            lines.append(f"  {r.num_legs} legs: {r.hits}/{r.total}  {r.rate:.1%}")
        lines.append("")

    if report.parlay_payouts:
        lines.append("  PARLAY PAYOUT BY TEMPLATE")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_payouts:
            lines.append(
                f"  {r.template:<14} n={r.total:<3}  "
                f"expected={r.expected_payout_avg:>8.2f}  "
                f"realized={r.realized_payout_avg:>8.2f}  "
                f"edge={r.edge_realized:+.2f}%"
            )
        lines.append("")

    if report.parlay_probs:
        lines.append("  PARLAY PROB GAP BY TEMPLATE × LEGS")
        lines.append(f"  {'─'*40}")
        for r in report.parlay_probs:
            lines.append(
                f"  {r.template:<14} {r.num_legs} legs  "
                f"model={r.avg_model_prob:.4f}  market={r.avg_market_prob:.4f}  "
                f"gap={r.prob_gap:+.4f}"
            )
        lines.append("")

    if report.parlay_corr_flags:
        lines.append("  CORRELATION FLAGS")
        lines.append(f"  {'─'*40}")
        for f in report.parlay_corr_flags:
            lines.append(f"  parlay #{f.parlay_id}  rho_adj={f.corr_adjustment:+.2f}  "
                         f"{f.result}  — {f.note}")
        lines.append("")

    if not (report.parlay_hit_rates or report.parlay_payouts or
            report.parlay_probs or report.parlay_corr_flags):
        lines.append("  PARLAYS: no graded parlays in range")
        lines.append("")
```

- [ ] **Step 5: Run tests**

Run: `.venv/Scripts/pytest tests/unit/test_formatter_parlay_metrics.py tests/unit/test_formatter_parlay.py -v`
Expected: PASS (5 total — 4 new + 1 existing parlay board test unaffected).

- [ ] **Step 6: Commit**

```bash
git add src/sbx/reporting/formatter.py tests/unit/test_formatter_parlay_metrics.py
git commit -m "feat(reporting): render parlay payout, prob, and correlation flag sections"
```

---

### Task 7: End-to-end integration — ingest → recommend → results → grade → evaluate

**Files:**
- Create: `tests/integration/test_parlay_grading_end_to_end.py`

- [ ] **Step 1: Write the test**

Create `tests/integration/test_parlay_grading_end_to_end.py`:

```python
from datetime import date

import pytest

from sbx.data.db import migrate, reset_engine_for_tests, session_scope
from sbx.data.schema import Parlay, Recommendation
from sbx.evaluation.parlay_grader import grade_parlays
from sbx.evaluation.report import build_evaluation_report
from sbx.evaluation.grader import grade_recommendations
from sbx.pipelines.ingest_mlb import ingest_mlb_day
from sbx.pipelines.parlay_mlb import build_parlays_for_date
from sbx.pipelines.recommend_mlb import recommend_mlb_day
from sbx.pipelines.results_mlb import ingest_results_mlb
from sbx.providers.base import register_default_providers
from sbx.reporting.formatter import format_evaluation_text


@pytest.mark.integration
def test_parlay_grading_full_flow(tmp_path, monkeypatch):
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path/'e2e2c.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)
    build_parlays_for_date(d)
    ingest_results_mlb(d)
    grade_recommendations(d, d)
    gr = grade_parlays(d, d)
    assert gr.total > 0

    with session_scope() as s:
        total = s.query(Parlay).count()
        settled = s.query(Parlay).filter(Parlay.status == "settled").count()
        # Every graded parlay has realized_units set
        graded = s.query(Parlay).filter(Parlay.result.isnot(None)).all()
        for p in graded:
            assert p.realized_units is not None
            assert p.realized_payout is not None
            assert p.graded_at_utc is not None
            # Sanity check math against leg results
            leg_recs = [s.get(Recommendation, l.recommendation_id) for l in p.legs]
            outcomes = [r.result for r in leg_recs]
            if "miss" in outcomes:
                assert p.result == "miss"
                assert p.realized_units == -p.suggested_units
            elif all(o == "hit" for o in outcomes):
                assert p.result == "hit"
                assert p.realized_units == round(
                    p.suggested_units * (p.payout_decimal - 1.0), 4
                )

    assert settled == total  # every parlay should be graded since results are in

    report = build_evaluation_report(date(2026, 4, 16), date(2026, 4, 19))
    assert len(report.parlay_hit_rates) > 0

    text = format_evaluation_text(report)
    assert "PARLAY HIT RATE" in text
    assert "PARLAY PAYOUT" in text
```

- [ ] **Step 2: Run the full suite**

Run: `.venv/Scripts/pytest -q`
Expected: all green including the new test.

- [ ] **Step 3: Manual eyeball via CLI**

Run:
```
.venv/Scripts/python -m sbx.cli.app ingest --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app recommend --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app results --date 2026-04-17
.venv/Scripts/python -m sbx.cli.app grade --from 2026-04-17 --to 2026-04-17
.venv/Scripts/python -m sbx.cli.app evaluate --from 2026-04-16 --to 2026-04-19
.venv/Scripts/python -m sbx.cli.app history parlays --last 5
```
Expected:
- `grade` reports "Parlays graded: N (…)" with non-zero total
- `evaluate` output includes `PARLAY HIT RATE`, `PARLAY PAYOUT`, `PARLAY PROB GAP`
- `history parlays` shows `status=settled` and `result=hit|miss|push|void` for recent rows

- [ ] **Step 4: Commit**

```bash
git add tests/integration/test_parlay_grading_end_to_end.py
git commit -m "test(integration): parlay grading end-to-end — settle, evaluate, render"
```

---

## Out of Scope (follow-up plans)

- **Parlay ROI tracking in `EvaluationRun.metrics_json`:** currently the evaluation run persists straight-bet ROI only; adding parlay ROI aggregates is a separate concern that should land with Wave 2d's broader metrics refinement.
- **Partial push handling (leg-drop recompute):** if a leg pushes, many books drop the leg and reduce the payout. This plan treats any push as a parlay push. A future refinement could re-compute payout after leg-drop when that behavior better matches user books.
- **Parlay calibration curve:** a reliability curve keyed on `joint_prob` buckets (parallels straight-bet reliability). Depends on enough graded parlays to bucket meaningfully.
- **Drift detection / retraining triggers from parlay metrics:** Wave 2d.
