# Recommendation Filters Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add two pipeline filters: reject picks in the 0.60–0.70 shrunk_prob overconfidence band, and keep at most one approved pick per game.

**Architecture:** Fix 1 adds one condition to `final_gate()` in `risk/policy.py`. Fix 2 restructures the per-game loop in `recommend_mlb_day()` to buffer approved recs and persist only the max-edge winner after all markets are evaluated.

**Tech Stack:** Python, SQLAlchemy, pytest

---

## File Map

| File | Change |
|---|---|
| `src/sbx/risk/policy.py` | Add overconfidence band check after existing gate logic |
| `src/sbx/pipelines/recommend_mlb.py` | Restructure per-game loop to buffer + dedup approved recs |
| `tests/unit/test_risk_policy.py` | Add 3 new unit tests for the band filter |
| `tests/unit/test_recommend_multi_market.py` | Add 2 new tests for same-game dedup |

---

## Task 1: Overconfidence Band Filter — Tests

**Files:**
- Modify: `tests/unit/test_risk_policy.py`

- [ ] **Step 1: Add three failing tests**

Append to `tests/unit/test_risk_policy.py`:

```python
def test_final_gate_rejects_overconfident_band_low_boundary():
    """shrunk_prob=0.60 is inside the band — must reject."""
    result = final_gate(
        edge=0.08, ev=0.05, confidence=75, tier="High",
        suggested_units=1.5, risk_score=0.15,
        shrunk_prob=0.60, fair_prob=0.52,
    )
    assert result.approved is False
    assert result.reason == "overconfident_band"


def test_final_gate_rejects_overconfident_band_mid():
    """shrunk_prob=0.65 is inside the band — must reject."""
    result = final_gate(
        edge=0.08, ev=0.05, confidence=75, tier="High",
        suggested_units=1.5, risk_score=0.15,
        shrunk_prob=0.65, fair_prob=0.57,
    )
    assert result.approved is False
    assert result.reason == "overconfident_band"


def test_final_gate_approves_at_band_boundaries():
    """shrunk_prob=0.59 and 0.70 are outside the band — must pass."""
    for prob in (0.59, 0.70):
        result = final_gate(
            edge=0.08, ev=0.05, confidence=75, tier="High",
            suggested_units=1.5, risk_score=0.15,
            shrunk_prob=prob, fair_prob=prob - 0.08,
        )
        assert result.approved is True, f"expected approval at shrunk_prob={prob}"
```

- [ ] **Step 2: Run tests and confirm they fail**

```
cd C:\Users\cardi\VSC-workspace\sports-betting-engine
.venv\Scripts\python.exe -m pytest tests/unit/test_risk_policy.py::test_final_gate_rejects_overconfident_band_low_boundary tests/unit/test_risk_policy.py::test_final_gate_rejects_overconfident_band_mid tests/unit/test_risk_policy.py::test_final_gate_approves_at_band_boundaries -v
```

Expected: 3 FAILs — `test_final_gate_rejects_*` will return `approved=True`, boundary test will either pass or fail.

---

## Task 2: Overconfidence Band Filter — Implementation

**Files:**
- Modify: `src/sbx/risk/policy.py`

- [ ] **Step 1: Add the band check**

In `final_gate()`, find this block (around line 90):

```python
    if reason:
        return GateResult(approved=False, reason=reason)
    if tier == "Pass":
```

Replace with:

```python
    if reason:
        return GateResult(approved=False, reason=reason)
    if shrunk_prob is not None and 0.60 <= shrunk_prob < 0.70:
        return GateResult(approved=False, reason="overconfident_band")
    if tier == "Pass":
```

- [ ] **Step 2: Run the new tests and confirm they pass**

```
.venv\Scripts\python.exe -m pytest tests/unit/test_risk_policy.py -v
```

Expected: all 9 tests PASS (6 existing + 3 new).

- [ ] **Step 3: Commit**

```
git add src/sbx/risk/policy.py tests/unit/test_risk_policy.py
git commit -m "feat: reject picks in 0.60-0.70 overconfidence band"
```

---

## Task 3: Same-Game Dedup — Tests

**Files:**
- Modify: `tests/unit/test_recommend_multi_market.py`

- [ ] **Step 1: Add two failing tests**

Append to `tests/unit/test_recommend_multi_market.py`:

```python
def test_at_most_one_approved_rec_per_game(tmp_path, monkeypatch):
    """No game should have more than one proposed rec."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path / 't.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        proposed = s.query(Recommendation).filter_by(status="proposed").all()
        game_ids = [r.game_id for r in proposed]
        assert len(game_ids) == len(set(game_ids)), (
            f"Multiple proposed recs for same game: {game_ids}"
        )


def test_dedup_keeps_highest_edge_pick(tmp_path, monkeypatch):
    """When two picks from the same game are both approved, the higher-edge one is stored."""
    monkeypatch.setenv("SBX_DB_URL", f"sqlite:///{tmp_path / 't.db'}")
    monkeypatch.setenv("SBX_USE_MOCKS", "1")
    reset_engine_for_tests()
    migrate()
    register_default_providers()

    d = date(2026, 4, 17)
    ingest_mlb_day(d)
    recommend_mlb_day(d)

    with session_scope() as s:
        proposed = s.query(Recommendation).filter_by(status="proposed").all()
        rejected = s.query(Recommendation).filter_by(status="rejected").all()

    # Every proposed rec must have a higher edge than any rejected rec from the same game
    rejected_by_game: dict[int, list] = {}
    for r in rejected:
        rejected_by_game.setdefault(r.game_id, []).append(r.edge)

    for p in proposed:
        competing_edges = rejected_by_game.get(p.game_id, [])
        for competing_edge in competing_edges:
            assert p.edge >= competing_edge, (
                f"game {p.game_id}: proposed edge {p.edge} < rejected edge {competing_edge}"
            )
```

- [ ] **Step 2: Run tests and confirm they fail (or at least that the first is meaningful)**

```
.venv\Scripts\python.exe -m pytest tests/unit/test_recommend_multi_market.py::test_at_most_one_approved_rec_per_game tests/unit/test_recommend_multi_market.py::test_dedup_keeps_highest_edge_pick -v
```

Expected: tests may pass or fail depending on current mock data — note the result before proceeding.

---

## Task 4: Same-Game Dedup — Implementation

**Files:**
- Modify: `src/sbx/pipelines/recommend_mlb.py`

The per-game loop currently has three market blocks (moneyline, total, runline). Each block ends with:

```python
                    if approved:
                        exposure.add(game_key, rec.suggested_units)
                    s.add(rec)
                    if approved: result.approved += 1
                    else: result.rejected += 1
```

- [ ] **Step 1: Add a buffer list before the market blocks**

Find the start of the per-game processing (the `for idx, g in enumerate(games):` loop body, just before the `# Moneyline home/away` comment). Add one line immediately before the moneyline block:

```python
            game_approved: list[Recommendation] = []
```

- [ ] **Step 2: Replace the persist-immediately pattern in all three market blocks**

In all three market blocks (moneyline, total, runline), replace:

```python
                    if approved:
                        exposure.add(game_key, rec.suggested_units)
                    s.add(rec)
                    if approved: result.approved += 1
                    else: result.rejected += 1
```

with:

```python
                    if approved:
                        game_approved.append(rec)
                    else:
                        s.add(rec)
                        result.rejected += 1
```

There are **three** occurrences of the original pattern — one per market block. Replace all three.

- [ ] **Step 3: Add the dedup flush after the runline block**

After the closing of the runline block (after the last `result.rejected += 1` in the runline block), and still inside the `for idx, g in enumerate(games):` loop, add:

```python
            # Persist at most one approved pick per game (highest edge wins)
            if game_approved:
                winner = max(game_approved, key=lambda r: r.edge)
                if len(game_approved) > 1:
                    winner.rationale_json = {
                        **winner.rationale_json,
                        "same_game_dedup_winner": True,
                    }
                s.add(winner)
                exposure.add(game_key, winner.suggested_units)
                result.approved += 1
```

- [ ] **Step 4: Run the new dedup tests**

```
.venv\Scripts\python.exe -m pytest tests/unit/test_recommend_multi_market.py -v
```

Expected: all tests PASS.

- [ ] **Step 5: Run the full unit test suite**

```
.venv\Scripts\python.exe -m pytest tests/unit/ -v
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```
git add src/sbx/pipelines/recommend_mlb.py tests/unit/test_recommend_multi_market.py
git commit -m "feat: deduplicate approved picks to at most one per game (highest edge)"
```

---

## Task 5: Smoke Test Against Real DB

- [ ] **Step 1: Re-run recommendations for May 18 to verify behaviour**

```
cd C:\Users\cardi\VSC-workspace\sports-betting-engine
.venv\Scripts\sbx.exe recommend --date 2026-05-18
```

Expected output: `approved` count should be ≤ number of games (9 on May 18). Previously 8 were approved — the new filters may reduce this.

- [ ] **Step 2: Check no same-game duplicates in DB**

```
.venv\Scripts\python.exe -c "
from sbx.data.db import session_scope
from sbx.data.schema import Recommendation
from sqlalchemy import text

with session_scope() as s:
    rows = s.execute(text('''
        SELECT game_id, count(*) as n
        FROM recommendations
        WHERE status = 'proposed'
        AND date(created_at_utc) = '2026-05-18'
        GROUP BY game_id
        HAVING n > 1
    ''')).all()
    if rows:
        print('DUPLICATES FOUND:', rows)
    else:
        print('OK: no same-game duplicates')
"
```

Expected: `OK: no same-game duplicates`

- [ ] **Step 3: Check no picks in overconfidence band**

```
.venv\Scripts\python.exe -c "
from sbx.data.db import session_scope
from sbx.data.schema import Recommendation
from sqlalchemy import text

with session_scope() as s:
    rows = s.execute(text('''
        SELECT id, market, side, model_prob
        FROM recommendations
        WHERE status = 'proposed'
        AND date(created_at_utc) = '2026-05-18'
        AND model_prob >= 0.60 AND model_prob < 0.70
    ''')).all()
    if rows:
        print('BAND VIOLATIONS:', rows)
    else:
        print('OK: no picks in overconfidence band')
"
```

Expected: `OK: no picks in overconfidence band`

- [ ] **Step 4: Commit smoke test is clean (no code changes needed)**

If both checks pass, no commit needed. If violations are found, debug before proceeding.
