# Recommendation Filters: Overconfidence Band + Same-Game Dedup

**Date:** 2026-05-19  
**Status:** Approved  

## Problem

Two sources of bad picks are slipping through the recommendation pipeline:

1. **0.60–0.70 shrunk_prob band is badly overconfident.** The model predicts 64% but actual hit rate is 49% — below break-even on a -110 line. These are almost exclusively runline picks. There is no edge to preserve; the band should be rejected outright.

2. **Same-game correlation compounds losses.** When the model approves both a moneyline and a total (or runline and total) for the same game, both picks are correlated — a blowout beats one and sinks the other, or sinks both. Confirmed 6× across 5 days (LAD/LAA May 16, DET/TOR May 17, PIT/PHI May 17, WSH/NYM May 18, KC/BOS May 18, TB/BAL May 18). The lower-edge pick has no analytical value and poisons parlays.

## Decisions

- **Hard filter** the 0.60–0.70 band (not shrinkage, not stake halving — the hit rate is sub-break-even)
- **Store only the winner** for same-game dedup (not flagging — the loser is noise in the DB)
- **Both fixes ship together** — they live in the same pipeline pass and are independently testable

## Design

### Fix 1: Overconfidence Band Filter (`risk/policy.py`)

Add one condition to `final_gate()`, inside the `use_disciplined` branch, after `disciplined_no_bet_reason` returns `None` (i.e., the pick otherwise passed):

```python
if 0.60 <= shrunk_prob < 0.70:
    return GateResult(approved=False, reason="overconfident_band")
```

- Only applies when `shrunk_prob` is present (disciplined mode) — legacy gate path is untouched
- Boundaries are `[0.60, 0.70)` — hardcoded, no config flag needed; the calibration data is unambiguous
- Runs before the same-game dedup buffer, so the buffer only ever holds picks that already cleared this check

### Fix 2: Same-game Deduplication (`pipelines/recommend_mlb.py`)

Restructure the per-game processing loop in `recommend_mlb_day()`:

**Current behavior:** `s.add(rec)` is called immediately for every rec — both gate-rejected and gate-approved — as each market block finishes.

**New behavior:**
- Gate-rejected recs → `s.add(rec)` immediately (no change; analysis value preserved)
- Gate-approved recs → buffered in `game_approved: list[Recommendation]` instead of added immediately
- After all three market blocks (ML, Total, Runline) finish for a game:
  - If buffer has 0 recs: nothing to do
  - If buffer has 1 rec: `s.add(rec)`, update exposure tracker
  - If buffer has 2+ recs: pick the one with the highest `rec.edge`, add only that one to the session, discard the rest (never stored). Add `"same_game_dedup_winner": True` to the winner's `rationale_json` for traceability.
- Exposure tracker updated only for the winning rec

**Scope:** MLB pipeline only (`recommend_mlb.py`). UFC pipeline is unaffected.

## Data Flow

```
_build_rec() → final_gate()
                  ↓ overconfident_band check [NEW]
                  ↓ approved?
                     no  → s.add(rejected rec) immediately
                     yes → buffer in game_approved [NEW]

after all markets for game:
  game_approved has 1 pick  → s.add(), exposure.add()
  game_approved has 2+ picks → pick max edge, s.add() winner only, discard rest [NEW]
```

## Testing

- Unit test: `final_gate()` rejects `shrunk_prob=0.65` with reason `"overconfident_band"`
- Unit test: `final_gate()` approves `shrunk_prob=0.59` and `shrunk_prob=0.70` (boundary conditions)
- Integration test: two approved picks for same game → only max-edge one stored, result count = 1
- Integration test: two approved picks for same game where one is lower edge → lower-edge pick absent from DB
- Regression: single approved pick per game → stored normally, no change in behavior
