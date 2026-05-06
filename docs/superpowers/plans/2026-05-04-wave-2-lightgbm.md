# Wave 2 — LightGBM with Real Historical Features

**Status:** drafted 2026-05-04. Five phases, each gated on tests + commit.

**Why now:** the current recommend pipeline trains a logistic regression on
300 random points every run, then clamps the output to [0.40, 0.62] to keep
parlays from blowing through the model–market gap gate. The pitching and
lineup feature blocks exist but evaluate to 0 across the board because the
pybaseball provider is a stub returning `[]`. Result: weather + market
features are the only non-zero inputs, and the model has zero learned signal.
Live evaluation is recording outcomes against a coin flip.

**Goal:** replace the synthetic placeholder with a LightGBM ensemble trained
on at least one full MLB season of real features, with walk-forward validation,
isotonic calibration on a held-out window, and a versioned model artifact that
`recommend_mlb.py` loads at runtime.

**Architecture:**

```
                                    ┌─────────────────────────┐
  MLB StatsAPI (free, no key) ─────▶│ MlbStatsApiPlayerStats  │ Phase 1
                                    │ .fetch_recent(team,date)│
                                    └────────────┬────────────┘
                                                 │
                                                 ▼
                                    ┌─────────────────────────┐
  sbx backfill 2024-04 → 2025-10 ──▶│ historical features +   │ Phase 2
                                    │ outcomes in DB          │
                                    └────────────┬────────────┘
                                                 │
                                                 ▼
                              ┌──────────────────────────────────┐
  sbx train --model-version  ─▶│ walk-forward LightGBM training  │ Phase 3
                              │ + isotonic calibration          │ Phase 4
                              │ → models/mlb_*_lgbm_v1.pkl      │
                              └──────────────────┬───────────────┘
                                                 │
                                                 ▼
                              ┌──────────────────────────────────┐
                              │ recommend_mlb.py loads artifact │ Phase 5
                              │ instead of refitting on random  │
                              └──────────────────────────────────┘
```

**Tech stack:** Python 3.14, LightGBM 4.6, scikit-learn 1.8 (isotonic),
SQLAlchemy 2.0 (existing), pytest (existing). No new system deps.

**Scope guardrails:**
- StatsAPI only. Don't reintroduce pybaseball (AppControl-blocked here, and
  matplotlib chain pulls fragile DLLs). MLB StatsAPI gives us pitcher season
  stats, team batting splits, and lineup data without a key.
- Walk-forward only — no random k-fold. Train on 2024, validate early 2025;
  expand to 2024+early-2025 train, validate mid-2025; etc.
- No future leakage: every feature is "as-of game start time" — pitcher's ERA
  *before* the game, lineup wOBA *up to but not including* the game.
- Versioned model registry — `wave2-lgbm-v1`, `v2`, …; `recommend_mlb.py` reads
  the model_version env var or settings field; old artifacts kept on disk.
- Calibration is mandatory before promotion. If reliability curve is worse
  than the placeholder's, ship nothing and iterate on features.
- No new CLI workflow beyond `sbx backfill` and `sbx train`.

---

## Phase 1 — Real `MlbStatsApiPlayerStats` provider

**Files:**
- New: `src/sbx/providers/mlb_stats_player.py` — `MlbStatsApiPlayerStats`
- Modify: `src/sbx/providers/base.py` — register real provider when `SBX_USE_MOCKS=false`
- Test: `tests/unit/test_mlb_stats_player_provider.py`

**Implements:** `PlayerStatsProvider` protocol — `fetch_recent(team_code, as_of) -> list[PlayerStatDTO]`.

**StatsAPI endpoints used:**
- `GET /api/v1/teams?sportId=1&season={year}` — team_code → team_id
- `GET /api/v1/teams/{team_id}/roster?date={as_of}` — roster on that date
- `GET /api/v1/people/{player_id}/stats?stats=season&season={year}&group=pitching` — starter stats season-to-date
- `GET /api/v1/people/{player_id}/stats?stats=season&season={year}&group=hitting` — lineup stats

**As-of correctness:** when `as_of < season_start_of(as_of.year)`, fall back to
`season-1`. When `as_of` is mid-season, request `byDateRange` with
`endDate=as_of - 1 day` so we never include the day's own performance.

**Per-call caching:** roster lookups + season-stat lookups are stable for a
given `(team_id, as_of_date)` — cache on disk (`data/cache/statsapi/`) with
the existing `_http.get_json` TTL machinery, but bump TTL to 7 days for
historical lookups since they don't change.

**Acceptance:** unit test pulls a known historical game (e.g., 2024-09-30 NYY
vs BOS) and asserts the returned `PlayerStatDTO` list contains the actual
starting pitchers' season-to-date ERAs within 0.05 of the StatsAPI value.

- [x] Step 1: write failing unit test using `respx` to mock StatsAPI responses
- [x] Step 2: implement `MlbStatsApiPlayerStats` (~200 LOC)
- [x] Step 3: register in `base.py` when `SBX_USE_MOCKS=false`
- [x] Step 4: integration test — NYY 2024-09-29: SP ERA=2.55, bullpen ERA=3.89, 15 batters
- [x] Step 5: commit 89c9b35

---

## Phase 2 — `sbx backfill` historical command

**Files:**
- New: `src/sbx/pipelines/backfill_mlb.py`
- Modify: `src/sbx/cli/app.py` — add `backfill` command
- Test: `tests/integration/test_backfill_smoke.py` — small date range, asserts row counts

**Behavior:** for each date in `[from, to]`:
1. Ingest schedule (`MlbStatsApiScheduleProvider`)
2. Ingest results (`MlbStatsApiResultsProvider`)  → populates `actual_results.innings_played`
3. For each game, build features via the Phase-1 provider with `as_of=game.start_time_utc.date()`
4. Persist `Feature` row keyed on `game_id`
5. Skip dates already fully backfilled (idempotent)

**Caveats:**
- Odds are *not* historically available from OddsAPI — backfill skips odds
  storage. Training uses fair model probabilities and outcomes only;
  the betting EV layer is a runtime concern.
- 2024 + 2025 = ~4,800 regular-season games. Estimate 3 StatsAPI calls per
  game × 0.5 sec each = ~2 hours runtime if uncached, near-instant on rerun
  thanks to disk cache.
- Run in batches of one week at a time; checkpoint progress so a SIGINT
  doesn't lose state.

**Acceptance:** `sbx backfill --from 2024-04-01 --to 2024-04-07` populates ≥ 100 games with non-zero `home_sp_era` and `away_sp_era`, and stores their actual scores in `actual_results`.

- [x] Step 1: write failing integration test (smoke + idempotency)
- [x] Step 2: implement `backfill_mlb_range(date_from, date_to)` with SIGINT checkpoint
- [x] Step 3: wire `sbx backfill` CLI subcommand
- [x] Step 4: dry-run 2024-04-01 — 14 games, 364 features, 0 errors; SP ERAs real via prior-season fallback
- [x] Step 5: commit

---

## Phase 3 — Walk-forward training script

**Files:**
- New: `src/sbx/train/walk_forward.py` — pure training loop
- New: `src/sbx/cli/train.py` (or extend `app.py`) — CLI entry
- Test: `tests/unit/test_walk_forward_split.py` — no future leakage, expanding window

**Approach:**
1. Pull all `Feature` rows joined to `ActualResult` for the date range.
2. Sort by `game.start_time_utc`.
3. Walk-forward windows: train on first 60% chronologically, validate on next 20%, test on last 20%.
4. Train two LightGBM models:
   - `mlb_moneyline`: binary classifier, target = home win (1 if home_score > away_score)
   - `mlb_totals`: regressor, target = `home_score + away_score`
5. Hyperparameters: start with LightGBM defaults; iterate later. Early-stopping on validation set.

**Acceptance:** the walk-forward split function never includes a game from
the validation window in the training fold (test asserts disjoint
`game_id` sets and `train_end_date < val_start_date`).

- [ ] Step 1: write failing test for `walk_forward_split` (no leakage)
- [ ] Step 2: implement the splitter
- [ ] Step 3: write training loop using LightGBM Python API
- [ ] Step 4: write the artifact saver (`models/<model_version>/{moneyline,totals}.pkl` + `metadata.json`)
- [ ] Step 5: smoke test on a tiny synthetic dataset
- [ ] Step 6: commit

---

## Phase 4 — Calibration + promotion gate

**Files:**
- New: `src/sbx/train/calibrate.py` — isotonic on held-out fold
- Modify: `src/sbx/train/walk_forward.py` — invoke calibrator after training
- New: `src/sbx/train/promotion.py` — Brier + reliability gate
- Test: `tests/unit/test_calibration.py`, `tests/unit/test_promotion_gate.py`

**Promotion gate criteria** (model is rejected unless ALL pass):
1. Brier score on held-out test ≤ 0.245 (random-guess baseline ≈ 0.25)
2. Reliability bins with count ≥ 20 must satisfy
   `|mean_observed - mean_predicted| ≤ 0.10`
3. Predicted-prob distribution is non-degenerate: stdev across all test games ≥ 0.05

**Acceptance:** running `sbx train` on backfilled data produces an artifact
ONLY if all three criteria pass; otherwise it logs which criteria failed
and exits non-zero.

- [ ] Step 1: write failing tests for each gate
- [ ] Step 2: implement isotonic calibrator wrapper around LightGBM probas
- [ ] Step 3: implement promotion gate
- [ ] Step 4: wire into training script
- [ ] Step 5: run full backfill + train; capture metrics
- [ ] Step 6: commit

---

## Phase 5 — Swap LightGBM into `recommend_mlb.py`

**Files:**
- New: `src/sbx/models/registry.py` — load by `model_version`
- Modify: `src/sbx/pipelines/recommend_mlb.py` — load artifact, drop synthetic-fit + clamp
- Modify: `src/sbx/core/config.py` — `model_version: str = "wave2-lgbm-v1"`
- Test: `tests/integration/test_recommend_uses_lgbm_artifact.py`

**Migration safety:**
- Keep `wave1-baseline-v1` recs in the DB; new recs use `wave2-lgbm-v1`.
  `delete_ungraded_recs_for_date` already filters on `model_version`, so the
  cutover doesn't disturb historical records.
- If the artifact is missing on disk, log warning and *don't* fall back to
  synthetic — exit recommend with no picks (better to abstain than ship noise).
- The clamp on `ml_probs` (line 247 of recommend_mlb.py) is removed —
  LightGBM + isotonic calibration is the new constraint.

**Acceptance:** integration test stages a fake LightGBM artifact, runs
`recommend_mlb_day` for a mock date, and asserts the resulting `Rec` rows
have `model_version="wave2-lgbm-v1"` and `model_prob` is non-clamped (some
values outside [0.40, 0.62]).

- [ ] Step 1: write failing integration test
- [ ] Step 2: implement `models/registry.py` loader
- [ ] Step 3: refactor `recommend_mlb.py` to use the registry
- [ ] Step 4: gate on artifact presence; remove clamp
- [ ] Step 5: full e2e smoke — backfill → train → recommend on May 5
- [ ] Step 6: commit

---

## Out of scope (future waves)

- Drift detection / scheduled retrain triggers (Wave 2 follow-up)
- LGBM hyperparameter search (defaults first, sweep later)
- NBA / UFC / Tennis training (separate spec each)
- Feature importance / SHAP analysis (nice to have, not blocker)
- Pinning to a held-out 2025 evaluation slice (the walk-forward already does this implicitly)

## Decision points needing user input later

- Promotion gate thresholds (Brier ≤ 0.245, reliability ≤ 0.10) are guesses;
  may need to relax if the first model fails them.
- Whether to backfill 2023 too (would 50% more training data be worth ~3 hours
  more StatsAPI calls?). Default: no, ship 2024+2025 first, iterate.
