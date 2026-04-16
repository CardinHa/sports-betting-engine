# Sports Betting Research & Recommendation Engine — Design Spec

- **Author:** Cardin Ha (with Claude)
- **Date:** 2026-04-16
- **Status:** Draft for review
- **Scope of this spec:** MLB end-to-end MVP (Phases 1 + 2 combined: foundation + learning loop). NBA and NFL extension are covered at the outline level only; they will get their own spec cycles.
- **Project root:** `C:\Users\cardi\VSC-workspace\sports-betting-engine\` (sibling of `ai-trader`).

---

## 1. Purpose

Build a local, production-style quantitative **decision-support system** that researches upcoming MLB games, produces **reports** of recommended straight bets and parlays with transparent reasoning, and **grades itself** against actual outcomes so it can retrain, recalibrate, and get better over time.

**Reports only.** The system never places bets. Stakes are shown as *hypothetical units* used for ROI/EV tracking.

**Learning is concrete, not vague.** "Learning" means: stored graded outcomes → Brier/log-loss/calibration metrics → walk-forward retraining with future-leakage guards → isotonic recalibration → drift detection → versioned model registry with promotion/rollback.

---

## 2. Non-negotiables

Carried forward from the prompt; these are invariants the design satisfies by construction:

1. MLB depth first, NBA/NFL extensions second and third.
2. Public/free data by default. Paid APIs are optional, pluggable providers only.
3. Fully runnable offline with mock providers — no keys required to generate a complete report → ingest results → evaluate → retrain cycle.
4. No fabricated certainty — PASS is a first-class output; every probability carries uncertainty.
5. CLI-first. No dashboards until the CLI, storage, modeling, evaluation, and retraining loop all work end to end.
6. Robust, interpretable MLB models before higher-complexity models.
7. Simpler working design beats fancier design that half-works.
8. Reports carry **reasoning, stats, and a confidence rating** (including historical hit-rate context for the specific line type).
9. Reports-only posture: `recommendations.status` flows `proposed → settled → void`. There is no "placed" state and no CLI command to mark bets placed.

---

## 3. Success criteria

At end of implementation, from a fresh clone on this machine, with **no API keys set**, the user must be able to:

1. `pip install` the project into a Python 3.11/3.12 venv.
2. `sbx init-db` and have a working SQLite store.
3. `sbx ingest mlb --date <today>` using mock providers.
4. `sbx recommend mlb --date <today> --bankroll 1000` and get a report containing:
   - Straight-bet board with full recommendation contract fields.
   - Parlay board (conservative/balanced/aggressive).
   - Passes board with structured reasons.
   - Confidence breakdown, reasoning with feature contributions, and historical hit-rate context.
5. `sbx results ingest mlb --date <yesterday>` and `sbx evaluate mlb --from … --to …` and see Brier, log-loss, reliability curve, hit rate, ROI, and CLV proxy where available.
6. `sbx retrain mlb --dry-run` and see a candidate model with walk-forward metrics, promoted only if it beats the active model by the configured margin.
7. `sbx learning-summary mlb --last-days 14` and get a rolling digest.

With the Odds API key set, real odds replace mock odds, but every other data source is free and key-less (MLB StatsAPI, pybaseball, Open-Meteo). With `ANTHROPIC_API_KEY` set, LLM prose is added on top of the structured report; without it, the system still works fully.

---

## 4. Non-goals (explicit)

- No GUI / dashboard / web server in this spec. A FastAPI surface and a read-only dashboard are deliberately out of scope until the CLI loop is solid.
- No bet placement, no sportsbook account integration, no "mark as placed."
- No social / news / chat features. The LLM is a report renderer, not an open-ended assistant.
- No paid data source as a hard dependency. None.
- No scraping as the *only* source for any core signal.
- No deep-learning models in v1. LightGBM is the upper end of complexity for Phase 2.

---

## 5. Architecture

### 5.1 Layered architecture

```
CLI ─► orchestration ─► pipelines
                         │
                         ├─ providers (data in, behind Protocols)
                         ├─ storage (SQLite + SQLAlchemy, repository pattern)
                         ├─ features (transforms, leakage-safe, versioned)
                         ├─ models (fit / predict_proba / calibrate / save / load)
                         ├─ edge (odds math, de-vig, EV, Kelly)
                         ├─ risk (staking, exposure caps, no-bet policy)
                         ├─ parlay (correlation-aware builders + filters)
                         ├─ history (deterministic lookups for context panels)
                         ├─ evaluation (grader + metrics + reports)
                         ├─ learning (drift, retrain, recalibrate, triggers)
                         └─ reporting (formatters + optional LLM polish)
```

Every layer is a pure function of its inputs plus storage reads. Side effects happen at the orchestration / CLI edge. Each module has one clear purpose and narrow interfaces — deliberately chosen so units stay small and individually testable.

### 5.2 File tree

```
sports-betting-engine/
├── pyproject.toml                     # build + deps (py3.11/3.12 pinned)
├── requirements.txt                   # flat list generated from pyproject
├── .env.example
├── README.md
├── scripts/
│   ├── setup_venv.ps1                 # Windows PowerShell
│   └── setup_venv.sh                  # bash/WSL
├── data/
│   ├── static/
│   │   ├── mlb_parks.csv              # park_id, name, tz, lat, lon, factors
│   │   ├── mlb_teams.csv              # team mapping + home park
│   │   └── mlb_correlation.yaml       # pairwise parlay leg correlation table
│   └── sbx.sqlite                     # created at init-db
├── logs/
├── models/                            # versioned artifacts (one dir per version)
├── src/sbx/
│   ├── __init__.py
│   ├── config.py
│   ├── logging_setup.py
│   ├── clock.py                       # injectable now() for deterministic tests
│   ├── schemas/
│   │   ├── core.py                    # Game, Team, Player, OddsSnapshot, WeatherSnap
│   │   ├── predictions.py             # Prediction, Recommendation, Parlay, NoBet
│   │   └── evaluation.py              # GameResult, EvaluationRun, CalibrationPoint
│   ├── storage/
│   │   ├── db.py
│   │   ├── models.py                  # ORM tables (matches Section 6)
│   │   ├── migrations.py              # idempotent schema setup
│   │   └── repo.py                    # query/save helpers per entity
│   ├── providers/
│   │   ├── base.py                    # Protocols: Schedules/Odds/Stats/Weather/
│   │   │                              # Results/Injuries
│   │   ├── registry.py                # selects mock vs real via config
│   │   ├── mock/
│   │   │   ├── schedules.py
│   │   │   ├── odds.py
│   │   │   ├── weather.py
│   │   │   ├── stats.py
│   │   │   ├── injuries.py
│   │   │   └── results.py
│   │   └── mlb/
│   │       ├── statsapi.py            # schedule/probables/lineups/results/injuries
│   │       ├── pybaseball_stats.py    # rolling stats, Statcast
│   │       ├── open_meteo.py          # weather (no key)
│   │       └── odds_api.py            # The Odds API (optional key)
│   ├── features/
│   │   ├── base.py                    # FeatureBuilder protocol + FeatureContext
│   │   ├── rolling.py                 # no-leakage rolling utilities
│   │   └── mlb/
│   │       ├── pitching.py
│   │       ├── bullpen.py
│   │       ├── lineup.py
│   │       ├── park_weather.py
│   │       ├── form_travel.py
│   │       └── pipeline.py            # composes feature matrix per market
│   ├── models/
│   │   ├── base.py                    # Model protocol
│   │   ├── calibration.py             # isotonic / Platt wrappers
│   │   ├── ensemble.py                # weighted blend by recent Brier
│   │   ├── registry.py                # load/save, is_active flip, rollback
│   │   └── mlb/
│   │       ├── moneyline_logreg.py    # Phase 1 baseline
│   │       ├── moneyline_lgbm.py      # Phase 2 improved
│   │       ├── totals_poisson.py      # Phase 1 baseline (also yields run-line)
│   │       └── runline.py             # derived from joint run distribution
│   ├── edge/
│   │   ├── odds.py                    # american/decimal/implied conversions
│   │   ├── devig.py                   # proportional + Shin
│   │   └── ev.py                      # edge, EV, Kelly, no-bet thresholds
│   ├── risk/
│   │   ├── staking.py                 # flat + capped-Kelly
│   │   ├── exposure.py                # per-game/sport/market/player/daily caps
│   │   └── policy.py                  # no-bet composition + risk score
│   ├── parlay/
│   │   ├── correlation.py             # pairwise correlation lookup + adjustment
│   │   ├── builder.py                 # conservative/balanced/aggressive/SGP
│   │   └── filter.py                  # fragility and correlation rejection
│   ├── history/
│   │   ├── base.py                    # HistoricalContextProvider protocol
│   │   └── mlb.py                     # "line has hit N of last M" lookups
│   ├── evaluation/
│   │   ├── grader.py                  # rec vs actual per market
│   │   ├── metrics.py                 # Brier, log-loss, reliability, ROI, CLV
│   │   ├── by_tier.py                 # slices by tier/market/model/edge bucket
│   │   └── report.py
│   ├── learning/
│   │   ├── drift.py                   # PSI + rolling Brier
│   │   ├── retrain.py                 # walk-forward with leakage guard
│   │   ├── recalibrate.py             # isotonic refit
│   │   └── triggers.py                # scheduled + threshold
│   ├── reporting/
│   │   ├── formatters.py              # plain-text panels (no LLM)
│   │   └── llm.py                     # optional Anthropic wrapper
│   ├── pipelines/
│   │   ├── ingest_mlb.py
│   │   ├── recommend_mlb.py
│   │   ├── ingest_results_mlb.py
│   │   ├── evaluate.py
│   │   └── retrain_mlb.py
│   └── cli/
│       ├── __main__.py
│       └── commands.py                # Typer app
└── tests/
    ├── unit/                          # per-module unit tests
    ├── integration/                   # end-to-end pipelines with mocks
    └── smoke/                         # minimal "does it start" checks
```

### 5.3 Tech stack

- **Python 3.11 or 3.12** (pinned in `pyproject.toml`; 3.14 is too new for LightGBM/xgboost wheels on Windows).
- **pandas**, **numpy**, **scipy**
- **scikit-learn** (logistic regression, Poisson regression, isotonic calibration)
- **LightGBM** (Phase 2, optional — if install fails, ensemble falls back to logistic-only)
- **pydantic v2** (schemas)
- **SQLAlchemy 2.x** + **SQLite** (storage)
- **Typer** + **rich** (CLI)
- **httpx** (HTTP client with retries/timeouts)
- **anthropic** (optional LLM layer)
- **pytest**, **pytest-cov**, **hypothesis** (property-based tests for odds math)
- **structlog** (structured JSON logs to `logs/`)

---

## 6. Data model (SQLite)

```
teams(id PK, sport, name, abbr, league, division, home_park_id FK)
parks(id PK, name, tz, lat, lon, park_factor_runs, park_factor_hr)
players(id PK, sport, name, primary_position, bats, throws)
games(id PK, sport, game_date, status, home_team_id FK, away_team_id FK,
      park_id FK, scheduled_first_pitch_utc, weather_snapshot_id FK,
      external_ids_json, created_at)
probables(game_id FK, team_id FK, pitcher_id FK, throws, confirmed, as_of)
lineups(game_id FK, team_id FK, player_id FK, batting_order, position,
        bats, confirmed, as_of)
injuries(id PK, player_id FK, status, note, as_of)

weather_snapshots(id PK, game_id FK, captured_at, temp_f, wind_mph,
                  wind_dir_deg, humidity, precip_prob, conditions)

odds_snapshots(id PK, game_id FK, captured_at, book, market, selection,
               odds_american, odds_decimal, line, is_closing,
               UNIQUE(game_id, book, market, selection, captured_at))

predictions(id PK, game_id FK, market, selection, model_name, model_version FK,
            features_version, prob, prob_lower, prob_upper,
            feature_contributions_json, created_at)

recommendations(id PK, prediction_id FK, stake_units, stake_dollars,
                bankroll_at_decision, edge, ev, confidence_score,
                confidence_tier, risk_score, reasons_json, risks_json,
                historical_context_json, data_freshness_ts, decision_ts,
                model_version FK, status)  -- proposed / settled / void

parlays(id PK, template, legs_json, joint_prob, corr_adjustment,
        payout_decimal, ev, confidence_score, confidence_tier, risk_tier,
        stake_units, upside_reasons, failure_points, created_at,
        status)  -- proposed / settled / void

actual_results(game_id FK PK, final_home_runs, final_away_runs,
               winner_team_id FK, total_runs, settled_at)

evaluation_runs(id PK, sport, range_from, range_to, model_version FK,
                brier, log_loss, hit_rate, roi_units_flat,
                roi_units_kelly, n_bets, notes_json, created_at)

calibration_points(eval_run_id FK, bin_lower, bin_upper, predicted_mean,
                   observed_rate, n)

model_versions(id PK, sport, market, name, version, algo, params_json,
               training_range_from, training_range_to, metrics_json,
               artifact_path, created_at, is_active)

provider_cache(provider, key, payload_json, fetched_at, expires_at,
               PRIMARY KEY(provider, key))

runs(id PK, kind, started_at, ended_at, status, params_json, stats_json)
```

Indexes on `(sport, game_date)`, `(game_id, market)`, `recommendations(status, decision_ts)`, `predictions(model_version)`, `odds_snapshots(game_id, captured_at)`.

---

## 7. Providers

### 7.1 Interfaces (Protocols in `providers/base.py`)

```python
class SchedulesProvider(Protocol):
    def list_games(self, sport: str, game_date: date) -> list[GameRef]: ...

class OddsProvider(Protocol):
    def fetch_odds(self, sport: str, game_date: date,
                   markets: list[str]) -> list[OddsSnapshot]: ...

class StatsProvider(Protocol):
    def pitcher_rolling(self, pitcher_id: int, as_of: datetime,
                        window: int) -> PitcherRollingStats: ...
    def bullpen_rolling(self, team_id: int, as_of: datetime,
                        window: int) -> BullpenRollingStats: ...
    def team_form(self, team_id: int, as_of: datetime,
                  window: int) -> TeamFormStats: ...
    def lineup(self, game_id: int, team_id: int) -> Lineup: ...

class WeatherProvider(Protocol):
    def forecast(self, lat: float, lon: float,
                 when: datetime) -> WeatherSnap: ...

class ResultsProvider(Protocol):
    def fetch_results(self, sport: str, game_date: date) -> list[GameResult]: ...

class InjuriesProvider(Protocol):
    def current(self, sport: str, as_of: datetime) -> list[InjuryEntry]: ...
```

### 7.2 MLB default stack

| Concern | Provider | Free | Key | Notes |
|---|---|---|---|---|
| Schedule, probables, lineups, boxscores, results, injuries | `statsapi.mlb.com` | ✅ | No | Primary |
| Pitcher / team advanced stats, Statcast | `pybaseball` | ✅ | No | Cached via `provider_cache` |
| Weather | Open-Meteo | ✅ | No | lat/lon + first pitch UTC |
| Odds (ML, RL, total) | The Odds API | ⚠️ free tier 500/mo | Optional | Mock fallback if missing |
| Park factors | bundled CSV | ✅ | No | `data/static/mlb_parks.csv` |

Mock providers live in `providers/mock/`. They implement every Protocol above with deterministic seeded output so `ingest → recommend → ingest results → evaluate → retrain` all run with zero keys set.

### 7.3 Caching and rate limits

Every external HTTP call goes through `providers/base.py::cached_request()` which:
- Reads from `provider_cache` first, respecting TTL per provider.
- On miss: issues the call with httpx (timeouts + exponential backoff).
- On success: writes payload JSON + `fetched_at` + `expires_at`.
- TTLs: MLB StatsAPI schedule = 10 min, probables/lineups = 5 min, results = 30 s, Open-Meteo = 1 h, The Odds API = 15 min, pybaseball = 12 h. All config-tunable.

---

## 8. Feature engineering

### 8.1 Invariants

1. **No leakage.** Every feature takes a `FeatureContext(cutoff_utc=game.scheduled_first_pitch_utc)` and asserts all source rows satisfy `as_of < cutoff_utc`. Violations raise `LeakageError`.
2. **Versioned.** `features_version` string bumps on any change to the feature set or computation. Stored on every `predictions` row.
3. **Freshness-aware.** Each feature records the latest `as_of` of its sources; the minimum across features becomes `data_freshness_ts` on the recommendation.
4. **Rolling windows via one module.** `features/rolling.py` contains the only rolling utilities; tested with fixtures specifically designed to catch same-day leaks.

### 8.2 MLB feature families (pregame only)

- **Pitching** — starter rolling FIP / xFIP / K% / BB% / SIERA (last 5 & 10 starts), handedness, rest days, season IP.
- **Bullpen** — rolling ERA/FIP, relievers available (pitches thrown in last 2–3 days), high-leverage arm availability.
- **Lineup** — confirmed order wOBA / wRC+ (rolling & season); projected lineup if unconfirmed; platoon splits vs opposing starter hand.
- **Park & weather** — park factor (runs, HR), temp, wind speed, wind direction relative to CF (in / out / crosswind), humidity, precip prob.
- **Form & travel** — last-10 run differential, rest days, B2B flag, travel miles, tz delta.
- **Market** — current odds, de-vigged implied prob, line movement vs opening, consensus across books when available.

All feature families compose into a single tidy `DataFrame` row per `(game_id, market, selection)` via `features/mlb/pipeline.py`.

---

## 9. Models

### 9.1 Baseline (Phase 1 — robust, interpretable)

- **Moneyline:** scikit-learn Logistic Regression (L2) → isotonic calibration (walk-forward hold-out).
- **Totals:** Poisson regression on per-team expected runs. Combine home + away Poissons into a compound distribution; integrate over the book total to get P(over) / P(under); same distribution yields P(home covers run-line ±1.5).
- **Run-line:** derived from the joint run distribution — no separate model.

### 9.2 Improved (Phase 2 — added, not replacing)

- **LightGBM** on the same feature matrix for moneyline and totals, with monotonic constraints where domain knowledge justifies.
- Isotonic calibration wrapper applied on top.
- **Graceful degradation:** if LightGBM won't install on the user's Python build, the ensemble silently uses logistic-only. Tested.

### 9.3 Ensemble

- Weighted average of calibrated probabilities; weights from recent walk-forward Brier on the last N games. **Single-model weight is clamped to [0.3, 0.7]** so the ensemble never collapses onto one model even if one has a bad window.

### 9.4 Calibration

- Mandatory. A raw model probability never lands on `predictions.prob`; it goes through `models/calibration.py::CalibratedModel` first.
- Isotonic is the default (non-parametric, handles non-linear miscalibration). Platt is available for small samples.
- Reliability-curve test on synthetic miscalibrated data fails the build if calibration drift > tolerance on 10-bin reliability.

### 9.5 Uncertainty

- **v1 method for both base models:** bootstrap over training rows (200 resamples) → empirical 5th / 95th percentiles → `prob_lower`, `prob_upper`.
- Quantile regression is intentionally deferred to a later spec cycle.
- Uncertainty width feeds the confidence score.

### 9.6 Model registry

- Every fit writes to `models/<sport>/<market>/<name>/<version>/` and inserts a `model_versions` row with training range, metrics, params, and `is_active`.
- `predict()` always loads through the registry. Rollback = `sbx model activate --version <v>`.

### 9.7 Confidence score (0–100) and tier

Composed from weighted sub-scores (config-tunable):

| Component | Source | Default weight |
|---|---|---|
| Calibration quality on this market | rolling reliability error | 0.20 |
| Model agreement | inverse variance across ensemble | 0.15 |
| Uncertainty width | `prob_upper - prob_lower` | 0.15 |
| Feature completeness | share of expected features present | 0.15 |
| Data freshness | age of `data_freshness_ts` | 0.10 |
| Historical hit-rate at this prob band | reliability curve bin | 0.15 |
| Market reliability | rolling hit-rate per market | 0.10 |

Tiers: `Very High ≥ 80`, `High 65–79`, `Moderate 50–64`, `Low 35–49`, `Pass < 35`.

---

## 10. Edge, EV, risk, parlay

### 10.1 Edge / EV (`edge/`)

Pure functions only.

- `odds.py` — american/decimal/implied conversions. Round-trip property tests across `[-10000,-101] ∪ [+100,+10000]`.
- `devig.py` — proportional (default), Shin (when ≥2 books). Returns `FairProbabilities`. Tested on known overround cases.
- `ev.py` —
  - `edge = model_p - fair_p`
  - `ev_per_unit = model_p * (decimal_odds - 1) - (1 - model_p)`
  - `kelly_fraction = (model_p*(d-1) - (1-model_p)) / (d-1)`
  - **No-bet rules (structured, composable):**
    - `edge < min_edge` (default 2%)
    - `ev_per_unit < min_ev` (default 1%)
    - `confidence_tier == Pass`
    - `data_freshness_ts` older than `max_staleness` (default 6 h)
    - uncertainty width > `max_uncertainty` (default 0.12)
  - Every rejection returns a `NoBet(reason_code, detail)`. Logged + surfaced in the Passes section.

### 10.2 Risk (`risk/`)

#### 10.2.1 Unit definition

- `1 unit (u) = SBX_UNIT_PCT_BANKROLL * bankroll` (default **1%** of bankroll).
- All stake outputs are reported primarily in units; dollar equivalents are shown alongside.

#### 10.2.2 Tier-based unit ladder (primary stake recommendation)

The report's primary "bet this many units" suggestion is derived from the confidence tier and edge magnitude — this is what the user sees first:

| Confidence tier | Edge band | Straight-bet units | Parlay units |
|---|---|---|---|
| Very High | edge > 5% | **3.0 u** | 1.5 u |
| Very High | edge ≤ 5% | **2.0 u** | 1.0 u |
| High | any | **1.5 u** | 0.75 u |
| Moderate | any | **1.0 u** | 0.5 u |
| Low | any | **0.5 u** | 0.25 u |
| Pass | — | **0 u** (not recommended) | 0 u |

Ladder is fully config-tunable via env (`SBX_TIER_UNITS_*`). Parlays use the **halved ladder** by construction because joint-probability variance is higher.

#### 10.2.3 Staking modes and final stake

- **Staking modes** (config-selectable):
  - `tiered` (default) — tier ladder is primary; Kelly acts as a sanity cap.
  - `capped_kelly` — Kelly-first: `stake = min(kelly_cap * kelly_fraction, max_pct_bankroll) * bankroll`. Defaults: `kelly_cap=0.25`, `max_pct_bankroll=0.02`.
  - `flat` — fixed units regardless of edge (useful for backtesting ROI cleanly).
- **Final stake rule in `tiered` mode:**
  ```
  final_units = clamp(
      desired = tier_units,
      upper  = capped_kelly_units,   # never over-bet what Kelly says
      lower  = 0.0
  )
  final_units = apply_exposure_caps(final_units)
  ```
  This preserves the intuitive "bet N units" display **and** prevents the system from recommending a large stake when the mathematical edge is thin. If Kelly says 0.3u but the tier says 2u, the system bets 0.3u and the report shows both numbers with a note.

#### 10.2.4 Exposure caps

Applied after staking, deterministic scale-down when a cap binds:
- Per game across all markets
- Per sport per slate
- Per market type per slate
- Per player (props)
- Daily total units at risk
- Max recommendations per slate

When a cap binds, lower-EV recommendations are scaled down first. Tested as a property: `sum(allocated) ≤ daily_cap` always holds.

#### 10.2.5 Risk score (0–100)

Combines Kelly fraction, book/market reliability, data staleness, model uncertainty width, and correlation to other active bets. Shown next to confidence in the report; high-confidence / high-risk combos surface a warning line.

### 10.3 Parlay (`parlay/`)

**Correlation model.**
- Bundled pairwise table in `data/static/mlb_correlation.yaml` covering the market combos we generate (e.g., `home_ML × home_runline`, `home_ML × game_total_over`, etc.).
- Learned correlation from graded history can replace the handcrafted table later without changing the interface.
- Joint probability = independence baseline `∏ p_i` adjusted by the pairwise-max correlation factor, capped so joint ≤ min(p_i).

**Templates.**
- **Conservative:** 2 legs, each ≥ High tier, cross-correlation low, payout ≤ 5.0.
- **Balanced:** 2–3 legs, each ≥ Moderate, correlation capped, payout ≤ 10.0.
- **Aggressive:** 3–4 legs, each ≥ Moderate, elevated EV bar, payout ≤ 25.0.

**Same-game parlays** are only built by a dedicated `SameGameParlayBuilder` that uses the joint run-distribution from the Poisson model rather than independence. If the joint model doesn't cover a combo, the builder refuses to generate it.

**Rejection rules (`parlay/filter.py`):** any leg fails no-bet → whole parlay rejected; joint EV below threshold → rejected; max pairwise correlation > 0.35 (for independence-based templates) → rejected.

Output includes upside case, failure points, correlation adjustment value, joint probability, payout, EV, confidence/risk tiers, hypothetical stake.

---

## 11. Historical context (`history/`)

Populates the "reasoning + stats + how many times the line has hit" block on every recommendation. Deterministic lookups against stored data only — never fabricated.

**MLB lookup menu (examples, extensible):**
- Starter's last-N start record, ERA, K%, BB%.
- `Over/under X has hit in P of last Q of this pitcher's starts.`
- Team's record vs LHP/RHP at home/away.
- Team's run-line cover rate last 20 games, split by home/away and starter hand.
- Park's season over/under hit rate.
- Weather impact: `wind X mph to CF historically correlates with +Y runs.`
- Line-movement cohort: `moves of this size/direction in this market have preceded a winner Z% of the time over the last N.`

Each fact carries `value`, `sample_size`, `window`, `as_of`. The formatter and the LLM render these facts — neither invents them.

---

## 12. Evaluation

### 12.1 Ingestion

- `ingest_results_mlb` pulls final scores, winners, total runs from MLB StatsAPI → `actual_results`. Idempotent (re-runs update, never duplicate).

### 12.2 Grading (`evaluation/grader.py`)

- Joins `recommendation → prediction → game → actual_result`.
- Per-market result: hit / miss / push / void.
- Writes `realized_units` using the hypothetical stake; `realized_ev_gap = realized − ev_predicted`.
- Flips `recommendations.status` to `settled`.

### 12.3 Metrics (`evaluation/metrics.py`)

- **Brier** (primary) and **log loss**.
- **Reliability curve** — 10 equal-width bins → `calibration_points`.
- **Hit rate** overall + by market, tier, model version, edge bucket.
- **ROI** at 1-unit flat and at capped-Kelly.
- **Rolling drawdown** and longest losing streak.
- **CLV proxy** when closing odds available (`is_closing=true` snapshots).

### 12.4 Reports (`evaluation/report.py`)

- Tables per sport / market / tier / model version; strongest + weakest categories callout. All numbers derive from `evaluation_runs` + `calibration_points` + joined recs — never hand-typed.

---

## 13. Continuous learning

### 13.1 Recalibration (cheap, frequent)

- Refit isotonic calibrator on the most recent N weeks of graded recs.
- Runs on schedule (default weekly) or on calibration-gap threshold breach (mean |predicted − observed| > 0.04 across bins).
- Writes a new `model_versions` row with the same base artifact path and a new calibration artifact path. Promotion auto-applies if calibration gap improves on hold-out.

### 13.2 Retraining (expensive, deliberate)

- **Walk-forward only.** `learning/retrain.py` asserts `train_max_as_of < eval_min_first_pitch_utc - 24 h`. Violation raises `LeakageError` and aborts.
- Triggers: scheduled cadence (default every 14 days mid-season), Brier drift, manual CLI invocation.
- Produces a candidate `model_versions` row with `is_active=False`.
- **Promotion rule:** candidate must beat active Brier on the last 4 weeks of held-out recs by ≥ `promotion_margin` (default 0.01). Otherwise it stays registered but not active — no silent regressions.
- **Rollback** = `sbx model activate --sport mlb --market moneyline --version <v>`.

### 13.3 Drift detection (`learning/drift.py`)

- **PSI** on top feature distributions (training vs last 2 weeks) flags input drift.
- **Rolling Brier** (last 20 vs last 100) flags output drift.
- Both write to `runs(kind='drift_check')` and surface in the learning summary.

### 13.4 Performance monitoring

- Every ingestion, prediction, evaluation, and retrain run writes to `runs`. Auditable end to end.
- `sbx learning-summary` produces a rolling digest: recent Brier trend, calibration drift, best/worst markets and tiers, whether the system is suggesting a retrain.

---

## 14. Reporting (formatter + optional LLM)

### 14.1 Formatter (`reporting/formatters.py`, always runs)

Plain-text panels built with `rich`:

- **Straight-Bet Board** — one row per recommendation with all contract fields, with **primary Suggested Stake column in units** (e.g. `2.0 u`) and a dollar equivalent column next to it. When Kelly caps the tier-based unit, both numbers are shown with a note (e.g. `2.0 u tier → 0.8 u after Kelly cap`).
- **Parlay Board** — grouped by template; same unit-first stake display (using the halved parlay ladder).
- **Passes Board** — game, market, reason code, detail.
- **Reasoning & Context** per pick — top-3 feature contributions, 3–5 historical-context facts (with sample sizes), confidence breakdown showing which components drove the score up/down, and the tier → unit decision explicitly shown (e.g. `Confidence: High (72) → 1.5 u suggested`).
- **Slate Evaluation** (after `sbx evaluate`) — Brier, log loss, hit rate, reliability curve ASCII, ROI, CLV, category breakdowns.

Fully readable without any LLM.

### 14.2 LLM polish (`reporting/llm.py`, optional)

- Gated on `ANTHROPIC_API_KEY` being present.
- Input: **only** the structured report data already computed. No raw news, no open-ended "explain this game" prompts.
- Output: natural-language rendering of reasoning, passes, and post-slate digest.
- Implementation constraints:
  - Use the Anthropic SDK with **prompt caching** on the static system instructions.
  - Temperature 0.2. Output parsed against a pydantic schema and rejected if it deviates.
  - The LLM cannot introduce facts beyond what it was given — enforced by a post-generation check that every numeric/claim token matches an input field.
- If the key is missing, the CLI silently uses the formatter output. Nothing breaks.

---

## 15. CLI

Typer app installed as `sbx`:

```
sbx init-db
sbx config show

sbx ingest mlb            [--date YYYY-MM-DD]
sbx recommend mlb         [--date YYYY-MM-DD] [--bankroll 1000] [--max-bets 6]
sbx report mlb            [--date YYYY-MM-DD] [--include-llm]

sbx results ingest mlb    [--date YYYY-MM-DD]
sbx evaluate mlb          --from YYYY-MM-DD --to YYYY-MM-DD [--model-version v]

sbx retrain mlb           [--market moneyline|totals|runline] [--dry-run]
sbx recalibrate mlb       [--market …]
sbx drift-check mlb

sbx model list            [--sport mlb]
sbx model activate        --sport mlb --market moneyline --version v3

sbx learning-summary mlb  [--last-days 14]
sbx history recommendations [--last 50] [--sport mlb]
sbx history parlays       [--last 20]
```

Every command is idempotent, writes to `runs`, and respects `--dry-run` where relevant.

---

## 16. Configuration

`config.py` loads from env + `.env`. `.env.example` ships with:

```
# --- storage ---
SBX_DB_PATH=./data/sbx.sqlite
SBX_LOG_DIR=./logs

# --- providers (all optional; mocks used if unset) ---
SBX_USE_MOCKS=false
ODDS_API_KEY=                         # optional; mock odds used if missing
ANTHROPIC_API_KEY=                    # optional; formatter-only if missing
ANTHROPIC_MODEL=claude-sonnet-4-6

# --- sports toggles ---
SBX_SPORTS_ENABLED=mlb                # nba,nfl later

# --- staking mode ---
SBX_STAKING_MODE=tiered               # tiered | capped_kelly | flat

# --- unit ladder (used in tiered mode) ---
SBX_UNIT_PCT_BANKROLL=0.01            # 1u = 1% of bankroll
SBX_TIER_UNITS_VERY_HIGH_HIGH_EDGE=3.0
SBX_TIER_UNITS_VERY_HIGH=2.0
SBX_TIER_UNITS_HIGH=1.5
SBX_TIER_UNITS_MODERATE=1.0
SBX_TIER_UNITS_LOW=0.5
SBX_PARLAY_UNIT_FACTOR=0.5            # parlay units = straight units * factor
SBX_HIGH_EDGE_THRESHOLD=0.05          # edge above this triggers the high-edge unit

# --- risk defaults ---
SBX_KELLY_CAP=0.25
SBX_MAX_PCT_BANKROLL=0.02
SBX_MIN_EDGE=0.02
SBX_MIN_EV=0.01
SBX_MAX_STALENESS_HOURS=6
SBX_MAX_UNCERTAINTY=0.12

# --- learning ---
SBX_RETRAIN_INTERVAL_DAYS=14
SBX_RECAL_INTERVAL_DAYS=7
SBX_PROMOTION_MARGIN=0.01
```

---

## 17. Testing strategy

**Unit (fast, many):**
- Odds conversions (hypothesis property tests).
- De-vig on known overrounds.
- EV / Kelly / no-bet tables.
- Confidence score composition.
- Rolling features with a **leakage canary** fixture.
- Isotonic / Platt on synthetic miscalibrated data.
- Correlation penalty and parlay rejection.
- Staking property: allocated ≤ daily cap always.

**Integration (mock providers):**
- Full MLB pipeline: ingest → features → predict → recommend → store → ingest results → evaluate → learning summary.
- Retrain/recalibrate/promote/rollback cycle.
- Parlays across all templates + SGP refusal path.
- Typer CLI happy paths per command.

**Smoke (tiny, always on CI):**
- App imports; DB initializes; mock mode produces ≥ 1 recommendation; evaluate runs to completion on a seeded slate; learning-summary renders.

**Coverage targets:** `edge`, `risk`, `parlay`, `evaluation`, `learning` ≥ 90% line coverage. Providers lower (integration-tested via mocks).

---

## 18. Phased delivery

The spec's MLB MVP maps to two implementation waves. NBA/NFL are deliberately out of scope for this spec.

### Wave 1 — MLB foundation
Project skeleton, config, schemas, storage, providers (mock + MLB StatsAPI + Open-Meteo + pybaseball + Odds API), MLB feature pipeline, baseline models (logistic moneyline + Poisson totals + derived run-line), isotonic calibration, confidence engine, edge/EV/no-bet, risk engine, history lookups, straight-bet recommendation pipeline, formatter, CLI for ingest + recommend + report, unit + smoke tests.

### Wave 2 — MLB learning loop
LightGBM improved models, ensemble, parlay engine + correlation table + SGP, result ingestion, grading, evaluation metrics + reliability curve, learning summaries, drift detection, retrain + recalibrate + model promotion/rollback, optional LLM layer, full integration tests.

### Out of scope (own specs later)
- Wave 3 (NBA): NBA providers, features, models, CLI, evaluation hooks.
- Wave 4 (NFL): NFL providers, features, models, CLI, evaluation hooks.
- FastAPI read-only dashboard (post-MVP polish).

---

## 19. Risks and mitigations

| Risk | Mitigation |
|---|---|
| MLB StatsAPI schema drift | All parsing in one module (`providers/mlb/statsapi.py`); contract tests against recorded fixtures. |
| LightGBM wheel unavailable on Windows | Ensemble falls back to logistic-only; LightGBM is optional. |
| The Odds API free tier exhaustion | Aggressive caching, mock fallback, clear config warning when quota is near. |
| Future-data leakage in retraining | Hard-coded assert in `learning/retrain.py`; dedicated leakage-canary test. |
| Silent model regression after retrain | Promotion margin gate; `--dry-run` flag; always-register-never-auto-activate for base retrains. |
| LLM fabrication | LLM sees only pre-computed structured data; post-generation claim-matching rejects unseen facts. |
| Sample-size abuse ("hit 5 of last 6!") | Every historical-context fact carries `sample_size` + `window`; formatter displays them. |

---

## 20. Beginner instructions (ships in README)

A README section explains: folder purposes, setup order, how to add API keys (all optional), which sources are free vs optional paid, how to run ingestion / picks / results / evaluation / retrain, how to interpret confidence scores, how NBA/NFL will be added later. The README is a deliverable of Wave 1.
