# Wave 2a: Result Ingestion + Grading + Evaluation — Design Spec

- **Author:** Cardin Ha (with Claude)
- **Date:** 2026-04-17
- **Status:** Draft for review
- **Depends on:** Wave 1 (complete)
- **Enables:** Wave 2b (learning loop), Wave 2c (LightGBM + ensemble)

---

## 1. Purpose

Add the ability to ingest actual game results, grade recommendations against outcomes, and compute evaluation metrics. This closes the feedback loop: the system can now measure how well it performs, broken down by market, confidence tier, and model version.

Without this, the engine produces recommendations but has no way to know if they're any good.

---

## 2. Scope

**In scope:**
- Result ingestion from MLB StatsAPI (real) and mock providers
- Grading engine: join recommendations to outcomes, determine hit/miss/push/void
- Evaluation metrics: Brier score, hit rate by market/tier, ROI (flat + tiered), reliability curve
- Parlay-ready schema and evaluation metrics (tables created, metrics run when data exists)
- CLI commands: `sbx results`, `sbx evaluate`, `sbx grade`
- Evaluation report formatting (extend existing formatter)

**Out of scope (deferred to later sub-projects):**
- CLV proxy (needs closing-line odds snapshots — Wave 2b)
- Rolling drawdown (Wave 2b, alongside learning summaries)
- Parlay generation (Wave 2d) — but schema and evaluation support are in scope here
- LightGBM models (Wave 2c)
- LLM polish (Wave 2e)

**Architecture readiness:** All metric functions return typed dataclasses. Adding CLV, drawdown, or any future metric means adding a new function and dataclass — no changes to grading, storage, or reporting plumbing.

---

## 3. Schema Changes

### 3.1 Modify `Recommendation` table

Add three nullable columns:

| Column | Type | Description |
|---|---|---|
| `result` | `String(8)`, nullable | `hit`, `miss`, `push`, `void`, or null (ungraded) |
| `realized_units` | `Float`, nullable | +units for hit, -units for miss, 0 for push/void/rejected |
| `graded_at_utc` | `DateTime(timezone=True)`, nullable | When grading occurred |

**Grading scope:** ALL recs get graded (proposed AND rejected) because Brier/calibration needs all model predictions. `realized_units` is non-zero only for proposed recs. Status transitions: `proposed → settled` after grading; `rejected` stays `rejected`.

### 3.2 New table: `EvaluationRun`

| Column | Type | Description |
|---|---|---|
| `id` | `Integer`, PK, autoincrement | |
| `sport` | `String(8)`, index | e.g., "MLB" |
| `date_from` | `Date` | Evaluation window start |
| `date_to` | `Date` | Evaluation window end |
| `model_version` | `String(32)`, nullable | Filter by model version, or null for all |
| `total_recs` | `Integer` | Total recs in window |
| `total_graded` | `Integer` | Recs with outcomes |
| `brier_score` | `Float`, nullable | Overall Brier score |
| `hit_rate` | `Float`, nullable | Overall hit rate (proposed only) |
| `roi_flat` | `Float`, nullable | ROI at 1-unit flat |
| `roi_tiered` | `Float`, nullable | ROI at tier-suggested units |
| `metrics_json` | `JSON`, nullable | Full breakdown (by market, tier, etc.) |
| `created_at_utc` | `DateTime(timezone=True)` | |

### 3.3 New table: `CalibrationPoint`

| Column | Type | Description |
|---|---|---|
| `id` | `Integer`, PK, autoincrement | |
| `eval_run_id` | `Integer`, FK → `evaluation_runs.id` | Parent evaluation run |
| `bin_lower` | `Float` | Lower bound of probability bin |
| `bin_upper` | `Float` | Upper bound of probability bin |
| `mean_predicted` | `Float` | Mean model probability in this bin |
| `mean_observed` | `Float` | Observed hit rate in this bin |
| `count` | `Integer` | Number of predictions in this bin |

### 3.4 New table: `Parlay` (empty until Wave 2d)

| Column | Type | Description |
|---|---|---|
| `id` | `Integer`, PK, autoincrement | |
| `sport` | `String(8)`, index | |
| `template` | `String(16)` | `conservative`, `balanced`, `aggressive` |
| `num_legs` | `Integer` | Number of legs |
| `joint_prob` | `Float` | Model joint probability |
| `market_joint_prob` | `Float`, nullable | Market implied joint probability |
| `corr_adjustment` | `Float` | Correlation adjustment factor applied |
| `payout_decimal` | `Float` | Combined decimal payout |
| `suggested_units` | `Float` | |
| `suggested_stake` | `Float` | |
| `confidence` | `Float` | |
| `tier` | `String(16)` | |
| `status` | `String(16)`, default `proposed` | proposed/settled/rejected |
| `result` | `String(8)`, nullable | hit/miss/void |
| `realized_units` | `Float`, nullable | |
| `realized_payout` | `Float`, nullable | |
| `model_version` | `String(32)` | |
| `created_at_utc` | `DateTime(timezone=True)` | |
| `graded_at_utc` | `DateTime(timezone=True)`, nullable | |

### 3.5 New table: `ParlayLeg`

| Column | Type | Description |
|---|---|---|
| `id` | `Integer`, PK, autoincrement | |
| `parlay_id` | `Integer`, FK → `parlays.id` | |
| `recommendation_id` | `Integer`, FK → `recommendations.id` | |
| `leg_order` | `Integer` | Position in parlay |

Unique constraint on `(parlay_id, leg_order)`.

---

## 4. Result Ingestion

### 4.1 New DTO: `GameResultDTO`

Added to `schemas.py`:

```python
class GameResultDTO(_Base):
    ext_id: str
    home_score: int
    away_score: int
    status: Literal["final", "postponed", "suspended"]
    source: str
```

### 4.2 New protocol: `ResultsProvider`

Added to `providers/base.py`:

```python
class ResultsProvider(Protocol):
    def fetch_results(self, on_date: date) -> list[GameResultDTO]: ...
```

Registered in `provider_registry` alongside existing providers.

### 4.3 Mock implementation: `MockResultsProvider`

File: `providers/mock/mock_results.py`

- Deterministic scores seeded by game `ext_id` hash (same pattern as `mock_odds.py`)
- Produces realistic MLB scores: 1–9 runs per side
- Distribution of home/away wins based on seed
- All games have `status="final"` (no postponements in mock data)

### 4.4 Real implementation: `MlbStatsApiResultsProvider`

File: `providers/mlb_statsapi.py` (extend existing module)

- Queries MLB StatsAPI for completed games on a date
- Maps final scores to `GameResultDTO`
- Games not yet final are skipped (not returned)

### 4.5 Pipeline: `ingest_results_mlb`

File: `pipelines/results_mlb.py`

```
ingest_results_mlb(on_date: date) → ResultsIngestResult
```

- Fetches results via `ResultsProvider`
- Matches to existing `Game` rows by `ext_id`
- Upserts `ActualResult` (idempotent — re-runs update, never duplicate)
- Returns `ResultsIngestResult(results_stored: int, games_not_found: int, errors: list[str])`

### 4.6 Repo helper

Added to `data/repo.py`:

```
upsert_actual_result(session, game_id, home_score, away_score, status, settled_at_utc, source) → ActualResult
```

Upserts by `game_id` (unique constraint on `actual_results.game_id`).

---

## 5. Grading Engine

### 5.1 Shared outcome logic: `evaluation/outcome.py`

Refactored from `history._did_hit` to avoid duplication:

```python
def determine_outcome(market, side, line, home_score, away_score, game_status) -> str:
    """Returns 'hit', 'miss', 'push', or 'void'."""
```

- **Moneyline**: home_score > away_score → home hit, < → miss, == → push
- **Runline**: (home_score - away_score) + line > 0 → home hit, == 0 → push, < 0 → miss. Away side: inverse.
- **Total**: (home_score + away_score) > line → over hit, == line → push, < line → under hit.
- **Postponed/suspended game_status** → void regardless of market

`history._did_hit` is refactored to call `determine_outcome`.

### 5.2 Grader: `evaluation/grader.py`

```python
def grade_recommendations(date_from: date, date_to: date) -> GradeResult:
```

- Queries recs in date range joined to `ActualResult` where `rec.result IS NULL`
- For each rec: calls `determine_outcome`, computes `realized_units`
- Realized units for proposed recs: hit → +suggested_units, miss → -suggested_units, push/void → 0
- Realized units for rejected recs: always 0 (no stake)
- Sets `result`, `realized_units`, `graded_at_utc` on every matched rec
- Flips `proposed → settled`
- Returns `GradeResult(total: int, hits: int, misses: int, pushes: int, voids: int)`

---

## 6. Evaluation Metrics

### 6.1 Core metrics: `evaluation/metrics.py`

All functions are pure — they take lists of graded recs and return typed dataclasses.

**Brier score:**
```python
def brier_score(recs: list) -> float:
    # mean((model_prob - outcome)^2) where outcome = 1.0 for hit, 0.0 for miss
    # Uses ALL graded recs (proposed + rejected) for calibration accuracy
```

**Hit rate breakdown:**
```python
@dataclass
class HitRateRow:
    group: str        # e.g., "moneyline", "High", "moneyline/High"
    total: int
    hits: int
    rate: float

def hit_rate_breakdown(recs: list, group_by: str) -> list[HitRateRow]:
    # group_by: "market", "tier", "market_tier", "model_version"
    # Uses only proposed/settled recs (rejected have no stake)
```

**ROI:**
```python
@dataclass
class RoiResult:
    total_staked: float   # in units
    total_returned: float # in units
    roi_pct: float        # (returned - staked) / staked * 100

def roi_flat(recs: list) -> RoiResult:
    # Every rec staked at 1 unit

def roi_tiered(recs: list) -> RoiResult:
    # Each rec staked at its suggested_units
```

**Reliability curve:**
```python
@dataclass
class CalibrationBin:
    bin_lower: float
    bin_upper: float
    mean_predicted: float
    mean_observed: float
    count: int

def reliability_curve(recs: list, n_bins: int = 10) -> list[CalibrationBin]:
    # Equal-width bins from 0.0 to 1.0
    # Uses ALL graded recs
```

### 6.2 Parlay metrics: `evaluation/parlay_metrics.py`

These functions check for parlay data and return empty results when none exists.

**Hit rate by leg count:**
```python
@dataclass
class ParlayHitRateRow:
    num_legs: int
    total: int
    hits: int
    rate: float

def parlay_hit_rate_by_legs(parlays: list) -> list[ParlayHitRateRow]:
```

**Payout analysis:**
```python
@dataclass
class ParlayPayoutRow:
    template: str
    total: int
    expected_payout_avg: float  # mean(payout_decimal * suggested_stake)
    realized_payout_avg: float  # mean(realized_payout)
    edge_realized: float        # realized - expected as percentage

def parlay_payout_analysis(parlays: list) -> list[ParlayPayoutRow]:
```

**Probability analysis:**
```python
@dataclass
class ParlayProbRow:
    template: str
    num_legs: int
    avg_model_prob: float
    avg_market_prob: float
    prob_gap: float  # model - market

def parlay_prob_analysis(parlays: list) -> list[ParlayProbRow]:
```

**Correlation risk flags:**
```python
@dataclass
class CorrFlag:
    parlay_id: int
    corr_adjustment: float
    result: str
    note: str  # e.g., "high correlation adjustment (0.82) and missed — independence assumption may be wrong"

def parlay_correlation_flags(parlays: list, threshold: float = 0.15) -> list[CorrFlag]:
    # Flags parlays where corr_adjustment exceeded threshold
```

---

## 7. Evaluation Report

### 7.1 Orchestrator: `evaluation/report.py`

```python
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
    parlay_hit_rates: list[ParlayHitRateRow]
    parlay_payouts: list[ParlayPayoutRow]
    parlay_probs: list[ParlayProbRow]
    parlay_corr_flags: list[CorrFlag]

def build_evaluation_report(date_from: date, date_to: date, model_version: str | None = None) -> EvaluationReport:
    # 1. Grade any ungraded recs in range
    # 2. Query all graded recs + parlays in range
    # 3. Compute all metrics
    # 4. Store EvaluationRun + CalibrationPoints
    # 5. Return EvaluationReport
```

### 7.2 Formatter extension

Extend `reporting/formatter.py` with `format_evaluation_text(report: EvaluationReport) -> str`:

```
============================================================
  EVALUATION REPORT — 2026-04-01 to 2026-04-17
============================================================
  Total: 85 recs (80 settled, 5 rejected)
  Brier Score: 0.218 (decent calibration)

  HIT RATE BY MARKET
  ──────────────────────────────────────
  moneyline    42/68  61.8%
  runline      12/25  48.0%
  total        18/32  56.3%

  HIT RATE BY TIER
  ──────────────────────────────────────
  Very High    15/18  83.3%
  High         22/35  62.9%
  Moderate     12/22  54.5%
  Low           3/10  30.0%

  ROI
  ──────────────────────────────────────
  Flat (1u):   +8.2%  (85u staked → 92.0u returned)
  Tiered:      +11.4% (127.5u staked → 142.0u returned)

  RELIABILITY CURVE
  ──────────────────────────────────────
  0.50-0.55  ████████░░  52% predicted / 49% observed (n=18)
  0.55-0.60  █████████░  57% predicted / 55% observed (n=22)
  0.60-0.65  ██████████  62% predicted / 64% observed (n=15)
  ...

  PARLAYS (no data yet — available after Wave 2d)
============================================================
```

---

## 8. CLI Commands

### 8.1 `sbx results`

```
sbx results --date YYYY-MM-DD
```

Fetches actual results for the given date and stores them. Default date: yesterday UTC.

### 8.2 `sbx evaluate`

```
sbx evaluate --from YYYY-MM-DD --to YYYY-MM-DD [--model-version v]
```

Grades ungraded recs in range, computes all metrics, displays evaluation report, stores EvaluationRun.

### 8.3 `sbx grade`

```
sbx grade --from YYYY-MM-DD --to YYYY-MM-DD
```

Grade only — no metrics display. Useful for batch grading before a separate evaluate call.

---

## 9. Testing Strategy

### 9.1 Unit tests

| Test file | Coverage |
|---|---|
| `test_outcome.py` | Moneyline hit/miss/push, runline hit/miss/push, total hit/miss/push, void on postponed |
| `test_grader.py` | Grade proposed → settled, grade rejected → stays rejected, realized_units correct, idempotent |
| `test_metrics.py` | Brier on known inputs, hit rate grouping by market/tier, ROI flat + tiered, reliability curve bin counts |
| `test_parlay_metrics.py` | Parlay hit rate by legs, payout analysis, prob analysis, correlation flags (all with fixture data) |
| `test_results_pipeline.py` | Mock results ingest stores ActualResult, idempotent, handles missing games gracefully |

### 9.2 Integration test

Extend `test_e2e_mock.py` with a second test:

```
ingest → recommend → results ingest → grade → evaluate → verify:
  - All proposed recs have result != null
  - EvaluationRun exists with Brier > 0
  - CalibrationPoints have 10 bins
  - Evaluation report renders without error
```

---

## 10. File Tree (new/modified)

```
src/sbx/
├── data/
│   ├── schema.py              # MODIFY: add grading cols to Recommendation,
│   │                          #   add EvaluationRun, CalibrationPoint, Parlay, ParlayLeg
│   └── repo.py                # MODIFY: add upsert_actual_result
├── schemas.py                 # MODIFY: add GameResultDTO
├── providers/
│   ├── base.py                # MODIFY: add ResultsProvider protocol
│   ├── mock/
│   │   └── mock_results.py    # NEW
│   └── mlb_statsapi.py        # MODIFY: add MlbStatsApiResultsProvider
├── pipelines/
│   └── results_mlb.py         # NEW
├── evaluation/
│   ├── __init__.py            # NEW
│   ├── outcome.py             # NEW (refactored from history._did_hit)
│   ├── grader.py              # NEW
│   ├── metrics.py             # NEW
│   ├── parlay_metrics.py      # NEW
│   └── report.py              # NEW
├── history.py                 # MODIFY: delegate to evaluation/outcome.py
├── reporting/
│   └── formatter.py           # MODIFY: add format_evaluation_text
└── cli/
    └── app.py                 # MODIFY: add results, evaluate, grade commands
```
