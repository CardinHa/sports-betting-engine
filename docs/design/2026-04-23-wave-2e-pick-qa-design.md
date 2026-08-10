# Wave 2e — Interactive Pick Q&A (Ollama)

- **Author:** Cardin Ha (with Claude)
- **Date:** 2026-04-23
- **Status:** Design for review
- **Scope:** Adds `sbx ask`, `sbx ask-external`, and `sbx chat` commands. Local Ollama LLM used in narrow, bounded roles (parse + phrase). All math remains deterministic Python. Graceful degrade when Ollama is unavailable.
- **Depends on:** Wave 2a–2d (recommendations, parlays, grading, calibration, ROI — all shipped).

---

## 1. Purpose

Give the user a conversational surface for reflecting on the engine's picks and evaluating external picks (a tipster's play, a friend's text, a Reddit post).

Two workflows:
1. **Interrogate internal picks.** Why was this rated High tier? What features drove the model? Has this market been hitting for us? Was this pick's call good or lucky?
2. **Analyze external picks.** Paste a tipster's pick — get our model's probability, edge vs. price, a verdict (take/pass/fade), and a counter-suggestion if another side on the same game/market carries positive EV.

This is a scope expansion over the original spec's framing of LLMs as a *report renderer*. Wave 2e permits open-ended questions, but only over a tightly bounded corpus (our own picks, graded outcomes, features) and with all quantitative claims pinned to deterministic Python output.

---

## 2. Non-negotiables

1. **LLM never generates numbers.** Every percentage, odds price, unit stake, hit-rate, or ratio in any answer originates from Python. Enforced via `numeric_facts` allowlist + post-generation sanitizer.
2. **Deterministic degrade.** If Ollama is down, every command still returns a usable structured answer with a banner. Features don't silently break.
3. **Local-only LLM.** Ollama at `http://localhost:11434` by default. No paid API calls. No network calls except to Ollama.
4. **Reports-only posture preserved.** No new "placed"/"taken" status. External-pick verdicts are advisory strings, not state mutations.
5. **Testability.** LLM layer has a `StubLLMClient`; all CLI integration tests run without a live Ollama.

---

## 3. Success criteria

After Wave 2e ships, from a fresh ingest→recommend→parlay cycle:

1. `sbx ask <rec-id>` returns a natural-language explanation of why the pick was made, which features contributed, its tier and confidence, and (if graded) whether it hit. All numbers match the database exactly.
2. `sbx ask "how's the moneyline market doing?"` retrieves last-30-day moneyline picks and returns a grounded answer citing only our recorded hit rate.
3. `sbx ask-external --game "NYY@BOS" --market moneyline --side NYY --price -150` returns an ExternalVerdict with action, edge, EV, and any counter-suggestion.
4. `sbx ask-external "Yankees ML -150 tonight, 2u"` uses the LLM to parse free-form text, prints the extracted spec for confirmation when ambiguous, then evaluates.
5. `sbx chat` opens a REPL that holds a short history buffer and a sticky pick context across turns. `/pick <id>`, `/external`, `/history`, `/quit` slash commands supported.
6. With `ollama stop` (Ollama unreachable), all three commands still return useful structured output with a degrade banner; no tracebacks.
7. `--json` flag on `ask` / `ask-external` emits a JSON document matching the same data as the text output.
8. Unit test suite covers retriever, external evaluator, verdict builder, sanitizer, structured parser, and formatter. Contract tests cover parse→verdict→phrase→sanitize round-trips with `StubLLMClient`. One integration test covers the full CLI path including the degrade banner.

---

## 4. Non-goals

- No multi-model orchestration (no "small model for parse, large model for phrase"). One configurable model via `SBX_OLLAMA_MODEL`.
- No chat history persistence across `sbx chat` sessions. Each session starts empty.
- No markdown or HTML output format. Text + JSON only.
- No Anthropic/OpenAI API integration. Ollama-only in this wave.
- No tool-calling / agent loop. The LLM has two bounded roles: parse a pick, phrase an answer.
- No retrieval beyond the 30-day window and the open board. No embeddings, no vector DB. Keyword matching on team/market names is sufficient for this wave.
- No automatic counter-suggestion *generation*. Counter-suggestions are only surfaced if they already exist in today's `recommendations` table with positive edge.

---

## 5. Architecture

### 5.1 Layout

New package: `src/sbx/qa/`

```
CLI                          sbx ask / sbx ask-external / sbx chat
  │
  ▼
qa/retriever.py              load_pick_context(rec_id)
                             load_picks_for_question(question, today)
                                → PickContext
  │
  ▼
qa/external_parser.py        parse_structured(flags) → PickSpec
                             parse_freeform(text, llm) → ParseResult
  │
  ▼
qa/external_evaluator.py     evaluate_external(spec, today)
                                → ExternalVerdict
  │
  ▼
qa/verdict.py                build_answer_from_pick(ctx, question)
                             build_answer_from_external(verdict)
                                → QAAnswer (carries numeric_facts + talking_points)
  │
  ▼
qa/llm.py                    OllamaClient | StubLLMClient
                                .phrase(answer, history) → prose
                                .parse_pick(text) → PickSpec
  │
  ▼
qa/sanitizer.py              sanitize(prose, numeric_facts)
                                → (clean_prose, flagged: list[str])
  │
  ▼
reporting/qa_formatter.py    format_qa_text / format_qa_json
```

### 5.2 Key invariants

- **Numeric facts allowlist.** `QAAnswer.numeric_facts` is the single source of truth for every numeric token the LLM is allowed to produce. Anything outside the allowlist is flagged by the sanitizer.
- **Pure-Python core.** `retriever`, `external_evaluator`, `verdict`, `sanitizer`, `qa_formatter` have no Ollama dependency. They're testable without a live model.
- **LLM confined to two entry points.** `OllamaClient.phrase()` and `OllamaClient.parse_pick()`. No other module imports `ollama`.
- **Graceful degrade is a first-class path.** Every CLI command handles `LLMUnavailable` by rendering a structured-only answer with a banner.

---

## 6. Components

### 6.1 `sbx/qa/retriever.py`

```python
@dataclass
class PickContext:
    rec: dict                              # recommendation row as dict
    rationale: dict                        # from rec.rationale_json
    hit_rate: HitRateRow | None            # hit rate for this market/tier
    calibration_bin: CalibrationBin | None # nearest reliability bin for rec.model_prob
    graded_outcome: str | None             # 'hit'/'miss'/'push'/'void' if settled
    similar_recent: list[dict]             # last 30d, same market+tier (e.g. 'moneyline' + 'High')

def load_pick_context(rec_id: int) -> PickContext: ...

def load_picks_for_question(
    question: str, *, today: date, lookback_days: int = 30
) -> list[PickContext]:
    """
    Keyword match on team names + market terms ('moneyline', 'total', 'over', 'under').
    If no keywords match → return today's open proposed picks.
    """
```

### 6.2 `sbx/qa/external_parser.py`

```python
@dataclass
class PickSpec:
    game_hint: str          # e.g. "NYY@BOS", "Yankees tonight"
    market: str             # 'moneyline' | 'total' | 'runline'
    side: str               # 'NYY' | 'over' | 'NYY -1.5'
    price_american: int
    stake_units: float | None

@dataclass
class ParseResult:
    spec: PickSpec
    confidence: float                 # 0..1 — LLM's self-reported or regex-derived
    ambiguities: list[str]            # human-readable notes, e.g. "price missing — assumed -110"

class ParseUnavailable(Exception): ...

def parse_structured(flags: dict) -> PickSpec
def parse_freeform(text: str, llm: LLMClient | None) -> ParseResult
    # llm None or unreachable → raise ParseUnavailable
```

### 6.3 `sbx/qa/external_evaluator.py`

```python
@dataclass
class ExternalVerdict:
    spec: PickSpec
    matched_game_id: int | None
    model_prob: float
    market_prob: float
    edge: float
    ev: float
    action: Literal['take', 'pass', 'fade']
    reasons: list[str]
    counter_suggestions: list[dict]   # sibling recs on same game/market with edge > 0

def evaluate_external(spec: PickSpec, *, today: date) -> ExternalVerdict:
    """
    1. Match game_hint to a Game row for `today` (team abbreviation / fuzzy match).
    2. Run the same model used by recommend_mlb for (market, side).
    3. Compute market_prob from price_american via edge.odds.american_to_prob.
    4. edge = model_prob - market_prob; ev = edge * payout.
    5. Action:
       - edge >= 0.03 → 'take'
       - edge <= -0.03 → 'fade'
       - otherwise → 'pass'
    6. counter_suggestions: proposed recs on the same game where
       rec.market == spec.market, rec.side != spec.side, rec.edge > 0.
    """
```

### 6.4 `sbx/qa/verdict.py`

```python
@dataclass
class QAAnswer:
    kind: Literal['internal', 'external']
    context: PickContext | None
    external: ExternalVerdict | None
    numeric_facts: dict                   # flat key→str, with 'features' subdict allowed
    talking_points: list[str]             # bullets the LLM is asked to cover in prose

def build_answer_from_pick(ctx: PickContext, question: str | None) -> QAAnswer
    # `question` is optional free-form user text; when present it's passed through
    # to talking_points as a hint so phrase() can address it directly.
    # When None (e.g. `sbx ask <rec-id>` with no question), talking_points
    # defaults to the standard set: tier reason, top feature contributors,
    # historical hit rate, graded outcome (if any).
def build_answer_from_external(verdict: ExternalVerdict) -> QAAnswer
```

`numeric_facts` example for an internal pick:
```python
{
    "edge": "+7.7%",
    "ev": "+15.4%",
    "model_prob": "52.3%",
    "market_prob": "44.6%",
    "price": "-150",
    "suggested_units": "2.0u",
    "hit_rate": "7/10 (70%)",
    "features": {"era_diff": "0.82", "park_factor": "1.08"},
}
```

### 6.5 `sbx/qa/llm.py`

```python
class LLMClient(Protocol):
    def phrase(self, answer: QAAnswer, *, history: list[tuple[str,str]] = ()) -> str
    def parse_pick(self, text: str) -> PickSpec

class LLMUnavailable(Exception): ...

class OllamaClient:
    def __init__(self, model: str, base_url: str = "http://localhost:11434"): ...
    # Uses `ollama` Python package (optional dep) or plain httpx call to /api/generate.
    # Raises LLMUnavailable on connection errors or 404 (model not pulled).

class StubLLMClient:
    """Used in tests. Returns canned prose and deterministic PickSpec."""

def get_llm_client() -> LLMClient:
    """Factory. Reads SBX_OLLAMA_MODEL, SBX_OLLAMA_URL. Returns OllamaClient or
       StubLLMClient when SBX_USE_MOCKS=1."""
```

System prompt for `phrase()` includes the rule:
> *"Use ONLY the numeric facts provided. If the user asks about a number you weren't given, say 'I don't have that number.' Do not invent percentages, odds, or ratios."*

### 6.6 `sbx/qa/sanitizer.py`

```python
@dataclass
class SanitizeResult:
    prose: str
    flagged: list[str]
    discarded: bool           # True if we gave up and recommend falling back

def sanitize(prose: str, numeric_facts: dict) -> SanitizeResult
```

Regexes scanned:
- Percentages: `\b[+-]?\d+(?:\.\d+)?%`
- Signed odds: `(?<![\d.])[-+]\d{2,}(?!\d)`
- Ratios: `\b\d+/\d+\b`
- Unit stakes: `\b\d+(?:\.\d+)?u\b`
- Bare decimals: `\b\d+\.\d{1,3}\b`

Exclusions:
- Years 1900–2100
- `YYYY-MM-DD` dates
- Times `H:MM ?(AM|PM)?`
- Small bare integers (1–99) — passed through

Decision rules:
- Any flagged token → replace with `⟨?⟩`.
- If `len(flagged) > 3` OR any flagged token has `%` or starts with `+`/`-` → set `discarded=True`, caller falls back to structured-only output.

### 6.7 `sbx/reporting/qa_formatter.py`

```python
def format_qa_text(answer: QAAnswer, prose_result: SanitizeResult | None) -> str
def format_qa_json(answer: QAAnswer, prose_result: SanitizeResult | None) -> str
```

Text format:
```
======================================================================
  PICK #123  NYY @ BOS — Moneyline (NYY)
======================================================================
  Price: -150   Model: 52.3%   Market: 44.6%
  Edge: +7.7%   EV: +15.4%
  Tier: High    Suggested: 2.0u
  Graded: HIT   Last-30d market hit rate: 7/10 (70%)
----------------------------------------------------------------------
  [LLM prose here — sanitized, possibly with ⟨?⟩ markers]
----------------------------------------------------------------------
  [optional degrade banner]
======================================================================
```

JSON format mirrors the `QAAnswer` dataclass + `prose` field (or `null` if degraded).

### 6.8 CLI additions in `sbx/cli/app.py`

```python
@app.command("ask")
def ask_cmd(
    target: str,                          # rec-id or free-form question
    json_out: bool = typer.Option(False, "--json"),
): ...

@app.command("ask-external")
def ask_external_cmd(
    text: str | None = typer.Argument(None),
    game: str | None = typer.Option(None),
    market: str | None = typer.Option(None),
    side: str | None = typer.Option(None),
    price: int | None = typer.Option(None),
    stake: float | None = typer.Option(None),
    json_out: bool = typer.Option(False, "--json"),
): ...

@app.command("chat")
def chat_cmd(
    date_: date | None = typer.Option(None, "--date"),
): ...
```

Chat REPL commands: `/pick <id>`, `/external`, `/history`, `/quit`.

---

## 7. Data flow

### 7.1 `sbx ask <rec-id>`
```
parse arg as int
  → retriever.load_pick_context(rec_id)
  → verdict.build_answer_from_pick(ctx, question=None)
  → llm.phrase(answer) → prose  (or None on LLMUnavailable)
  → sanitizer.sanitize(prose, answer.numeric_facts) if prose
  → qa_formatter.format_qa_text(answer, sanitize_result)
  → print
```

### 7.2 `sbx ask "<question>"`
```
  → retriever.load_picks_for_question(question, today)
  → if empty: print "no matches; open picks today:" + list
  → else: for each ctx: build_answer_from_pick(ctx, question) → QAAnswer
  → phrase + sanitize per answer, concatenated
  → format_qa_text
```

### 7.3 `sbx ask-external`
```
if flags present:
    spec = parse_structured(flags)
else:
    result = parse_freeform(text, llm)
    if result.ambiguities: print extracted spec + confirm prompt (y/n)
    spec = result.spec
  → evaluator.evaluate_external(spec, today)
  → verdict.build_answer_from_external(ext_verdict)
  → phrase + sanitize
  → format_qa_text
```

### 7.4 `sbx chat`
```
history: list[tuple[str,str]] = []   # capped at 6
open_ctx: PickContext | None = None

loop:
    user_input = prompt("> ")
    handle slash commands (/pick, /external, /history, /quit)
    else:
        if open_ctx and question refers to "this pick": reuse open_ctx
        else: load_picks_for_question(user_input, today)
        → build → phrase(answer, history=history) → sanitize → format
        → print
        history.append((user_input, prose or "[structured]"))
        if len(history) > 6: history.pop(0)
```

---

## 8. Error handling + graceful degrade

| Failure | Behavior |
|---|---|
| Ollama not reachable | `phrase()` raises `LLMUnavailable` → formatter prints structured block + `⚠ LLM unavailable; showing raw context.` |
| Model not pulled (Ollama returns 404) | Same degrade path; banner names missing model: `⚠ Model 'llama3.1:8b' not found. Run 'ollama pull llama3.1:8b'.` |
| `parse_freeform` returns malformed JSON | Catch; print best-effort PickSpec; prompt user to supply `--game/--market/--side/--price` |
| Freeform pick has no game match | Print spec + "no game found for <today> matching '<hint>'. Known today: [list]." |
| Question matches no picks | Print "no picks matching '<keywords>'. Open picks today: [list]." |
| Sanitizer discards prose | Banner + structured block (`⚠ LLM response contained unverifiable numbers; discarded.`) |
| Chat REPL `KeyboardInterrupt` / EOF | Clean exit with newline |

---

## 9. Configuration

New env vars:
- `SBX_OLLAMA_MODEL` (default: `llama3.1:8b`)
- `SBX_OLLAMA_URL` (default: `http://localhost:11434`)
- `SBX_OLLAMA_TIMEOUT_S` (default: `30`)

Existing `SBX_USE_MOCKS=1` causes `get_llm_client()` to return `StubLLMClient`. This is what CI runs under.

---

## 10. Testing

### 10.1 Unit (no Ollama, fast)
- `test_retriever.py` — load_pick_context happy path, graded/ungraded, missing calibration bin; load_picks_for_question keyword match + fallback to today's open picks.
- `test_external_parser_structured.py` — valid flags, missing price defaults to -110, market aliases.
- `test_external_evaluator.py` — take/pass/fade boundaries, counter-suggestion filter.
- `test_verdict_builder.py` — numeric_facts shape, talking_points for each action, feature flattening.
- `test_sanitizer.py` — clean prose passes, one fake number flagged, three fake numbers → discarded, fake edge → discarded, exclusions (years/dates/times/small ints) pass.
- `test_qa_formatter.py` — text layout, JSON schema, degrade banner, `⟨?⟩` markers in output.

### 10.2 Contract (StubLLMClient, no live Ollama)
- `test_qa_ask_internal_contract.py` — full `ask <rec-id>` pipeline with stub; assert numbers in output match numeric_facts exactly.
- `test_qa_ask_external_structured.py` — structured flags path.
- `test_qa_ask_external_freeform.py` — stub `parse_pick` returns deterministic PickSpec.
- `test_qa_graceful_degrade.py` — stub raises `LLMUnavailable` → structured-only output + banner.
- `test_qa_sanitizer_discards.py` — stub returns prose with fake edge → formatter emits structured-only banner.

### 10.3 Integration (`pytest.mark.integration`)
- `test_ask_cli_end_to_end.py` — seed DB via existing pipelines, invoke `sbx ask <rec-id>` via `CliRunner`, assert exit 0 and structured block present.
- `test_ask_external_cli_end_to_end.py` — same, structured flags path.
- `test_chat_repl_smoke.py` — pipe `/pick 1\n/quit\n` via `CliRunner.invoke(..., input=...)`, assert no exception and exit 0.

### 10.4 Manual eyeball (documented in plan, not automated)
- Start `ollama serve`, `ollama pull llama3.1:8b`
- `sbx ask 1`, `sbx ask "how's moneyline doing?"`, `sbx ask-external "Yankees ML -150 2u"`, `sbx chat`
- `ollama stop` → verify degrade path works

---

## 11. Out of scope (deferred to later waves)

- Embedding/vector retrieval for semantic pick search
- Anthropic/OpenAI fallback when Ollama unavailable
- Parlay-specific Q&A (`sbx ask-parlay <id>`) — reuses same pipeline but needs its own retriever; small follow-up
- Drift alerting via chat (`/drift`)
- Session history persistence
- Markdown export

---

## 12. Open questions (to resolve during planning)

- Exact prompt template for `phrase()` — iterate during Task 1 of the plan
- Game-hint fuzzy match heuristic: team abbreviation lookup table vs. `difflib.get_close_matches` — lean toward the first for determinism
- Whether sanitizer should apply to `parse_pick` output — probably yes, but the parser's output is already structured fields so less room for mischief
