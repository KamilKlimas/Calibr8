# src/winprob/AGENTS.md

Rules for `src/winprob/`. The root `AGENTS.md` applies in full. Before changing adapters, the schema, `seq/`, `report/` or the CLI, or `api/`, read `src/winprob/.claude/skills/backend-patterns/SKILL.md` and its `reference.md`. The reference holds the known domain pitfalls and the invariants of `seq/`, attribution, `report/` and the HTTP API; they are not repeated here.

## Dependency direction

```
adapters -> core <- corpus, eval, seq, report, cli, api
```

- `core/` never imports adapters, `seq/`, `eval/`, `report/`, `cli/` or `torch`. From the project, `core/attribution.py` imports only `core/events`.
- Adapters import `core/` and `errors`. The core never imports adapters.
- The core takes data, never data producers:
  - Attribution receives snapshots with a ready `win_prob` column, not a model.
  - `report/build.py` receives a predictor through the `WinProbModel` protocol, a ready `ModelProvenance` and a threshold. It never imports `torch`, and its tests run on a fake.
- The CLI imports lazily inside handlers, so `winprob --help` does not load torch.
- No import cycles. Inside `adapters/cs2/`, imports go one way: `constants -> frames -> validation/rounds -> snapshots/event_log/teams -> adapter`.

## Ports (`core/ports.py`)

- `ParsedGame` (frozen dataclass) holds `snapshots`, `events` and `metadata`. `__post_init__` enforces that metadata rounds equal snapshot rounds and that every event actor and victim is a known player. A violation raises `EngineError`, because it is an adapter bug, not a user error.
- `MatchAdapter` (Protocol, runtime_checkable): `parse(source: str, match_id: int, game_id: int) -> ParsedGame`. `source` is a demo path (CS2) or a match uuid (Valorant).
- `WinProbModel` (Protocol, runtime_checkable): `predict_round(round_df) -> np.ndarray`, one probability per snapshot in `r_step_idx` order. Implemented by `FoldPredictor` (`seq/inference.py`) and `BaselineModel` (`eval/baseline.py`).
- Adapters satisfy the protocols structurally, without inheritance. `parse_demo` and `parse_match` remain as entry points for golden and adapter unit tests.
- Pyright runs in CI and checks the full protocol signatures statically. `isinstance` on a runtime_checkable protocol checks method names only, so it is a smoke test, not the contract check.
- `core/`, `report/` and `api/` are type-checked in strict mode: annotate empty containers (`list[Round] = []`) and convert pandas or numpy scalars at the boundary (`float(...)`, `int(...)`). Never silence an error with `# type: ignore` or `cast` when a narrowing `assert isinstance(...)` or a real annotation can fix it.

## Canonical schema

### `RoundSnapshot` (`core/state.py`): one step of one round

- `id_match` is the series and the anti-leakage split unit. `(id_game, id_round)` is the round key.
- `id_round` is the scoreboard round number. Gaps mean a rejected round.
- `r_step_idx` runs 0..n-1 without gaps and is the only strict order inside a round.
- `r_sec == round_time_ms // 1000`, enforced by the validator. CS2 time runs from `round_freeze_end`.
- `eq_value_att/def` counts the equipment of alive players only. `health_att/def` is collected but is not a model feature.
- The snapshot at an event's timestamp describes the state after the event. The state before is step `r_step_idx - 1`.
- There is no player or team field, by design.
- It keeps pydantic's default config (not frozen, no `extra="forbid"`), because it is built hundreds of thousands of times per corpus. Changing that needs a cost measurement first.

`FEATURE_COLUMNS`, where the order is a contract: `players_alive_att, players_alive_def, eq_value_att, eq_value_def, pre_plant_time_left, post_plant_time_left, objective_planted, r_sec`.

### `RoundEvent` (`core/events.py`)

- `EventType` is `KILL, PLANT, DEFUSE, EXPLODE, DEATH_NO_ACTOR`: canonical names, not parser names.
- `Side` is `ATTACKERS, DEFENDERS`: a role frame, never T/CT or Red/Blue.
- Player ids are `str` (CS2 steamid, Valorant puuid).
- The validator requires fields per type and ends with an unconditional `raise`, so a new event type needs its own validation branch.

### `GameMetadata` (`core/metadata.py`)

- It sits next to the schema, never inside it.
- It uses `extra="forbid"` and `frozen=True`, with rosters as `frozenset`.
- Team identity comes from roster continuity, not from names. `teams[0]` is the team that attacked first. A tie or a team change raises `TeamsUnresolved` instead of guessing.
- Valorant `team_id` is Riot's `Red`/`Blue`.

## Errors (`errors.py`)

```
WinprobError
├── InputRejected   the user's input is at fault
├── EngineError     engine or adapter bug, broken invariant
├── ArtifactError   bad or missing artifact; fail loud at startup
└── UpstreamUnavailable  an external data source refused or failed
```

- A new reason to reject input is a named `InputRejected` subclass, defined where it is raised (`NotADemo`, `TruncatedDemo`, `MatchStartMissing`, `TeamsUnresolved`, ...). A broken invariant is an `EngineError` subclass (`NoPlayersAlive`, `AnomalousEvents`, ...).
- `build_corpus` skips only `InputRejected`, and logs it. Any other exception stops the build. Callers catch the base class, so a new adapter anomaly needs no upstream change.
- A job that hits `UpstreamUnavailable` ends as `failed` with kind `upstream_unavailable`. Its message reaches the user, so it never carries the API key or the provider's response.
- A missing file is a plain `FileNotFoundError`, not `InputRejected`.
- A Rust parser panic reaches Python as `PanicException`, a `BaseException` subclass, so `except Exception` does not catch it.

## Code patterns

- New contract models (report, metadata, API models) use `ConfigDict(extra="forbid", frozen=True)`, plus `allow_inf_nan=False` when they carry floats from pandas. Sets inside frozen models are `frozenset`.
- Internal value objects use `@dataclass(frozen=True)`.
- Module constants are UPPER_CASE. A constant with a non-obvious reason gets a one-sentence docstring below it (`FIXED_FOLD`, `END_AGREEMENT_FLOOR`, `BALANCE_TOLERANCE`).
- Library code logs through `logging.getLogger(__name__)`, never `print`; the CLI may print summaries. Adapter log lines carry `[M:{match_id} G:{game_id}]`.
- One responsibility per module, short named functions. Production docstrings are one sentence about why, not what.
- Paths go only through `paths.py`. Overrides: `WINPROB_ROOT`, `WINPROB_DATA_DIR`, `WINPROB_DEMO_DIR`, `WINPROB_MODELS_DIR`, `WINPROB_VALORANT_MODELS_DIR`, `WINPROB_REPORTS_DIR`, `WINPROB_LOGS_DIR`, `WINPROB_RAW_MATCHES_DIR`, `WINPROB_UPLOADS_DIR`, `WINPROB_WEB_DIST_DIR`.

## CLI and games

- `GAMES` in `games.py` maps each game to its `GameDefaults` (manifest, sources, parquet paths, models dir, log name); `game_adapter` and `manifest_entries` give its adapter and manifest entries. The CLI and the API both use it, and it imports adapters lazily.
- Adding a game:
  1. Create `adapters/<game>/` with a class satisfying `MatchAdapter.parse(...) -> ParsedGame`.
  2. Emit only canonical snapshots, events and metadata in the attackers/defenders frame, with `id_round` equal to the scoreboard round number. Reject rounds that do not count.
  3. Make every input rejection a named `InputRejected` subclass.
  4. Add the name to `GameName` in `report/schema.py`, a `GAMES` entry with its branches in `game_adapter` and `manifest_entries`, a manifest and a models directory.
  5. Train its own in-domain artifacts, because a zero-shot model has no measured calibration on another game.
  6. Write a `docs/DECISIONS.md` entry: data source, contract, filter measurements.