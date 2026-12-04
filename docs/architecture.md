# Architecture

Calibr8 (technical name `winprob`) computes, for every moment of a round in a tactical FPS, a calibrated probability that the attacking side wins. It then attributes the movements of that curve to in-game events and players. This document describes the shape of the code. The reasoning behind each decision, with rejected alternatives and measurements, is kept in a decision log that will be published with the deployment.

## Layers

```
adapters/cs2/       (.dem demos)   ──┐
adapters/valorant/  (match JSON)   ──┴──►  core/  canonical schema · ports · objective clock · attribution
                                               ▲
                                               │ depends on
                 corpus.py · eval/ · seq/ · report/ · cli/ · api/
```

Adapters know the game; the core does not. Consumers depend on the core and reach adapters only through a registry of games.

### Dependency rules

- `core/` imports no adapter, `seq/`, `eval/`, `report/`, `cli/` or `torch`.
- The core takes data, never data producers:
  - attribution receives snapshots that already carry a probability column;
  - report assembly receives a predictor through a protocol, so it never imports `torch`.
- The CLI imports heavy modules lazily, inside command handlers.
- There are no import cycles.

## Ports (`core/ports.py`)

| Port | Kind | Contract |
|---|---|---|
| `ParsedGame` | frozen dataclass | snapshots, events, metadata; checks that metadata rounds equal snapshot rounds and that every event participant is a known player |
| `MatchAdapter` | Protocol | `parse(source, match_id, game_id) -> ParsedGame`; `source` is a demo path (CS2) or a match uuid (Valorant) |
| `WinProbModel` | Protocol | `predict_round(round_df) -> ndarray`, one probability per step; implemented by the LSTM fold predictor and by the baseline |

Adapters satisfy the protocols structurally. Pyright in CI checks their signatures against the protocols; the runtime `isinstance` check sees method names only.

## Canonical data model

### `RoundSnapshot`: one step of one round

| Field | Meaning |
|---|---|
| `id_match` | series (BO1/BO3); the unit of the anti-leakage split |
| `id_game` | one map (one demo); with `id_round`, the round key |
| `id_round` | scoreboard round number; gaps mean a rejected round |
| `round_time_ms`, `r_sec` | round clock (CS2: from the end of freeze time); `r_sec = round_time_ms // 1000` |
| `r_step_idx` | step index 0..n-1 without gaps; the only strict order in a round |
| `players_alive_att/def` | alive players per side (feature) |
| `eq_value_att/def` | equipment value of alive players only (feature) |
| `pre_plant_time_left`, `post_plant_time_left`, `objective_planted` | objective clock (features) |
| `health_att/def` | collected, not a feature |
| `attackers_won` | label |

- The model features, in contract order, are: `players_alive_att, players_alive_def, eq_value_att, eq_value_def, pre_plant_time_left, post_plant_time_left, objective_planted, r_sec`.
- The schema has no player or team field, so the model cannot learn who is playing.
- A snapshot taken at an event's timestamp describes the state after the event.

### `RoundEvent`

- Event types: `KILL`, `PLANT`, `DEFUSE`, `EXPLODE`, `DEATH_NO_ACTOR`. Sides: `ATTACKERS`, `DEFENDERS`.
- Both vocabularies are canonical. Game-specific names (T/CT, Red/Blue, parser event names) stay in the adapters.
- Required fields depend on the event type, and the validator enforces them.

### `GameMetadata`

- Teams, players and the per-round attacking team and roster. It sits next to the schema, never inside it, and is immutable.
- Team identity comes from roster continuity, never from names. The first team listed is the one that attacked first.

## Errors

```
WinprobError
├── InputRejected   the user's input is at fault (named subclass per reason)
├── EngineError     broken invariant or adapter bug
└── ArtifactError   bad or missing model artifact
```

- Corpus building skips rejected inputs and stops on everything else.
- The planned API maps `InputRejected` to a failed job with the reason shown to the user, and everything else to an internal error.

## Data flow

```
raw data (local only): CS2 demos | Valorant match JSONs + manifest
  └─ winprob build-manifest           CS2 manifest (append-only ids)
  └─ winprob build-dataset --game G   adapter.parse per entry -> snapshots, events, rosters (parquet)
  └─ winprob train                    5 LSTM folds + per-fold temperature + baseline
  └─ winprob evaluate-oof             out-of-fold metrics and reliability plots (full / 5v5 / without 5v5)
  └─ winprob export-report --game G --game-id N
                                      route to fold -> parse -> predict -> attribute -> sanity -> report JSON
```

## Model

- A unidirectional single-layer LSTM with a per-step head, trained with a masked binary cross-entropy for a fixed number of epochs.
- Unidirectional is a causality requirement: the prediction at time t uses only data up to t. A test enforces it.
- Calibration is temperature scaling, one temperature per fold, fitted on the other folds' logits.
- Evaluation is `GroupKFold` by match with out-of-fold predictions. Metrics: log loss, Brier score with Murphy decomposition, reliability diagrams; AUC is auxiliary. The baseline is an empirical man-advantage table on the same folds.
- Model artifacts store weights, the scaler as plain numbers, and metadata (feature names, test matches, dataset fingerprint, temperature). They load without executing code.

## Attribution

- Each event gets `delta_p`, the change of the attackers' win probability across the event. If the event has an actor, it also gets `wpa`, the same change signed by the actor's side.
- Movement on steps without events is drift: clock, rotations, positioning.
- For every round, the event deltas plus drift equal the total curve change, exactly. This balance is the attribution's correctness check.
- Attribution measures association, not causation.

## Report and serving

- A report covers one game and expresses every probability as P(attackers win). The UI translates roles into team names using each round's attacking team.
- Routing:
  - a corpus game is scored by the fold that never saw it in training;
  - any other game is scored by fold 0, fixed by rule rather than chosen by metrics;
  - folds are never averaged.
- Serving statistics are computed once per game from the corpus at startup:
  - the highlight threshold (a significance threshold on curve movement);
  - each fold's own calibration.
- A sanity check refuses to write a report whose curves mostly end on the losing side.

## Report history and integration (Stage I)

The self-describing report (`schema_version` 2 with `source`, `created_at` and `model.artifact_id`) and `GET /api/games/{game}/model` exist, and so does the browser history in Calibr8 (history tab, export, import, storage status). The Docker part of the Stage I done criterion is still to be checked in the container. The steps are in `docs/plan.md`, Stage I.

- The engine is a stateless service: input in, report out.
  - It has no accounts, sessions or persistent history.
  - The in-memory job store with a TTL stays as it is.
- A report describes itself:
  - `schema_version` gives its shape;
  - `model.artifact_id` names the artifacts that scored it;
  - `source` names the input;
  - `created_at` gives the time.

  A stored report can therefore be checked against the current model without rerunning the model; the current `artifact_id` comes from `GET /api/games/{game}/model`. This follows the rule against mixing artifacts from different corpora.
- The Calibr8 frontend keeps history behind a `HistoryStore` port (`list`, `get`, `save`, `remove`). The implementation is IndexedDB, bound to the page's origin. Reopening a stored report renders it and makes no API call.
- An external application with accounts integrates over HTTP:
  - it submits a job, polls it and stores the returned report with its own `user_id`;
  - it never imports the `winprob` package, because the package would then have to repeat fold routing and serving and could drift from it (training–serving skew);
  - when deployed behind such an application, the engine is reachable only on the internal network, so end users never call it and no CORS is needed (the repository's `compose.yaml` publishes port 8000 for Calibr8 itself, on the loopback interface only).
- The export file is the migration path into such an application. Its entries are the external history table without `user_id`.

## Production layout (Phase 6)

- A single container: FastAPI serves the API under `/api` and the built React app (`web/dist`) as static files at `/`. The static mount comes after the API router and exists only when the build directory exists; development uses the Vite proxy instead.
- One worker, an in-memory job store, and a bounded parse pool.
- The image is built in stages (locked Python dependencies with CPU-only torch on Linux, the web build, a slim runtime as a non-root user with a healthcheck on `/api/ping`) and contains no data.
- `compose.yaml` runs one service and publishes port 8000 on the loopback interface only, because the app has no authentication and anyone who could reach it could upload 1 GiB files and spend the Henrik key's quota. Corpora, models and demos are mounted read-only from the host, the Valorant match cache is mounted writable, and the Henrik key comes from an optional `.env`.
  - Uploads live in a named volume, not in RAM: a queued upload waits on disk for its job, and a tmpfs would count against the container's memory on top of two parses. The volume needs no persistence, because the directory is emptied at startup. The image creates `/app/uploads` owned by the app user (uid 1000), and Docker copies that ownership into a fresh volume.
  - Every host bind mount is declared with `create_host_path: false`, so a missing `./data`, `./models`, `./models_valorant`, `./demo` or `./data/raw/matches` fails `docker compose up` instead of silently creating an empty directory owned by root.
  - On a Linux host, `data/raw/matches` must be writable by uid 1000, because the container runs as that user and caches fetched Valorant matches there. Docker Desktop on Windows needs no such step.
- Not yet verified: a clean `docker compose up` run from scratch (the last step of Stage H in `plan.md`).
- See `spec.md` for the API contract.