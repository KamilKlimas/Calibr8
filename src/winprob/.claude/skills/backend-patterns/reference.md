# Backend reference

Every item below was found, measured and recorded in `docs/DECISIONS.md`. Without this knowledge, an agent reintroduces the bug.

## CS2 pitfalls (demoparser2)

### Types and identities

- `steamid` is `uint64` in ticks and `str` in events. Cast both to `str` before any `.isin`; otherwise the filter matches nothing and every state becomes 0v0. The class of bug is a silent filter that returns the right type with wrong data.
- `is_coach_team` takes the values `0/2/3`, not a bool, and coaches appear in `player_death`. The alive mask needs both `is_coach_team == 0` and `steamid in real_players`.
- Dead players keep `current_equip_value`, so economy is the sum over alive players only.
- In `player_death`, `user_steamid` is the victim. In `bomb_planted` and `bomb_defused`, it is the actor. Extract the actor explicitly per event type, never through a shared helper.

### Time and round numbering

- `TICKRATE = 64` is a constant verified with the bomb timer: `(explode - plant) / 40 ≈ 64`. A deviation fails loud.
  - The check samples only the first plant/explode pair in a demo. This is known debt, pinned by a test.
- Round time starts at `round_freeze_end`, not `round_start`; counting from `round_start` adds the ~20 s buy phase and makes the round clock run out early. Corpora and artifacts built before this switch are archived and not comparable (rule "Never mix artifacts from different corpora").
- Pre-match rounds (warmup, restarts) are cut at the last `round_announce_match_start`. A split demo (`-p2`) without that marker is rejected with `MatchStartMissing`.
- `id_round` counts decided rounds only. An aborted round without a winner is a named rejection and does not shift the numbering.

### Rejected rounds and event sampling

- A whole round is rejected when any of these holds:
  - it lasts longer than `115 + 40 + 5` s of play;
  - the alive count is not monotonic (a reconnect);
  - a death has no victim (an engine artifact);
  - a death happens at step 0 (a round restart).
- The snapshot at an event's tick is the state after the event. Events are sampled alongside the one-second grid.

### Bad files

- A truncated demo parses without error. The header check catches it: the magic bytes `PBDEMS2\0` plus a file-info offset that must fall inside the file (in the corpus it is always `size - 18`).
- A non-demo file makes the parser raise a bare `Exception`, which the adapter wraps in `DemoUnreadable`.

### pandas and resources

- pandas 3 turns `StrEnum` members into plain `str` in `Series.map`. An `is` comparison then fails silently, and `==` hides the bug. Side maps rebuild real `Side` members, and the test checks object identity, not equality.
- Resources: one parse of the largest demo peaks at about 2x the file size in memory (~1.4 GiB). A parse takes a few seconds per demo.

## Valorant pitfalls (HenrikDev API)

- The official Riot API is not an option: developer keys give no VALORANT access.
- The source is the HenrikDev API with a Basic key (30 req/min). VLR data has no intra-round timeline.
- The round end is not in the data. It is derived (`resolve_round_end`), and kills logged after it are cut.
- Revives break the CS2 invariant of a monotonic alive count. The alive count is reconstructed, but this remains an irremovable model limit.
- `eq_value` means something different in Valorant, because abilities cost credits.
- Riot rounds count from 0 and `id_round` counts from 1. The shift is handled in exactly one place (`RoundContext`).
- Known fragility: the adapter assumes stats for every player in every round, and a missing entry gives a bare `KeyError`. This has not been observed in the corpus.

## Comparing games

- Report every cross-game metric twice, labelled: once on the full set and once without 5v5 snapshots.
- The share of 5v5 states differs strongly between the games, so full-set numbers measure the dataset composition, not model quality.

## Artifacts and inference

### Model and training

- `SequenceModel` is `nn.LSTM(input_size=8, hidden_size=64, num_layers=1, batch_first=True, bidirectional=False)` plus a linear head per step. It outputs logits; the sigmoid is applied only at inference.
- Causality is enforced by a test with two assertions:
  - changing features at steps > t does not change logits at steps <= t;
  - it does change logits at steps > t, which guards against a vacuous pass.
- Training details:
  - masked `BCEWithLogitsLoss`, so padding never enters the loss;
  - Adam with `lr=1e-3`;
  - a fixed 30 epochs, with no early stopping; the in-loop "validation" is the test fold and must never drive a choice;
  - `set_seed(seed + fold_idx)` at the start of each fold;
  - `StandardScaler` fit on the training fold only.

### Calibration

- One temperature per fold, cross-fitted on the logits of the other folds, so fold `i` never contributes labels to `T[i]`.
- Inference computes `p = sigmoid(logit / T)` and reads `meta["temperature"]`, deliberately not `.get(..., 1.0)`.

### The artifact file

- `fold_k.pt` holds `state_dict`, the scaler as plain lists (`mean_`, `scale_`), and `meta` with `feature_columns`, `test_match_ids`, `hidden_size`, `num_layers`, `n_rows` and `temperature`.
- It loads with `weights_only=True`, so a numpy array in it will fail at load time.
- Rebuild the architecture from the saved feature list.

### Guards and helpers

- Inference guards:
  - `n_rows` must equal the corpus row count (a dataset fingerprint);
  - an `id_match` duplicated across artifacts means stale files in `models/`;
  - each predict call handles exactly one round.
- `build_fold_index` and `holdout_folds` build the map from each match to the fold that did not train on it.

## Attribution invariants (`core/attribution.py`)

### Call order

`compute_event_wpa -> prepare_step_deltas -> compute_round_balance / compute_noise_floor -> build_contribution_table -> find_round_highlights / aggregate_player_totals`.

### Columns

- `delta_p` and `wpa` are two different columns:
  - `delta_p` is always present, in the attackers' frame;
  - `wpa` is present only when the event has an actor, and its sign follows the actor's side.
- `EXPLODE` has no actor, because the planter was credited at `PLANT`.

### Round balance

- `Σ delta_p(events) + drift = p_last - p_first`. This is the only correctness test attribution can have. The residual is exactly 0, and the report raises `EngineError` above `1e-9`.
- Simultaneous events split `Δp` equally, because only that preserves the balance.
- The victim's value is `-|delta_p|`. A teamkill penalises only the killer.
- About half of the curve's movement belongs to no event (drift: clock, rotations, positioning). That is expected.

### Event ids

- `event_id` is positional within one `compute_event_wpa` call. Use one call per report, and never join `event_id` across reports.

## Report invariants (`report/`)

### Contract

- `report/schema.py` is the source of truth for the fields, and `web/openapi.json` is generated from it. Read the fields there; they are not copied here.
- Models use `extra="forbid"`, `frozen=True` and `allow_inf_nan=False`. Without the last one, a NaN from pandas would serialise as `null`.
- A report covers one game (`id_game`), never a series. Its primary frame is P(attackers win); `p_by_team` and `delta_p_by_team` mirror it per team, computed in `core/perspective.py`, so the frontend never computes `1 - p`.
- `id_round` is >= 1 and in game order; gaps are allowed. `curve` indices run 0..n-1 without gaps.
- `highlights` hold `event_id` references, not copies.
- `ReportEvent.wpa` is set if and only if `actor_side` is set.
- A report is always built by parsing, corpus games included, because the corpus has no team metadata. The corpus decides routing only.

### Routing

- A corpus game goes to its out-of-fold model. Any other game goes to `FIXED_FOLD = 0`. Identity decides the route, not the endpoint.
- Rejected alternatives:
  - averaging the 5 folds, because a linear pool of calibrated forecasts is not calibrated (Ranjan & Gneiting 2010);
  - a model trained on everything, because no data would be left to fit an honest temperature.
- An uploaded CS2 file is identified by its sha256 against `data/demo_hashes.csv` (`winprob build-demo-hashes`); a missing or stale table stops startup. A changed byte makes a file a new game. A Valorant uuid is checked against the manifest.

### Serving stats

- They are computed once per game at startup from the corpus, never from the analysed game.
- The threshold is the 0.95 quantile of `|Δp|` on event-free steps, over pooled out-of-fold corpus curves.
- Each fold's calibration is measured on its own test matches.
- A fold without test matches raises `ArtifactError`.
- The threshold contains model noise and honest passage of time, so it is never "noise".

### Sanity

- `END_AGREEMENT_FLOOR = 0.80`. Real games score well above it, while a flipped attackers frame would score near zero.

## HTTP API contract

The app structure, the corpus report endpoint, the job store, the job runner, the CS2 and Valorant job endpoints, the job status and report endpoints, the expiry and clean-up of jobs and uploads, the static frontend and the container setup (`Dockerfile`, `compose.yaml`) exist.

### App structure

- `src/winprob/api/app.py` holds the app factory and a router prefixed `/api`, with `/api/ping`.
- `create_app(load, games)` takes the loader and the registry, so tests run on a fake loader; uvicorn runs it with `--factory`.
- A `lifespan` hook calls `load_game` once per game in `GAMES` before the first request: it reads the corpus, then keeps the `FoldRouter` and `ServingStats` in `app.state.games`. Any loading error stops startup.
- Server dependencies are the `api` extra (`fastapi`, `uvicorn`); the `dev` group includes `winprob[api]` and `httpx2` for `TestClient`.

### Endpoints

- `GET /api/games/{game}/{game_id}/report` (exists): a corpus game from the manifest, re-parsed and routed out of fold, through the same steps as `export-report`, including `check_end_agreement` (`ImplausibleReport`, an `EngineError`, becomes 500). `game` is `GameName`, so an unknown game is 422; a `game_id` outside the manifest is 404 before anything is parsed. It is a plain `def` that waits for its parse in the job pool, inside the 2-parse limit.
- `POST /api/jobs/cs2`:
  - the raw file as the request body, not multipart, because FastAPI reads a whole multipart body before the handler runs;
  - written to disk in chunks and hashed on the way;
  - 1 GiB limit: above it, stop reading, return 413 and delete the partial file;
  - saved as `uuid4().hex + ".dem"` in `WINPROB_UPLOADS_DIR`, never under the client filename (path traversal);
  - returns 202 with the job in state `pending`.
- `POST /api/jobs/valorant`:
  - body `{match_id}`, returns 202;
  - without a Henrik key it returns 503 immediately, but the server still starts.
- `GET /api/jobs/{id}`: the job status. Returns 200 for `failed` as well.
- `GET /api/jobs/{id}/report`: the report. Returns 404 unless the job is `done`.
- Both submit endpoints pass `source` and the registry adapter to one shared runner.

### Job model

- A job is a union discriminated by `status`:
  - `pending` (`job_id`, `game`, `created_at`)
  - `running` (adds `started_at`)
  - `done` (adds `finished_at`)
  - `failed` (adds `finished_at`, `kind`, `reason`)
- Transitions only move forward, and `done` and `failed` are terminal.
- The report exists if and only if the status is `done`, and it is not part of the job object.
- `failed.kind` is one of:
  - `input_rejected`: caught by the `InputRejected` base class; `reason` is the exception message.
  - `upstream_unavailable`: the Valorant source refused or failed (`UpstreamUnavailable`, a `WinprobError` subclass); `reason` is the exception's message, which never carries the key or the provider's response.
  - `internal`: everything else. The stack trace goes to the log with the job id, and the user gets a generic `reason`.
- The runner also handles `PanicException`, which is a `BaseException`; otherwise the job stays `running` forever.

### HTTP codes

| Code | When |
|---|---|
| 202 | submit |
| 200 | status, including `failed` |
| 404 | unknown or expired id |
| 413 | file too large |
| 422 | bad match id (pydantic) |
| 503 | Valorant without a key |
| 500 | only for a failure of the API layer itself |

### Concurrency and cleanup

- The job store is an in-memory dict behind a `threading.Lock`; each write replaces the whole immutable job object.
- Run exactly one uvicorn worker (`--workers 1`, set in compose). A restart loses jobs, and clients get 404 and resubmit.
- At most 2 parses run in parallel, because of memory. Every parse goes through this pool, corpus reports included.
- Jobs run in threads. `demoparser2` holds the GIL during its long calls, so the server stalls briefly when a parse starts; the accepted limit and its measurement are in `docs/DECISIONS.md`. `tests/probes/probe_api_latency.py` repeats the measurement. Measure again before raising the number of parallel parses.
- The upload is deleted when its job reaches a terminal state. Finished jobs expire after 1 h and then return 404. The uploads directory is cleared at startup.
- Blocking endpoints are plain `def`, which FastAPI runs in its thread pool. An `async def` with blocking code would block the event loop.

### Valorant fetch

- `HenrikMatchSource.ensure_cached` in `adapters/valorant/fetch.py` downloads one match into `RAW_MATCHES_DIR`, and `ValorantAdapter` then reads that file.
- A cached match is never fetched twice. The file is written under a temporary name and renamed, because a half-written cache file would be trusted forever.
- The request carries only the match id; the region is fixed to the corpus region (`CORPUS_REGION`), the only one with measured calibration.
- Only `Standard` matches are accepted, because the adapter assumes the standard side switch.
- An unknown match is `MatchNotFound` (`InputRejected`). A refused key, a rate limit, a network failure or an unreadable answer is `UpstreamUnavailable`.
- `match_id` is a `UUID`, so a request cannot choose another path and every spelling reaches its manifest entry, which keeps a corpus match out of the folds that trained on it.

### Frontend and deployment

- Development uses the Vite proxy (`/api/*` to `localhost:8000`), which is why the root rule against CORS costs nothing.
- Production layout A (exists): FastAPI serves the built `web/dist` (`WINPROB_WEB_DIST_DIR`) as static files with `StaticFiles(html=True)` at `/`, only when that directory exists. One container, one upload limit in code. Nginx was rejected.
- Invariants:
  - the static mount is added after the `/api` router, because a mount at `/` shadows every route added after it;
  - one uvicorn worker, set in `compose.yaml`, because the job store is in memory;
  - the last route of the `/api` router is a catch-all that answers an unknown path with 404 for every method (and a known path with the wrong method with 405), because otherwise a POST to an unknown path falls through to the static mount and answers 405.
- The image holds no data. The `bundle` service runs `winprob fetch-bundle` into named volumes (`data`, `models`, `models_valorant`), and `api` mounts them read-only and starts only after `bundle` exits successfully. The Valorant match cache and uploads are writable named volumes (not tmpfs, which would count against container memory). The image creates every volume directory owned by uid 1000, so a fresh volume inherits that owner. The port is published on loopback only. The key comes from an optional `env_file`. `docker compose config` prints its values, so never run it in the repo.

### Release bundle (`bundle.py`)

- The archive mirrors the install roots (`data/`, `models/`, `models_valorant/`). A member outside them, with `..`, absolute or with a drive letter, is refused before anything is written.
- `BUNDLE_SHA256` pins the archive, so models and corpora arrive as one unit (rule "Never mix artifacts from different corpora"). A wrong checksum installs nothing.
- A marker file in the data volume holds the installed checksum: the same checksum skips the download, a new one reinstalls. Without a marker, any existing file in the roots stops the install, so a local corpus is never overwritten.
- Events are published through `pseudonymize_players`; showcase reports through `anonymize_report`, which keeps names only for CS2 professionals.
- `corpus_report` serves the stored showcase only when parsing raises `FileNotFoundError`; with the demo or match JSON present it parses as before. `load_showcase` stops startup when a showcase was scored by other artifacts than the ones served.
- What was verified in the container, and what was not, is in "State" in the root `AGENTS.md`.