# Specification

What Calibr8 takes in, what it returns, and how to read the result. Items marked **Planned** do not exist yet.

## Inputs

| Game | Input | Available |
|---|---|---|
| CS2 | `.dem` demo | corpus games through the CLI; upload from the browser or the API, up to 1 GiB |
| Valorant | match id (uuid) | corpus games through the CLI; fetch by match id from the HenrikDev API, cached locally, from the browser or the API |

## Output: the report (one game)

`p` and `delta_p` are in the attackers' frame, P(attackers win the round); the `*_by_team` fields mirror them per team.

### `Report`

| Field | Meaning |
|---|---|
| `schema_version` | `2` (version 1 is no longer emitted) |
| `game` | `"cs2"` or `"valorant"` |
| `source` | what was analysed, tagged by `kind`: `{kind: "cs2_demo", sha256}` (64 lowercase hex, the hash of the uploaded file, also when that demo is in the corpus), `{kind: "valorant_match", match_id}` or `{kind: "corpus", game_id}` (corpus report endpoint and `winprob export-report`) |
| `created_at` | UTC time the server built the report, ISO 8601 with `Z` |
| `model.artifact_id` | 16 lowercase hex characters naming the artifacts that scored the game: the first 16 characters of one sha256 digest fed, for that game, with every `fold_*.pt` in fold-number order, then the snapshots parquet, then the events parquet; each file's bytes are preceded by a frame of its file name (UTF-8, no directory), a zero byte and its length as 8 big-endian bytes. One id per game, computed once at startup; it changes when any fold, the snapshots or the events change |
| `model.fold` | fold that produced the curves |
| `model.routing` | `"out_of_fold"` (corpus game) or `"fixed_fold"` (any other game) |
| `model.temperature` | calibration temperature of that fold |
| `model.calibration` | `brier`, `logloss`, `reliability`, `rms_gap`, `n_rows` of that fold, measured on its own test matches; `rms_gap` = √`reliability`, the typical gap between forecast and observed frequency in probability units |
| `highlight_threshold` | `value` and `quantile` of the significance threshold for this game's corpus |
| `teams` | exactly two teams; the first attacked first |
| `players` | `{player_id: {name, team_id}}` |
| `rounds` | list of `Round` in game order |

### `Round`

| Field | Meaning |
|---|---|
| `id_round` | scoreboard round number, >= 1; gaps mean a rejected round |
| `attacking_team_id` | team on the attacking side in this round |
| `attackers_won` | outcome |
| `curve` | `[{r_step_idx, t_ms, p, p_by_team}]`, `r_step_idx` = 0..n-1 without gaps; `p_by_team` maps each `team_id` to its P(win): `p` for the attacking team, `1 - p` for the other |
| `events` | list of `ReportEvent` |
| `highlights` | `event_id`s whose movement exceeds the threshold (references, not copies) |

### `ReportEvent`

| Field | Meaning |
|---|---|
| `event_id` | unique within this report only |
| `r_step_idx`, `t_ms` | position on the curve |
| `event_type` | `KILL`, `PLANT`, `DEFUSE`, `EXPLODE`, `DEATH_NO_ACTOR` |
| `actor_id`, `victim_id`, `actor_side` | participants (presence depends on the type) |
| `delta_p` | change of P(attackers win) at this event |
| `wpa` | the same change signed by the actor's side; present if and only if `actor_side` is present |
| `delta_p_by_team` | the same change for each `team_id`: `delta_p` for the attacking team, `-delta_p` for the other |

### Invariants

- The models reject unknown fields, are immutable, and reject NaN and infinity.
- For every round, event `delta_p` values plus drift equal the curve's total change.
- `p_by_team` and `delta_p_by_team` have exactly the two `team_id`s, give the attacking team `p` and `delta_p` unchanged, and sum to 1 and 0.
- A report is written only if at least 80% of rounds end with the curve on the winner's side.

## CLI

| Command | Effect |
|---|---|
| `winprob build-manifest [--event NAME]` | append new CS2 demos to the manifest; existing ids never change |
| `winprob build-dataset --game cs2\|valorant` | build the canonical corpus (three parquets per game) |
| `winprob train` | train 5 LSTM folds, fit temperatures, fit the baseline |
| `winprob evaluate-oof` | out-of-fold metrics and reliability plots |
| `winprob export-report --game G --game-id N` | write `reports/report_<game>_<id>.json` for a corpus game |

Paths default to the project tree and can be overridden with the `WINPROB_*` environment variables.

## HTTP API

Every endpoint in the table below exists.

### Endpoints

| Method and path | Purpose | Responses |
|---|---|---|
| `GET /api/ping` | liveness | 200 `{"status": "ok"}` once startup has loaded every game |
| `GET /api/upload-limit` | the CS2 upload size limit, so a client can check before sending | 200 `{max_bytes, label}` |
| `GET /api/games/{game}/model` | the current `artifact_id` of that game's model | 200 `{game, artifact_id}`; 422 unknown game |
| `GET /api/games/{game}/{game_id}/report` | report of a corpus game, scored out of fold | 200 `Report`; 404 `game_id` not in the manifest; 422 unknown game or non-numeric id |
| `POST /api/jobs/cs2` | upload a demo as the raw request body (`application/octet-stream`) | 202 job `pending`; 413 above 1 GiB |
| `POST /api/jobs/valorant` | `{match_id}` | 202; 422 bad id; 503 when no API key is configured |
| `GET /api/jobs/{id}` | job status | 200 (also for `failed`); 404 unknown or expired |
| `GET /api/jobs/{id}/report` | the report | 200 when `done`; 404 otherwise |

### Jobs

- A job moves `pending → running → done | failed` and never moves back.
- A failed job carries `kind` and a `reason`:
  - `input_rejected`: the input is invalid, and the reason says why;
  - `upstream_unavailable`: the Valorant data source refused;
  - `internal`: a server-side error, shown with a generic reason.
- Finished jobs expire after 1 hour.

## Integration with an external application

For an application that has accounts and keeps the history on its side. The engine stays stateless: input in, report out. The browser history (IndexedDB) is stored in the viewer's browser. In Calibr8 the history tab, opening a saved report without a report request, removal, export, import and the storage status exist. The part of the Stage I done criterion that is checked in the Docker container is still to be verified. This section is the contract these follow, so that an external application can adopt the same shapes.

### Rules

- Talk to the engine over HTTP only. Never import the `winprob` package: the application would have to repeat fold routing and serving, and could drift from them (training-serving skew).
- When deployed behind such an external application (**Planned**; the repository's `compose.yaml` runs Calibr8 alone and publishes port 8000 on the loopback interface only), the engine is reachable only on that application's internal network. Those are server-to-server calls, so no CORS is needed and none is to be added. In Calibr8 itself the frontend and the API share one origin.
- The engine keeps no history and no accounts. Whatever the application wants to keep, it must fetch and store itself.

### Flow

| Step | Request | Response |
|---|---|---|
| 0. current model (optional) | `GET /api/games/{game}/model` | `{game, artifact_id}` |
| 1. submit, CS2 | `POST /api/jobs/cs2`, the raw demo as the body (`application/octet-stream`, up to 1 GiB) | 202 job `pending`; 413 above the limit |
| 1. submit, Valorant | `POST /api/jobs/valorant`, `{"match_id": "<uuid>"}` | 202 job `pending`; 422 bad id; 503 when no API key is configured |
| 2. poll | `GET /api/jobs/{id}` | 200 job (also for `failed`); 404 unknown or expired |
| 3. fetch | `GET /api/jobs/{id}/report` | 200 `Report` when `done`; 404 otherwise |

- A job is `{job_id, game, created_at, status}`; `running` adds `started_at`; `done` adds `started_at` and `finished_at`; `failed` adds `started_at`, `finished_at`, `kind` and `reason` (see Jobs).
- Poll until `status` is `done` or `failed`. Both are terminal. A `failed` job has no report; `kind` tells whether to retry: `upstream_unavailable` may be retried later, `input_rejected` must not be (the input is invalid), and `internal` is a server-side error, so do not retry blindly (retry at most a limited number of times, and report it if it persists). Retrying a CS2 job means uploading the demo again, because the server deletes the file once processing ends (or, for a job cancelled at shutdown, at the next startup). A Valorant `match_id` is stored in canonical form (lowercase hyphenated UUID), so a client that looks for a duplicate before submitting must normalize the id the same way.
- Expiry: a finished job (`done` or `failed`) is removed 1 hour after it finished, with its report, and every request for it then answers 404. The application must fetch the report and store it before that, and treat a 404 on a job it already saw as expired, not as a different error.
- `artifact_id` from step 0 is the model the engine would use now. It is the same value as `model.artifact_id` in a report produced now by this server (`winprob export-report` may use another `--models-dir`).

### History table

One row per stored report. The row is the browser history entry plus `user_id`.

| Column | Meaning |
|---|---|
| `user_id` | the application's own user; not part of the engine's contract and not in the export file |
| `id` | deterministic string `"{kind}:{sha256\|match_id\|game_id}@{artifact_id}"`, where `kind` is `source.kind` and the middle part is the `sha256` of a `cs2_demo`, the `match_id` of a `valorant_match` or the `game_id` of a `corpus` source |
| `game` | `"cs2"` or `"valorant"` |
| `source` | the report's `source`, unchanged |
| `artifact_id` | the report's `model.artifact_id` |
| `schema_version` | the report's `schema_version` |
| `created_at` | the report's `created_at`, set by the server |
| `saved_at` | when the application stored the entry, set by the application |
| `team_names` | optional; the two `teams[].name` of the report in report order, so a listing can name the match without reading `report`. The browser fills it into older entries of the supported `schema_version` when it upgrades its database; an import file may still lack it |
| `report` | the full `Report`; keep it apart from the metadata if listings should not read it |

- The uniqueness key is `(user_id, source, artifact_id)`. The same input under the same model is the same row, so saving twice is harmless. The same input under a new model is a new row.
- `id` carries the same two parts as the key. For `corpus` sources it does not name the game; `artifact_id` is per game, which keeps the ids of the two games apart.
- A row whose `artifact_id` differs from the current one (step 0) was scored by a previous model. Keep it and mark it; do not delete it silently. Equality of the two ids is the only comparison: the id says the artifacts changed, not by how much.
- A row with a `schema_version` the application does not know is kept and listed, but not rendered.

### Import format

The browser export (Stage I, I6) is one JSON file and is the migration path into such an application:

```
{"format_version": 1, "entries": [ <history entry without user_id>, ... ]}
```

- Each entry has the columns of the table above except `user_id`; the application adds its own.
- Import order. First check `format_version` and that `entries` is an array; if either fails, reject the whole file, because the envelope defines how entries are read.
- Then validate each entry's metadata and `schema_version`:
  - an entry with malformed metadata is skipped and reported;
  - an entry with an unknown `schema_version` is kept but not rendered;
  - an entry whose `(source, artifact_id)` pair already exists for that user is skipped.
- The browser import (implemented) also applies these rules to each entry:
  - `id` is recomputed from `source` and `artifact_id` and compared; a mismatch skips the entry;
  - `game` must match the source kind: `cs2_demo` requires `cs2`, `valorant_match` requires `valorant`, `corpus` accepts either;
  - for the supported `schema_version`, the entry's `game`, `source`, `artifact_id`, `schema_version` and `created_at` must equal the report's own fields; a mismatch skips the entry;
  - an entry whose `id` repeats an earlier entry in the same file is skipped and reported as a duplicate, separately from malformed entries and from entries already in the history;
  - `created_at` and `saved_at` must be ISO 8601 UTC with a trailing `Z` and a valid calendar date;
  - `team_names`, when present, must be a pair of strings and, for the supported `schema_version`, equal the report's `teams[].name` in order; an absent field is accepted;
  - a storage failure (quota exceeded, closed connection) aborts the import and reports how many entries were imported before it. It is not reported as invalid entries.
- The browser does not validate the report body again on import: the file is the user's own export, and the engine validated the body when it produced it. An external application must treat the import file as untrusted input. For an entry whose `schema_version` it knows, it should validate `report` against that version's `Report` schema from OpenAPI; an entry with an unknown version is kept and not rendered, as above. It should recompute `id` from `source` and `artifact_id` (or reject a mismatch), and check that the entry's `game`, `source`, `artifact_id`, `schema_version` and `created_at` equal the report's `game`, `source`, `model.artifact_id`, `schema_version` and `created_at`.

## Why input is rejected

Rejections are named, so the reason is specific. Examples:

- the file is not a demo, or is truncated;
- the match start is missing (a split demo);
- the tickrate is unexpected;
- no players were found;
- teams cannot be resolved from rosters;
- the round end cannot be resolved;
- there are no rounds left to report.

## How to read the numbers

- `delta_p` and `wpa` measure association: the game moved into a state where attackers historically won more or less often. They do not say the event caused the outcome.
- The model sees only alive counts, alive players' equipment value, the objective clock and round time. It does not see health, positions, utility or weapons. Decisions that leave no event, such as rotations, show up as drift.
- The highlight threshold is a significance threshold. It includes model noise and the honest passage of time, so it is not "noise".
- Calibration shown in a report is that of the fold that produced it.

## What the report deliberately leaves out

- Per-player totals: on a single game, a ranking would be noise.
- Model features for each curve point.
- The share of curve movement attributed to events.