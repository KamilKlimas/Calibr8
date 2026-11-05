# Specification

What WinProb takes in, what it returns, and how to read the result. Items marked **Planned** belong to the Phase 6 web application and do not exist yet.

## Inputs

| Game | Input | Today | Planned |
|---|---|---|---|
| CS2 | `.dem` demo | corpus games through the CLI | browser upload, up to 1 GiB |
| Valorant | match id (uuid) | corpus games through the CLI | fetch by match id from the HenrikDev API, cached locally |

## Output: the report (one game)

`p` and `delta_p` are in the attackers' frame, P(attackers win the round); the `*_by_team` fields mirror them per team.

### `Report`

| Field | Meaning |
|---|---|
| `schema_version` | `1` |
| `game` | `"cs2"` or `"valorant"` |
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

`GET /api/ping`, `GET /api/games/{game}/{game_id}/report` and `POST /api/jobs/cs2` exist. The other job endpoints are **Planned**.

### Endpoints

| Method and path | Purpose | Responses |
|---|---|---|
| `GET /api/ping` | liveness | 200 `{"status": "ok"}` once startup has loaded every game |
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