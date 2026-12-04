# Plan

## Phases

| Phase | Topic | Status |
|---|---|---|
| 0 | Foundation, hygiene, canonical schema | done |
| 1 | CS2 data: parsing, game state | done |
| 2 | Baseline + evaluation harness | done |
| 3 | Sequence model (the curve) | done |
| 4 | WPA attribution | done |
| 5 | Valorant adapter and transfer | done |
| 6 | Application (FastAPI + React + Docker) | done |
| 7 | Portfolio completion | not started |

## Phase 6: application

- [x] Stage 0: Phase 6 decisions recorded before any code (report and job contracts, Vite proxy instead of CORS, single-container layout)
- [x] Stage A: the report in Python, without HTTP or React (demo header check, report schema, fold routing, team metadata, report assembly, serving stats, `winprob export-report`)
- [x] Stage B: frontend scaffold (Vite `react-ts`, strict lint) and the `web` CI job

### Stage C: report view on a static report
- [x] C1 hand-written TS types for the report
- [x] C2 `RoundList` + `selectedRound` in `App`
- [x] C3 `WinProbChart` (Recharts)

Done when clicking a round changes the curve, with zero `useEffect`.

### Stage D
- [x] D1 state inventory, game switch (label only)
- [x] D2 `HighlightsPanel`

### Stage E: honest presentation
- [x] E1 events as `ReferenceDot` + tooltip
- [x] E2 axis and legend by team
- [x] E3 calibration note + interpretation-limit sentence

Done when someone outside the project can read who is ahead and why the number is trustworthy.

### Stage F: first API
- [x] F1 `api/app.py` (factory, `/api/ping`, lifespan loading)
- [x] F2 corpus report endpoint
- [x] F3 Vite proxy + types generated from OpenAPI
- [x] F4 hand-written fetch, then TanStack Query

### Stage G: jobs
- [x] G1 job store
- [x] G2 runner + exception mapping
- [x] G3 `POST` CS2
- [x] G4 status and report
- [x] G5 Valorant
- [x] G6 GIL measurement
- [x] G7 TTL
- [x] G8 upload form (`useMutation`)
- [x] G9 polling (`refetchInterval` as a function)
- [x] G10 Valorant match form (match id -> the same polling and report)

### Stage R: Calibr8 brand (before Docker)
The web app is called Calibr8 since S5; the engine is still `winprob`.
- [x] R1 decide the scope: brand only (API title, `openapi.json`, project description in `AGENTS.md` and docs) or a full rename (package, CLI, `WINPROB_*` variables, `pyproject.toml`, `uv.lock`, CI) — decided 2026-11-27: brand only
- [x] R2 apply it as one `refactor` commit, before H, so image and service names in `compose.yaml` start with the final name

### Stage H: Docker
- [x] H1 `.dockerignore`
- [x] H2 backend Dockerfile
- [x] H3 frontend in the image (FastAPI serves `web/dist`)
- [x] H4 `compose.yaml`

### Phase 6 checkpoint
- Upload a demo in the browser and get a report with the curve and highlights.
- The game switch works on the same engine.
- Everything starts with `docker compose up`.

### Stage I: local report history (before Stages R and H)
Analysed reports are kept in the viewer's browser and reopened without running the model again. There are no accounts. The design and its boundaries are in `docs/architecture.md`, under "Report history and integration". By an owner decision on 2026-11-26, the whole Stage I (I0–I7) is implemented before Stages R and H. The Docker part of the done criterion is checked after H, because IndexedDB is bound to the origin: the dev origin (`localhost:5173`) and the container's origin keep separate histories, so a history saved in development does not appear in the container.

- [x] I0 decisions recorded before any code:
  - the engine stays stateless and holds no history;
  - history lives in the client, in IndexedDB (the rejected alternative is a server-side history volume, because on a public deployment without accounts every viewer would see every viewer's history);
  - how `artifact_id` identifies a model;
  - which IndexedDB access to use (the native API or a small wrapper such as `idb`, installed with the npm cooldown).
- [x] I1 self-describing report, `schema_version` 2:
  - `model.artifact_id` identifies the exact artifacts that scored the game, computed once at startup;
  - `source` is one of `{kind: "cs2_demo", sha256}` (the hash the upload already computes), `{kind: "valorant_match", match_id}` or `{kind: "corpus", game_id}`;
  - `created_at` is set by the server;
  - `GET /api/games/{game}/model` returns the current `artifact_id`.
  - Update `docs/spec.md`, regenerate `web/openapi.json`, add unit tests.
  - Done when the generated TS types contain the new fields and `npm run build` is green.
- [x] I2 `HistoryStore` port in `web/src/history/`: `list()`, `get(id)`, `save(entry)`, `remove(id)`, plus an IndexedDB implementation.
  - The entry is `{id, game, source, artifact_id, schema_version, created_at, saved_at, report}`; the list reads only the metadata, never every `report`.
  - Components depend on the port, never on IndexedDB.
- [x] I3 save on success: a job that reaches `done` saves its report once.
  - The key `(source, artifact_id)` prevents duplicates; the same input under a new model is a new entry.
  - Before submitting a Valorant match id that is already in history under the current `artifact_id`, the UI offers the saved report.
  - A CS2 file is not hashed in the browser (up to 1 GiB in memory), so its duplicate is found only after the job.
- [x] I4 "Already analyzed" tab: list newest first, open an entry in the existing report view with zero API calls, remove an entry.
  - An entry whose `artifact_id` differs from the current one is marked "scored by a previous model".
  - An entry with an unknown `schema_version` is listed but not rendered, with a message saying why.
- [x] I5 storage durability: request `navigator.storage.persist()` and show the result. Show the quota estimate from `navigator.storage.estimate()`.
- [x] I6 export and import of the whole history as one JSON file `{format_version, entries}`.
  - Import validates each entry and skips the existing `(source, artifact_id)` pairs.
  - The file is also the migration path into another application.
- [x] I7 integration section in `docs/spec.md` for an external application (accounts and history on its side):
  - the HTTP flow (submit, poll, fetch);
  - the history table, which is the I2 entry plus `user_id`;
  - the import format from I6.

Done when a report analysed once is still in the tab after the browser and `docker compose` restart, opens with no request in the network tab, and survives an export → clear site data → import round trip.

### Stage V: Valorant match lookup by Riot ID
The viewer types a Riot ID (`name#tag`) and picks one of the player's recent matches instead of pasting a match id. The pick goes into the existing G10 flow, so the model, the adapter and the report do not change. The step-by-step plan is in `docs/learning/P6_riot_id_plan.md`. Its position relative to Stages R and H is an owner decision.

- [x] V0 decisions recorded before any code: which HenrikDev endpoint lists matches and its real size limit, how the region is resolved and what happens outside `eu`, filtering to the standard mode, the rate-limit budget, no caching of the list, the Riot ID never stored or logged in full.
- [x] V1 match list source in `adapters/valorant/`: one request, the named `PlayerNotFound` rejection, unit tests on a fake `get`.
- [x] V2 `POST` endpoint (the Riot ID travels in the body, never in the URL or access logs) returning the list (match id, map, start time, score, mode, region), 503 without `HENRIK_API_KEY`, regenerated `web/openapi.json`.
- [x] V3 Riot ID form and match list in `web/`: a click starts the G10 job, and a match already in history under the current `artifact_id` offers the saved report.

Done when a Riot ID typed in the browser lists at most 20 recent standard matches with a single upstream request, and a click on one ends in a report.

## Phase 7: portfolio completion

The final fixes come first, then a clean `docker compose up` check, then the documents, so the documents describe the final code. The step-by-step plan is in `docs/learning/P7_plan.md`.

### Final fixes (from the Docker review, 2026-11-29)
- [x] static frontend sends `Cache-Control: no-cache` for `index.html` and `public, max-age=31536000, immutable` for the hashed files in `assets/`, so a rebuilt image never serves a cached `index.html` that points to asset files that no longer exist
- [x] a full disk during an upload (`OSError` with `ENOSPC`) deletes the partial file and raises a named error that the API answers with 507 instead of a bare 500, with a unit test
- [x] move `xgboost` from the main dependencies to the dev group and move the XGBoost comparison out of `eval/run.py` into its own module, so `winprob train`, the API and the image never import it. Reason: nothing outside that comparison uses it, yet on Linux it pulls ~400 MB of `nvidia-nccl-cu12` into the image; an extra was rejected because no command exposes the comparison
- [x] a clean `docker compose up` run end to end after the fixes above

### Portfolio
- [x] `.env.example` without values
- [x] `LICENSE`, plus the status of the CS2 demos and HenrikDev match data and the disclaimer Riot requires
- [x] CI covers everything that needs no raw game data; tests on demos and match JSONs stay local and say so (no sample dataset: raw data cannot be redistributed, and a synthetic one would only restate the adapter's assumptions)
- [x] optional: type checker in CI (pyright, strict on `core/`, `report/`, `api/`)
- [ ] model card
- [ ] curated public `docs/`, including `DECISIONS.md` after its cleanup (then remove it from `.gitignore`)
- [ ] `CONTRIBUTING.md`
- [ ] `README.md` with the full narrative, a diagram, a demo GIF or video, and an interpretation-limits section
- [ ] release

## Backlog

<!-- TODO: confirm publishing this backlog. -->

### Engineering
- Early stopping with a validation set disjoint by match.
- Explicit handling of a missing `round_end` during technical pauses.
- Experiment tracking (MLflow or W&B).
- Tickrate check on every plant→explode pair.
- Sampling a second plant in a round.
- Alive-count check per side, plus an explicit explosion case.
- ~~A type checker in CI.~~ Done 2026-12-04: pyright in the `python` CI job.

### Experiments to measure
- HP as a feature.
- A larger dataset.
- `player_hurt` as an event.
- An `r_sec` ablation.
- An event-density ablation.
- GRU vs LSTM.
- XGBoost on the current corpus.
- Seed variance.

### Considered and rejected
- Player positions as features.
- Utility as a state feature.
- Shapley values.
- A Transformer.
