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
| 6 | Application (FastAPI + React + Docker) | in progress |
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
- [ ] R1 decide the scope: brand only (API title, `openapi.json`, project description in `AGENTS.md` and docs) or a full rename (package, CLI, `WINPROB_*` variables, `pyproject.toml`, `uv.lock`, CI)
- [ ] R2 apply it as one `refactor` commit, before H, so image and service names in `compose.yaml` start with the final name

### Stage H: Docker
- [ ] H1 `.dockerignore`
- [ ] H2 backend Dockerfile
- [ ] H3 frontend in the image (FastAPI serves `web/dist`)
- [ ] H4 `compose.yaml`

### Phase 6 checkpoint
- Upload a demo in the browser and get a report with the curve and highlights.
- The game switch works on the same engine.
- Everything starts with `docker compose up`.

## Phase 7: portfolio completion

- [ ] `README.md` with the full narrative, a diagram, a demo GIF or video, and an interpretation-limits section
- [ ] `LICENSE`
- [ ] `CONTRIBUTING.md`
- [ ] model card
- [ ] `.env.example` without values
- [ ] small sample dataset so integration tests run in CI
- [ ] curated public `docs/`, including `DECISIONS.md` after its cleanup (then remove it from `.gitignore`)
- [ ] optional: type checker in CI

## Backlog

<!-- TODO: confirm publishing this backlog. -->

### Engineering
- Early stopping with a validation set disjoint by match.
- Explicit handling of a missing `round_end` during technical pauses.
- Experiment tracking (MLflow or W&B).
- Tickrate check on every plant→explode pair.
- Sampling a second plant in a round.
- Alive-count check per side, plus an explicit explosion case.
- A type checker in CI.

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
