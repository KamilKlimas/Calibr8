# AGENTS.md

Every rule that can break the project is stated here. `src/winprob/AGENTS.md` and `web/AGENTS.md` add detail for their subtrees and never relax a rule from this file.

## Project

Calibr8 is a win-probability and impact-attribution (WPA, Win Probability Added) engine for tactical FPS games. Its technical name is `winprob`: the Python package, the CLI and the `WINPROB_*` variables keep it. For every moment of a round it computes a calibrated probability that the attackers win the round, then attributes the jumps of that curve to events (kills, plant, defuse) and to players.

- Two games, one core: CS2 (`.dem` demos, 64 Hz tick data, parsed with `demoparser2`) and Valorant (match JSON from the unofficial HenrikDev API). Each game's adapter translates raw data into a canonical schema; the core never knows which game the data came from.
- Model: a unidirectional many-to-many LSTM on 8 features with per-fold temperature scaling. Baseline: an empirical "man advantage -> P(win)" table.
- Evaluation: `GroupKFold` by match, out-of-fold predictions, log loss, Brier score with Murphy decomposition, reliability diagrams. AUC is auxiliary only.
- Python package: `winprob` in `src/winprob/`. Results and their history live in `docs/DECISIONS.md`, the owner's decision log, which stays out of the repository until the deployment (see "Recording decisions"). Never copy numbers from it into instruction files: they change when the corpus is rebuilt.

## Exists vs planned

Exists: the full Python pipeline (adapters, canonical schema, corpus build, baseline and evaluation harness, LSTM with calibration, WPA attribution, JSON report export, the `winprob` CLI, the game registry), the start of the HTTP layer `src/winprob/api/` (FastAPI app factory, `/api/ping`, a `lifespan` that loads every game's folds and serving stats once, the corpus report endpoint, the in-memory job store and runner, the job endpoints for a CS2 upload, a Valorant match id, job status and job report, expiry and clean-up of jobs and uploads, the OpenAPI export to `web/openapi.json`, the built frontend served as static files at `/`), a `web/` app (Vite + React + TypeScript, Recharts, the dev proxy to the API, TypeScript types generated from OpenAPI, the report read through TanStack Query, the upload and Valorant match forms with job polling, the browser history, strict lint, CI) and the container setup (`Dockerfile`, `compose.yaml`, `.dockerignore`). Progress is in `docs/plan.md`.

Verified on 2026-12-04 on a Windows host only: a clean `docker compose up --build` (no build cache, no old volume), a CS2 upload and a cached Valorant match ending in a report, and the browser history after `docker compose restart`. Not verified: a Linux host and the Riot ID lookup inside the container.

## Repository map

```
src/winprob/
  core/               canonical schema, objective clock, ports (Protocols), WPA attribution; game-agnostic
  adapters/cs2/       .dem -> canonical schema
  adapters/valorant/  match JSON -> canonical schema; cached fetch of one match from HenrikDev
  corpus.py           builds the corpus from an adapter and manifest entries
  eval/               splits, metrics, calibration plots, baseline, XGBoost
  seq/                LSTM, dataset, training, temperature calibration, artifacts, inference, transfer
  report/             report contract, fold routing, report assembly, serving stats, sanity check
  cli/                the `winprob` command
  games.py            game registry `GAMES`: defaults, adapter and manifest entries per game
  errors.py           error hierarchy
  paths.py            every path, overridable by WINPROB_* environment variables
  manifest.py         CS2 manifest handling
  api/                FastAPI app: factory, /api router, startup loading, jobs, uploads, static frontend
tests/
  unit/               no external data; the only tests CI runs
  integration/        need local demos and parquets; skip without them
  golden/             tracked reference parquets for the parse_demo characterization test
  support/            shared builders and fakes
  probes/             golden reference generators and measurement scripts; run manually, not tests
web/                  React frontend
Dockerfile            multi-stage image: uv builder, web build, slim non-root runtime; contains no data
compose.yaml          one service `api`, one worker; mounts corpora, models and demos from the host
.dockerignore         allowlist: only sources and lock files reach the build context
data/manifest.csv     CS2 manifest (";" separator, UTF-8 with BOM)
data/raw/manifest.csv Valorant manifest (match_uuid, id_match, id_game)
docs/                 architecture.md, spec.md, plan.md; DECISIONS.md (private until the deployment)
.github/              CI workflow, Dependabot
```

`README.md` is intentionally empty until Phase 7. Everything needed to run the project is in this file.

## Setup and commands

Python 3.13, uv (the lock file `uv.lock` is committed), Node 24 for `web/` (its commands are in `web/AGENTS.md`). On Windows, `make` targets need Git Bash.

| Goal | Command | Notes |
|---|---|---|
| install | `uv sync --dev` | CI uses `uv sync --locked --dev` |
| lint | `uv run ruff check .` | `make lint` |
| format | `uv run ruff format .` | CI checks with `--check` |
| type check | `uv run pyright` | `make typecheck`; standard mode on `src/` and `tests/`, strict on `core/`, `report/` and `api/`; config in `pyproject.toml` |
| unit tests | `uv run pytest tests/unit` | `make test`; the only tests in CI |
| all tests | `uv run pytest tests` | `make test-all`; integration tests skip without local data |
| build package | `uv build` | `make build` |
| golden references | `uv run python -m tests.probes.probe_parse_demo_golden` | `make golden`; only with an explicit owner decision |
| CS2 corpus | `uv run winprob build-dataset --game cs2` | needs demos; ~14 min |
| Valorant corpus | `uv run winprob build-dataset --game valorant` | needs match JSONs |
| CS2 manifest | `uv run winprob build-manifest [--event NAME]` | appends new demos, never changes existing ids |
| CS2 demo hashes | `uv run winprob build-demo-hashes` | needs demos; rerun after any manifest change, or the API does not start |
| train | `uv run winprob train` | 5 LSTM folds + calibration + baseline |
| OOF evaluation | `uv run winprob evaluate-oof` | metrics from saved artifacts |
| JSON report | `uv run winprob export-report --game cs2 --game-id 12` | corpus game, out-of-fold routing |
| container | `docker compose up --build` | needs local corpora, models and demos; reads `HENRIK_API_KEY` from `.env` if present; serves the app and the API on `127.0.0.1:8000` only, because there is no authentication; a missing host directory (`data`, `models`, `models_valorant`, `demo`, `data/raw/matches`) fails the start instead of being created empty; on a Linux host `data/raw/matches` must be writable by uid 1000; a start or restart takes about 30 s while `lifespan` loads both games' folds, and the port refuses connections until `docker compose ps` shows `healthy`. Never run `docker compose config` here: it prints `.env` values |
| image only | `docker build -t calibr8 .` | builds the image with no data inside |
| API server | `uv run uvicorn winprob.api.app:create_app --factory` | needs both games' corpora and models; does not start without them. Valorant jobs also need `HENRIK_API_KEY` in the environment (`uv run --env-file .env uvicorn ...`) and answer 503 without it. Serves `web/dist` at `/` when it exists (`WINPROB_WEB_DIST_DIR`) |
| OpenAPI contract | `uv run python -m winprob.api.openapi` | writes `web/openapi.json`; a unit test fails while it is stale |

## Definition of done

A Python change is done when all four pass:

```
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest tests/unit
```

A web change is done when `npm run lint` and `npm run build` pass in `web/`. This is exactly what CI runs. If you have local data, also run `uv run pytest tests -rs` and report which tests were skipped.

## Data boundary

Large data lives only on the owner's machine and is gitignored: CS2 demos (`demo/`), Valorant match JSONs (`data/raw/matches/`), corpus parquets (`data/dataset*.parquet`), model artifacts (`models/`, `models_valorant/`), `reports/`, `logs/`. Without them you can run unit tests, lint and the frontend. You cannot build the corpus, train, export a report, or run the integration and golden tests. The Docker image contains none of this data: `compose.yaml` mounts it from the host, read-only except the Valorant match cache.

- A green `uv run pytest tests` without local data proves nothing about the adapters: the integration and golden tests were skipped. Say so explicitly; never claim adapter correctness from skipped tests.
- Never read, print or commit `.env`: it holds the HenrikDev API key.
- Never hardcode a path. Use `src/winprob/paths.py` and the `WINPROB_*` environment variables.

## Non-negotiable rules

### ML rigor

1. **Split by `id_match` only** (`GroupKFold`), never by round or snapshot, because snapshots of one round are near-duplicates with the same label and rounds of one match share roster, map and economy.
2. **Report calibration, not only discrimination.** Every model change reports log loss, Brier score with its Murphy decomposition (reliability, resolution, uncertainty) and a reliability diagram, because the product is a probability. AUC or accuracy alone is not a result.
3. **Beat the baseline on equal terms.** Compare a new model with the baseline on the same split, the same folds and the same metrics code, or the comparison measures the setup, not the model.
4. **Never select anything on a test fold** (epoch, hyperparameter, ablation variant, "best fold"), because that is leakage. If something must be selected, first create a validation set disjoint by `id_match`.
5. **Keep predictions causal.** The prediction at time t may see only data from times <= t, so never enable `bidirectional=True`, attention without a causal mask, or features computed from later in the round. The causality test must stay green.
6. **Serve out-of-fold only.** Score a corpus game only with the fold that held it out and any other game with fold 0 (`FIXED_FOLD`, fixed by rule, not chosen by metrics). Never average folds, because a linear pool of calibrated forecasts is not calibrated.
7. **No identity features.** Never add a player, team or name to `RoundSnapshot` or to the model features, because the split-by-match anti-leakage argument depends on their absence.
8. **`FEATURE_COLUMNS` is a contract.** Changing the list or its order invalidates every saved scaler and checkpoint, so it requires retraining and a `docs/DECISIONS.md` entry. No index or id column may enter the feature matrix.
9. **Never mix artifacts from different corpora** (`models_prefreeze/`, `models_probe/` are archives), because an artifact stores feature names, not definitions, and a stale model loads without error and outputs nonsense.
10. **Interpret honestly.** WPA measures association, not causation ("the game moved into a state where attackers historically won X pp more often"). Attribution sees only the 8 features (no HP, positions, utility, weapons), decisions that leave no event (rotations) land in drift, and player rankings at the current data scale are not supported by the data. Never write or display a stronger claim.

### Engineering

11. **Fail loud.** An impossible state raises a named exception. Collect anomalies and raise once per round with the full list, because a printed warning gets lost. The exception hierarchy is in `src/winprob/AGENTS.md`.
12. **Measure before filtering.** Measure the phenomenon on the full corpus, filter the cause and not the symptom, and record the measurement in `docs/DECISIONS.md`, because a guard never run on full data is an untested hypothesis.
13. **Golden tests stay byte-identical.** A CS2 adapter change must leave `parse_demo` output identical to `tests/golden/`. Only the owner can decide that an output change is intended; the regeneration procedure is in the `writing-tests` skill.
14. **Game specifics stay in adapters** (T/CT, ticks, Valorant revives, side switches), because `core/` must stay game-agnostic.
15. **The report layer assembles; it does not compute.** Serving reuses the training and evaluation functions to avoid training-serving skew, so new numeric logic goes into `core/` or `seq/`, never into `report/` or `api/`.
16. **The backend computes every number the UI shows**, including calibration gaps in percentage points. The frontend only displays.
17. **Record knowledge the code cannot show in `docs/DECISIONS.md`**, not in code comments.

### Quick don'ts

- Do not add CORS (`CORSMiddleware`, `allow_origins=["*"]`). Development uses the Vite proxy.
- Do not stage with `git add -A` or `git add .`, because large local directories and private notes live in the working tree. Stage specific files.
- Do not `git push --force` to `main`.

## Tests

- No comments and no docstrings in tests. The test name is a sentence describing behavior.
- Everything else (layout, helpers and fakes, what to test, golden references) is in `.claude/skills/writing-tests/SKILL.md`. Read it before writing or changing tests.

## Commits, CI, dependencies

- Use Conventional Commits with a scope: `feat`, `fix`, `chore`, `refactor`, `ci`. Scopes in use: `cs2`, `valorant`, `core`, `report`, `cli`, `corpus`, `attribution`, `api`, `web`, `ci`, `agents`. Write descriptions in English, lowercase and factual.
  - `feat(cli): export report which writes one corpus game's oof report as JSON`
  - `fix(cs2): round number is now calculated from decided rounds so aborted round cannot shift the numeration of the rest`
  - Fixing a silent bug is `fix`, a new capability is `feat`, cleanup without behavior change is `chore` or `refactor`.
- CI runs on pushes and pull requests to `main`:
  - `python` job: ruff check, ruff format --check, pyright, pytest tests/unit.
  - `web` job: npm ci, lint, build.
  - Keep it green before merging.
- Pin GitHub Actions by full commit SHA with a version comment (`actions/checkout@<sha> # v7.0.1`), never by tag.
- Dependabot covers actions, npm (`/web`) and uv monthly with a 7-day cooldown. Install new npm versions with the same cooldown (see `web/AGENTS.md`).

## Recording decisions (`docs/DECISIONS.md`)

The log is kept out of the repository until the deployment, when it is published after a cleanup. If you do not have it, write the entry in the shape below in your pull request description, and the owner moves it into the log.

Each entry has:

- the date and the decision;
- the reasoning from first principles;
- rejected alternatives, each with a reason;
- measurements, each with its date and the dataset it was measured on;
- known limitations.

When writing entries:

- Register predictions before running an experiment, and say which ones failed.
- Never delete outdated content. Strike it through (`~~...~~`) with a date and a link to the correction, or mark it "Superseded".
- Label every claim as measured or as an untested assumption.
- Write in English.

## Further reading

- `docs/architecture.md`, `docs/spec.md`, `docs/plan.md`, and `docs/DECISIONS.md` where it is available.
- `src/winprob/AGENTS.md` and `web/AGENTS.md`: if your tool does not load nested instruction files automatically, read the relevant one before editing that subtree.
- Task guides. Claude Code loads these as skills; other tools should read them as plain documents:
  - `.claude/skills/writing-tests/SKILL.md`: before writing or changing tests.
  - `src/winprob/.claude/skills/backend-patterns/SKILL.md` and `reference.md`: before changing adapters, the schema, `seq/`, `report/` or the CLI.
  - `web/.claude/skills/frontend-patterns/SKILL.md`: before changing React code.
  - `web/.claude/skills/styling-patterns/SKILL.md`: before changing CSS in `web/`.
  - `.claude/skills/prepare-release/SKILL.md`: only when asked to prepare a release.