# AGENTS.md

Every rule that can break the project is stated here. `src/winprob/AGENTS.md` and `web/AGENTS.md` add detail for their subtrees and never relax a rule from this file.

## Project

Calibr8 is a win-probability and impact-attribution (WPA, Win Probability Added) engine for tactical FPS games. Its technical name is `winprob`: the Python package, the CLI and the `WINPROB_*` variables keep it. For every moment of a round it computes a calibrated probability that the attackers win the round, then attributes the jumps of that curve to events (kills, plant, defuse) and to players.

- Two games, one core: CS2 (`.dem` demos, 64 Hz tick data, parsed with `demoparser2`) and Valorant (match JSON from the unofficial HenrikDev API). Each game's adapter translates raw data into a canonical schema; the core never knows which game the data came from.
- Model: a unidirectional many-to-many LSTM on 8 features with per-fold temperature scaling. Baseline: an empirical "man advantage -> P(win)" table.
- Evaluation: `GroupKFold` by match, out-of-fold predictions, log loss, Brier score with Murphy decomposition, reliability diagrams. AUC is auxiliary only.
- Python package: `winprob` in `src/winprob/`. Model results, the statistics behind them and the findings that changed the approach live in `docs/DECISIONS.md` (see "Recording decisions"). Never copy numbers from it into instruction files: they change when the corpus is rebuilt.

## State

Everything in the repository map below exists: the Python pipeline and CLI, the HTTP API, the web app and the container setup.

Verified on 2026-12-05 on a Windows host only: from a copy of the tracked files alone, `docker compose up --build` installs the bundle from a local mirror (`WINPROB_BUNDLE_URL`), both showcase reports open, a CS2 upload ends in an out-of-fold report, and a second start skips the download. Not verified: the download from the GitHub release itself (the repository is private), a Linux host and the Riot ID lookup inside the container.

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
compose.yaml          `bundle` installs the published models and corpora into volumes, then `api` (one worker) serves them
.dockerignore         allowlist: only sources and lock files reach the build context
data/manifest.csv     CS2 manifest (";" separator, UTF-8 with BOM)
data/raw/manifest.csv Valorant manifest (match_uuid, id_match, id_game)
docs/DECISIONS.md     model results, the statistics behind them, findings that changed the approach
docs/MODEL_CARD.md    intended use, data, out-of-fold metrics, limitations
docs/DATA.md          what data the repository holds, how to get the rest, licensing
.github/              CI workflow, Dependabot
README.md             what the project is, how it works, how to run it
CONTRIBUTING.md       how a change reaches a merged pull request
```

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
| golden references | `uv run python -m tests.probes.probe_parse_demo_golden` | `make golden`; only with an explicit maintainer decision |
| CS2 corpus | `uv run winprob build-dataset --game cs2` | needs demos; ~14 min |
| Valorant corpus | `uv run winprob build-dataset --game valorant` | needs match JSONs |
| CS2 manifest | `uv run winprob build-manifest [--event NAME]` | appends new demos, never changes existing ids |
| CS2 demo hashes | `uv run winprob build-demo-hashes` | needs demos; rerun after any manifest change, or the API does not start |
| train | `uv run winprob train` | 5 LSTM folds + calibration + baseline |
| OOF evaluation | `uv run winprob evaluate-oof` | metrics from saved artifacts |
| JSON report | `uv run winprob export-report --game cs2 --game-id 12` | corpus game, out-of-fold routing |
| container | `docker compose up --build` | needs no local data: the `bundle` service downloads the release bundle once (`WINPROB_BUNDLE_URL` overrides the URL, e.g. for a local mirror), checks its pinned SHA-256 and installs it into named volumes, and `api` starts only after it succeeds; reads `HENRIK_API_KEY` from `.env` if present; serves the app and the API on `127.0.0.1:8000` only, because there is no authentication; a start or restart takes about 30 s while `lifespan` loads both games' folds, and the port refuses connections until `docker compose ps` shows `healthy`. Never run `docker compose config` here: it prints `.env` values |
| image only | `docker build -t calibr8 .` | builds the image with no data inside |
| API server | `uv run uvicorn winprob.api.app:create_app --factory` | needs both games' corpora and models; does not start without them. Valorant jobs also need `HENRIK_API_KEY` in the environment (`uv run --env-file .env uvicorn ...`) and answer 503 without it. Serves `web/dist` at `/` when it exists (`WINPROB_WEB_DIST_DIR`) |
| release bundle | `uv run winprob build-bundle` | maintainer only, needs local corpora, models, demo 12 and Valorant match 1; writes `dist/calibr8-bundle.zip` and prints its SHA-256; publishing is in the `prepare-release` skill |
| install bundle | `uv run winprob fetch-bundle` | what the `bundle` service runs; refuses to overwrite files it did not install, so it never replaces a local corpus |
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

Large data is never committed and is gitignored: CS2 demos (`demo/`), Valorant match JSONs (`data/raw/matches/`), corpus parquets (`data/dataset*.parquet`), model artifacts (`models/`, `models_valorant/`), `reports/`, `logs/`. Without them you can run unit tests, lint and the frontend. You cannot build the corpus, train, export a report, or run the integration and golden tests. The Docker image contains none of this data. Models and corpora reach the container only through the release bundle (`docs/DATA.md`), whose player ids are pseudonyms; never put raw demos, match JSONs, rosters or real player ids into it.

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
9. **Never mix artifacts from different corpora**, because an artifact stores feature names, not definitions, and a stale model loads without error and outputs nonsense.
10. **Interpret honestly.** WPA measures association, not causation ("the game moved into a state where attackers historically won X pp more often"). Attribution sees only the 8 features (no HP, positions, utility, weapons), decisions that leave no event (rotations) land in drift, and player rankings at the current data scale are not supported by the data. Never write or display a stronger claim.

### Engineering

11. **Fail loud.** An impossible state raises a named exception. Collect anomalies and raise once per round with the full list, because a printed warning gets lost. The exception hierarchy is in `src/winprob/AGENTS.md`.
12. **Measure before filtering.** Measure the phenomenon on the full corpus, filter the cause and not the symptom, and record the measurement in `docs/DECISIONS.md`, because a guard never run on full data is an untested hypothesis.
13. **Golden tests stay byte-identical.** A CS2 adapter change must leave `parse_demo` output identical to `tests/golden/`. Only the maintainer can decide that an output change is intended; the regeneration procedure is in the `writing-tests` skill.
14. **Game specifics stay in adapters** (T/CT, ticks, Valorant revives, side switches), because `core/` must stay game-agnostic.
15. **The report layer assembles; it does not compute.** Serving reuses the training and evaluation functions to avoid training-serving skew, so new numeric logic goes into `core/` or `seq/`, never into `report/` or `api/`.
16. **The backend computes every number the UI shows**, including calibration gaps in percentage points. The frontend only displays.
17. **Record knowledge the code cannot show in documents, not in code comments**: model results, statistics and findings that change the approach in `docs/DECISIONS.md`; the reasons behind engineering choices in the pull request description, and for a non-obvious invariant in the relevant `AGENTS.md` or skill reference.

### Quick don'ts

- Do not add CORS (`CORSMiddleware`, `allow_origins=["*"]`). Development uses the Vite proxy.
- Do not stage with `git add -A` or `git add .`, because large local directories and private notes live in the working tree. Stage specific files.
- Do not `git push --force` to `main`.

## Tests

- No comments and no docstrings in tests. The test name is a sentence describing behavior.
- Everything else (layout, helpers and fakes, what to test, golden references) is in `.claude/skills/writing-tests/SKILL.md`. Read it before writing or changing tests.

## Commits, CI, dependencies

- Use Conventional Commits with a scope: `feat`, `fix`, `chore`, `refactor`, `ci`. Scopes in use: `cs2`, `valorant`, `core`, `report`, `cli`, `corpus`, `attribution`, `api`, `web`, `docker`, `model`, `ci`, `agents` (instruction files and project documents). Write descriptions in English, lowercase and factual.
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

The log holds only model results, the statistics behind them and findings that changed the approach. Engineering choices do not go here (rule 17). Add the entry in the same pull request as the change.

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

- `README.md`, `docs/DECISIONS.md`, `docs/MODEL_CARD.md`, `docs/DATA.md`, `CONTRIBUTING.md`.
- `src/winprob/AGENTS.md` and `web/AGENTS.md`: if your tool does not load nested instruction files automatically, read the relevant one before editing that subtree.
- Task guides. Claude Code loads these as skills; other tools should read them as plain documents:
  - `.claude/skills/writing-tests/SKILL.md`: before writing or changing tests.
  - `src/winprob/.claude/skills/backend-patterns/SKILL.md` and `reference.md`: before changing adapters, the schema, `seq/`, `report/` or the CLI.
  - `web/.claude/skills/frontend-patterns/SKILL.md`: before changing React code.
  - `web/.claude/skills/styling-patterns/SKILL.md`: before changing CSS in `web/`.
  - `.claude/skills/prepare-release/SKILL.md`: only when asked to prepare a release.