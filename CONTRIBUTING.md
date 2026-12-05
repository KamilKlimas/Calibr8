# Contributing to Calibr8

Every project rule is in [`AGENTS.md`](AGENTS.md), written once for people and coding agents alike. `src/winprob/AGENTS.md` and `web/AGENTS.md` add detail for their subtrees.

## Before you start

- Open an issue before a large change, so the approach can be agreed first. A typo or a small fix can go straight to a pull request.
- Read [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for what the model claims and refer to [`docs/DECISIONS.md`](docs/DECISIONS.md) for why it is built this way. A proposal that a past measurement already rejected needs a new measurement, not a new argument.

## What you can do without the game data

The demos and match JSONs are not in this repository and cannot be redistributed ([`docs/DATA.md`](docs/DATA.md)). The trained models and corpora come as a release bundle, so `docker compose up --build` runs the full app without them. Without raw data you can also run unit tests, lint, the type checker and the frontend. That covers the core, the report layer, the API with fakes, and the web app.

You cannot build a corpus, train, export a report or run the integration and golden tests. If your change touches an adapter, `seq/` or anything that needs real data, say in the pull request that you could not run those tests. A green run in which the data tests were skipped proves nothing about the adapters. To work on that part, fetch your own data as `docs/DATA.md` describes.

## Setting up

Commands for install, lint, format, type check, tests and the app are in the "Setup and commands" table in `AGENTS.md`. The frontend commands are in `web/AGENTS.md`.

## Before you open a pull request

1. Run the checks from "Definition of done" in `AGENTS.md`: the Python ones for a Python change, the web ones for a web change. CI runs exactly these.
2. If you have local data, also run `uv run pytest tests -rs` and list the skipped tests in the pull request.
3. Check whether your change needs more than green checks:

| Your change | Also needed |
|---|---|
| model, features, a metric, a data filter, calibration | an entry in the shape of "Recording decisions" in `AGENTS.md`, in the pull request description, with the metrics the ML rules require, compared with the baseline on the same folds |
| `FEATURE_COLUMNS` | retraining and that entry; old artifacts become invalid |
| CS2 adapter | `parse_demo` output byte-identical to `tests/golden/`; only the maintainer can accept an intended output change |
| report schema or an API route | `uv run python -m winprob.api.openapi`, then `npm run gen:api` in `web/`, with both outputs committed |
| text shown to users about WPA | no stronger claim than rule 10 in `AGENTS.md` allows |
| a new dependency | the 7-day cooldown described in `AGENTS.md` and `web/AGENTS.md` |

## Pull requests

- Target `main`, one change per pull request.
- In the description, say what changed and why, how you checked it, and what you could not check.
- Commit messages follow Conventional Commits with a scope ("Commits, CI, dependencies" in `AGENTS.md`). Stage specific files, never the whole working tree.
- CI must be green before review.

## Reporting a bug

Include the command or page, the game, the demo file name or Valorant match id, the full error and the commit you ran. Do not attach demos or match JSONs.

## License

Contributions are accepted under the project's license, Apache-2.0. It covers code only; game data stays with its owners.
