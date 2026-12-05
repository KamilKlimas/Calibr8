<div align="center">

<img src="web/src/assets/logo/calibr8-orange.svg" alt="" width="96">

# Calibr8

[![CI](https://github.com/KamilKlimas/Calibr8/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/KamilKlimas/Calibr8/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)
[![Checked with pyright](https://microsoft.github.io/pyright/img/pyright_badge.svg)](https://microsoft.github.io/pyright/)


**Calibrated win probability and impact attribution for tactical FPS rounds (CS2 and Valorant).**

</div>

For every moment of a round, Calibr8 estimates the probability that the attacking side wins it. It then splits the movements of that curve between the events that caused them (kills, plant, defuse) and the players behind those events. The result is Win Probability Added (WPA) for a round, a match and each player.

<p align="center">
  <img src=".github/assets/demo.gif" alt="Calibr8: a CS2 round with its win-probability curve and event attribution" width="900">
</p>

## Contents

- [Getting started](#getting-started)
- [Why](#why)
- [How it works](#how-it-works)
- [Results](#results)
- [What the numbers mean, and what they do not](#what-the-numbers-mean-and-what-they-do-not)
- [Project layout](#project-layout)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [License, data and trademarks](#license-data-and-trademarks)

## Getting started

```bash
git clone https://github.com/KamilKlimas/Calibr8.git
cd Calibr8
docker compose up --build
```

The first start downloads the trained models and corpora (about 2.5 MB, checked against a pinned SHA-256) and builds the image. Open <http://127.0.0.1:8000> once `docker compose ps` shows `healthy`. The app opens with a CS2 and a Valorant showcase match; upload your own CS2 demo (`.dem`) to score it. To analyse Valorant matches by id, copy `.env.example` to `.env` and add a [HenrikDev](https://docs.henrikdev.xyz/) API key.

The port is bound to localhost only, because the app has no authentication. What the published bundle contains, and what is left out, is in [`docs/DATA.md`](docs/DATA.md).

### Running the tests

You need Python 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --dev
uv run pytest tests/unit
```

The unit tests cover the core, attribution, the report layer and the API with fakes. Tests that need real demos or match JSONs are skipped without them, so a fresh clone proves nothing about the adapters. The full development setup is in [`CONTRIBUTING.md`](CONTRIBUTING.md).

### Training your own models

Put the CS2 demos listed in `data/manifest.csv` into `demo/` and the Valorant match JSONs listed in `data/raw/manifest.csv` into `data/raw/matches/` ([`docs/DATA.md`](docs/DATA.md) says where they come from), then:

```bash
uv run winprob build-dataset --game cs2        # about 15 minutes
uv run winprob build-dataset --game valorant
uv run winprob train
```

`uv run winprob --help` lists the other commands. [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) describes the model this trains.

## Why

A scoreboard counts kills, but a kill in a 1v4 matters less than the first kill of an even round. To weigh events fairly you need to know how much each one changed the chance of winning.

Calibr8 is built around that requirement:

- one game-agnostic core and one adapter per game, so CS2 and Valorant share the same model, evaluation and attribution code;
- evaluation by log loss, Brier score with its Murphy decomposition and reliability diagrams, always against a simple baseline on identical folds;
- strict anti-leakage rules: splits by match, out-of-fold serving, causal predictions, no player or team identity in features.

## How it works

```mermaid
flowchart TB
    cs2["CS2 adapter<br/>.dem demo"] --> schema
    val["Valorant adapter<br/>match JSON"] --> schema
    schema["Canonical schema<br/>snapshots + events"] --> lstm
    lstm["Causal LSTM<br/>+ temperature scaling"] --> curve
    curve["P(attackers win)<br/>per round step"] --> attr
    attr["Attribution<br/>event deltas + drift"] --> report
    report["Report JSON"] --> app["FastAPI + React app"]
```

1. **Adapters** translate raw data into a canonical schema: one snapshot per second and per event, with 8 game-state features (players alive and equipment value per side, round and objective clocks, plant flag, time since round start). Game specifics such as T/CT, ticks or Valorant revives never leave the adapter.
2. **Model.** A unidirectional LSTM reads the round step by step, so the prediction at time *t* sees only data up to *t*. Each of the 5 folds gets its own temperature, fitted on other folds' held-out predictions.
3. **Evaluation.** `GroupKFold` by match, out-of-fold predictions only. The baseline is an empirical table of win rate by man advantage, fitted on the same folds.
4. **Attribution.** Each event gets the change in win probability across it, signed by the acting player's side. Movement between events is drift. Event deltas plus drift equal the total change of the curve, exactly, in every round.
5. **Serving.** A match from the training corpus is scored only by the fold that held it out. Any other match is scored by fold 0, fixed by rule. Folds are never averaged.


## Results

In both games the LSTM beats the baseline out of fold on log loss, Brier score and resolution, while staying well calibrated. The full tables, the datasets they were measured on and the dates are in the [model card](docs/MODEL_CARD.md). The reasoning behind each modelling choice, with rejected alternatives and measurements, is in [`docs/DECISIONS.md`](docs/DECISIONS.md).

The model is weakest at full 5v5 before the first kill. Without positions, utility or health, it has only equipment value and the clock to judge an even fight.

## What the numbers mean, and what they do not

- **WPA is association, not causation.** A +12 pp kill means the round moved into a state where attackers have historically won 12 pp more often. It does not prove the kill caused that.
- **The model sees 8 features only.** No health, positions, utility or weapons. A rotation, a smoke or a good position leaves no event, so its effect lands in drift, not on a player.
- **Player rankings are not supported at this data scale.** The corpora hold a few dozen CS2 series and fewer than two hundred Valorant matches. Player totals over a match are noise, not skill.
- **Calibration is measured, not guaranteed.** It holds on the corpora in the model card. On a new patch, map pool or skill level it is unknown until the model is retrained and re-evaluated.
- **Games are not comparable.** CS2 data is professional, Valorant data is ranked. A metric gap between them mixes the game with the skill level.
- **Not for betting, scouting or live use.**

## Project layout

```
src/winprob/
  core/        canonical schema, ports, objective clock, WPA attribution (game-agnostic)
  adapters/    cs2/ (.dem) and valorant/ (match JSON) -> canonical schema
  eval/        splits, metrics, calibration plots, baseline
  seq/         LSTM, training, temperature calibration, artifacts, inference
  report/      report contract, fold routing, report assembly
  api/         FastAPI app, jobs, uploads, static frontend
  cli/         the `winprob` command
tests/         unit (CI), integration and golden (local data)
web/           React frontend
docs/          model card, data notes, decision log
```

## Documentation

| Document | Content |
|---|---|
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | intended use, data, out-of-fold metrics, limitations |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | model results, the statistics behind them, findings that changed the approach |
| [`docs/DATA.md`](docs/DATA.md) | what data the repository holds and how to get the rest |
| [`AGENTS.md`](AGENTS.md) | every project rule, for people and coding agents |

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Project rules, including the ML rigor rules every change must keep, are in [`AGENTS.md`](AGENTS.md).

## License, data and trademarks

The code is licensed under [Apache-2.0](LICENSE). The license covers the code only, not the game data it reads; see [`docs/DATA.md`](docs/DATA.md).

Counter-Strike and CS2 are trademarks of Valve Corporation. VALORANT is a trademark of Riot Games, Inc. Calibr8 is not affiliated with, endorsed by or sponsored by Valve or Riot Games. Calibr8 was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games. Riot Games does not endorse or sponsor this project.
