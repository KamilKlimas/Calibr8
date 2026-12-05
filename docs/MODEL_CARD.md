# Model card

Calibr8 estimates, at every moment of a round, how likely the attacking side is to win it. One model per game, same architecture, trained only on that game's data.

## At a glance

| | |
|---|---|
| Output | P(attackers win round), one value per round step |
| Model | unidirectional LSTM, 1 layer, 64 hidden units, temperature scaling per fold |
| Inputs | 8 numeric features of game state, no player or team identity |
| Games | CS2 (professional matches), Valorant (ranked matches) |
| Validation | 5-fold `GroupKFold` by match, out-of-fold predictions only |
| Artifacts | 5 folds per game, trained 2026-09-08 (Valorant) and 2026-09-09 (CS2) |
| Metrics measured | 2026-12-04, on corpora described below |

## Intended use

- Post-match analysis of single rounds: how win probability moved and which events moved it.
- Comparing moments within a round or a match, for games covered by training data.
- Teaching and portfolio material on calibrated sequence models.

## Out of scope

- Betting or any decision involving money.
- Ranking, scouting or judging players. At this data scale player totals are noise.
- Live use during a match. Predictions are causal, but nothing was tested live.
- Game modes outside training data: CS2 Wingman, Valorant modes other than Competitive Standard.
- Any game other than CS2 and Valorant.

## Inputs

Each step of a round is one row. A step is taken every second and at every event (kill, plant, defuse, explosion).

| Feature | Meaning |
|---|---|
| `players_alive_att`, `players_alive_def` | players alive per side |
| `eq_value_att`, `eq_value_def` | equipment value of alive players per side |
| `pre_plant_time_left` | seconds left on round clock before a plant |
| `post_plant_time_left` | seconds left on bomb or spike timer after a plant |
| `objective_planted` | bomb or spike planted |
| `r_sec` | seconds since round start |

Features are standardized with a scaler fitted on each fold's training matches. Health, positions, utility and weapons are not used.

## Training

- Loss: binary cross-entropy over real steps only, padded steps masked.
- Optimizer: Adam, learning rate 0.001, batch of 4 rounds, 30 epochs, fixed seed per fold (42 to 46).
- Epoch count is fixed in advance. Nothing is selected on a test fold.
- Calibration: one temperature per fold, fitted on held-out logits of other folds, so a fold never calibrates on its own labels. Fitted temperatures range from 1.04 to 1.12.

## Data

| | CS2 | Valorant |
|---|---|---|
| Source | public tournament demos (`.dem`) | match JSON from unofficial HenrikDev API |
| Level | professional, 19 events, 2025 to 2026 | ranked, Competitive Standard, EU, 2026-08-24 to 2026-09-01 |
| Matches (split unit) | 38 series | 186 |
| Maps played | 104 | 186 |
| Rounds | 2,187 | 4,000 |
| Steps | 208,501 | 243,532 |
| Attackers win rate | 47.5% | 48.9% |

In CS2 a match is a series and a game is one map. In ranked Valorant both are the same thing. Rounds that do not count toward match score are removed. Valorant revives are modelled. What this repository holds and what it does not is in [DATA.md](DATA.md).

## Evaluation

All numbers are out of fold: every match is scored by a model that never saw it in training or calibration. Baseline is an empirical table of attackers win rate per man advantage (alive attackers minus alive defenders), fitted on identical folds.

**CS2**, 208,501 steps

| | Log loss | Brier | Reliability | Resolution | Calibration gap | AUC |
|---|---|---|---|---|---|---|
| LSTM | **0.4677** | **0.1580** | 0.0003 | **0.0915** | 1.8 pp | 0.848 |
| Baseline | 0.5223 | 0.1790 | 0.0002 | 0.0711 | 1.4 pp | 0.780 |

**Valorant**, 243,532 steps

| | Log loss | Brier | Reliability | Resolution | Calibration gap | AUC |
|---|---|---|---|---|---|---|
| LSTM | **0.4758** | **0.1594** | 0.0001 | **0.0899** | 1.1 pp | 0.846 |
| Baseline | 0.4954 | 0.1669 | 0.0000 | 0.0829 | 0.6 pp | 0.819 |

Murphy decomposition over 10 equal-width bins. Calibration gap is √reliability. AUC is auxiliary.

**Weak spot.** At full 5v5, before any kill, predictions stay close to base rate:

| Scope | CS2 log loss | CS2 gap | Valorant log loss | Valorant gap |
|---|---|---|---|---|
| 5v5 steps | 0.6191 | 3.2 pp | 0.6628 | 2.6 pp |
| other steps | 0.3743 | 2.4 pp | 0.4255 | 0.9 pp |

Without positions or utility, equipment value and clock are all it has to judge an even fight.

**Comparing games.** CS2 data is professional, Valorant data is ranked. A metric gap between games mixes game and skill level, so do not read it as one game being more predictable.

## Serving

- A corpus match is scored only by a fold that held it out.
- Any other match (an uploaded demo, a Valorant match id) is scored by fold 0. This fold is fixed by rule, not picked by metrics.
- Folds are never averaged. An average of calibrated forecasts is not itself calibrated.
- Model artifacts are not in the repository. They are published with the corpora as a release bundle, which `docker compose up` installs; see [DATA.md](DATA.md).

## Interpreting win probability added

- WPA is association, not causation. It says a round moved into a state where attackers historically won X pp more often. It does not say an event caused that.
- Attribution sees only 8 features. Anything without an event, such as a rotation or a smoke, lands in drift between events.
- Player rankings at current data scale are not supported by data.

## Known limitations

- Small corpora: 38 CS2 series and 186 Valorant matches, so rare states have few examples.
- Valorant data covers one region, one queue and nine days of play.
- Revive time is not observable in Valorant data. A revived player counts as alive from their next appearance in the kill log.
- No health, positions, utility or weapons in features.
- Calibration is measured on these corpora only. On a new patch, map pool or skill level it is unmeasured until retrained and re-evaluated.
