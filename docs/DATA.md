# Data

The code is licensed under Apache-2.0 (see `LICENSE`). That license covers the code only. It grants no rights to the game data the code reads, which belongs to its owners.

## Not distributed

- CS2 demos (`.dem`)
- Valorant match JSONs

They stay on the owner's machine. Neither the repository, the Docker image nor the published bundle contains them.

## Published bundle

The trained models and the corpora built from the data are published as one archive, `calibr8-bundle.zip`, attached to the GitHub release named in `BUNDLE_TAG` in `src/winprob/bundle.py`. `docker compose up` downloads it once, checks it against the SHA-256 pinned in that file and installs it into Docker volumes, so the app runs without any raw data.

| Archive path | Content |
|---|---|
| `models/`, `models_valorant/` | the five fold artifacts of each game: weights, scaler, temperature, held-out matches |
| `data/dataset*.parquet` | snapshots and events of both corpora: alive counts, equipment values, clocks, event types and times. Player ids in events are replaced by pseudonyms such as `player_017`; who played is not recoverable, which events share a player is kept |
| `data/showcase_*.json` | the report of one corpus game per game, which the app opens with. CS2 keeps the names of the professional players; Valorant ranked players are renamed `Player 1` to `Player 10` |
| `data/manifest.csv`, `data/raw/manifest.csv`, `data/demo_hashes.csv` | the same files as in this repository, so the bundle routes on its own |

Per-round rosters are not published. Replacing player ids changes no number the app shows; the measurement is in `docs/DECISIONS.md`.

## In this repository

| Path | Content | Origin |
|---|---|---|
| `data/manifest.csv` | demo file name, event, team names, map | public facts about professional CS2 matches |
| `data/demo_hashes.csv` | SHA-256 of each demo | computed from the demos; contains no demo content |
| `data/raw/manifest.csv` | Valorant match UUIDs | identifiers of public matches |
| `tests/golden/*.parquet` | canonical snapshots and events (alive counts, times, kills, plant, defuse) | derived by `parse_demo` from two public tournament demos; no raw demo data |

## Files under their own licenses

- `web/src/assets/fonts/`: SIL Open Font License 1.1; the license texts are in the same folder.
- `web/.claude/skills/*`: Apache-2.0, with a `LICENSE.txt` in each skill folder.

## Getting the data

- **CS2:** public tournament demos. The file names in `data/manifest.csv` identify the matches. Run `uv run winprob build-demo-hashes` after placing them in `demo/`.
- **Valorant:** match JSONs come from the unofficial HenrikDev API, which needs a key (see `.env.example`). This API is not Riot's official API and is not covered by Riot's developer policies. It also publishes no license for the data it returns, so the JSONs are not redistributed here.

## Trademarks and endorsement

Counter-Strike and CS2 are trademarks of Valve Corporation. VALORANT is a trademark of Riot Games, Inc. Calibr8 is not affiliated with, endorsed by or sponsored by Valve or Riot Games.

Calibr8 was created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games. Riot Games does not endorse or sponsor this project.

This file describes the project's own position. It is not legal advice.
