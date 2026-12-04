# Data

The code is licensed under Apache-2.0 (see `LICENSE`). That license covers the code only. It grants no rights to the game data the code reads, which belongs to its owners.

## Not in this repository

- CS2 demos (`.dem`)
- Valorant match JSONs
- corpus parquets built from them
- trained model artifacts

They stay on the owner's machine. The Docker image does not contain them either: `compose.yaml` mounts them from the host.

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
