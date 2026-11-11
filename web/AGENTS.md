# web/AGENTS.md

Rules for `web/`. The root `AGENTS.md` applies in full. Before writing React code, read `web/.claude/skills/frontend-patterns/SKILL.md`; before changing CSS, read `web/.claude/skills/styling-patterns/SKILL.md`.

## State today

A Vite `react-ts` app built stage by stage. The frontend stages (C–H) and their done-criteria are in `docs/plan.md`. A part that is not checked there is not done, even if some of its files already exist.

Versions and compiler flags are in `package.json` and the tsconfigs. One non-obvious choice: linting uses ESLint rather than Oxlint, because `eslint-plugin-react-hooks` 7 brings the React Compiler rules (`purity`, `refs`, `set-state-in-render`, `static-components`) that catch render-purity bugs.

## Commands (run in `web/`)

| Goal | Command |
|---|---|
| install | `npm ci` |
| lint | `npm run lint` (`eslint . --max-warnings 0`) |
| build | `npm run build` (`tsc -b && vite build`) |
| dev | `npm run dev` (proxies `/api` to the API server on `127.0.0.1:8000`) |
| API types | `npm run gen:api` (regenerates `src/api/generated/` from `openapi.json`; CI fails while they differ) |

A change is done when `npm run lint` and `npm run build` both pass. `--max-warnings 0` matters: `exhaustive-deps` is only a warning in the config, and plain `eslint .` exits 0 on warnings.

Windows: stop every node process, including `npm run dev`, before `npm ci`. Otherwise it fails with `EPERM` on Rolldown's `.node` file and leaves `node_modules` half-installed.

## Dependencies

- Create or update the lock file only with a 7-day cooldown: `npm install --before=<date 7 days ago>`. A freshly published version is when a hijacked package does its damage.
- CI installs with `npm ci` from the lock file. Dependabot applies the same cooldown.

## Rules

- The frontend only displays. The backend computes every number: probabilities, `delta_p`, the threshold, calibration in percentage points. Domain logic in TypeScript is an architecture bug.
- Compute derived state during render. Never store it in `useState` and sync it with `useEffect`.
- Server state is a different kind of state. It goes through TanStack Query (`src/api/useReport.ts`, client defaults in `src/api/queryClient.ts`), never through hand-rolled `useState` and `useEffect`. A query key holds everything the request depends on.
- Keys come from stable ids (`event_id`, `id_round`), never from the index. Reset a panel's state with `key`.
- Never mutate state or report data; sort and filter copies. The file input is uncontrolled. Hook order and component structure are checked by `npm run lint` (react-hooks 7).
- No `any` and no `as` on network data, because TypeScript cannot see what arrives over the network.
- Presentation must be honest:
  - Label axes and legends with team names, not roles.
  - Call the threshold the highlight (significance) threshold, never "noise": it contains model noise and the honest passage of time.
  - Show the calibration of the fold that served the report. A pooled number understates a single fold's error.
  - Next to Δp, state that it measures association, not causation.
  - Never show a player ranking from a single game.

## Data contract

- The report JSON comes from the backend. `src/winprob/report/schema.py` is the source of truth, and the fields are described in `docs/spec.md`.
- One game per report. `p` and `delta_p` are P(attackers win); `p_by_team` and `delta_p_by_team` give the same numbers for each team, computed by the backend. Show the team frame and never compute `1 - p` in TypeScript. `attacking_team_id` on each round says which role a team plays.
- Types:
  - Generated from OpenAPI by `@hey-api/openapi-ts` (pinned exactly) into `src/api/generated/`. Never edit them by hand. The chain is `report/schema.py` -> `uv run python -m winprob.api.openapi` -> `openapi.json` -> `npm run gen:api` -> `src/api/generated/`. A Python unit test fails while `openapi.json` is stale, and CI fails while the generated files are.
  - Import types from `src/api/report.ts`, which wraps the generated ones in `DeepReadonly`, because the generator does not emit `readonly`.
  - The `overrides` entry for `js-yaml` under `@hey-api/json-schema-ref-parser` patches a security advisory. Remove it once a stable generator release drops that exact pin.