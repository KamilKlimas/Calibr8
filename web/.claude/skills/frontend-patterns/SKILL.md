---
name: frontend-patterns
description: Use when writing or changing React code in web/: components, state, the win-probability chart or data fetching. How the existing pieces (state, server state, chart) are built within the web/ rules.
---

# Frontend patterns

The rules (logic only in the backend, derived state, keys, purity, network types, honest presentation) are in `web/AGENTS.md`. This skill covers how the existing pieces are built, so a change follows the same patterns. It does not restate the rules.

## State

- There is no `useEffect` in the codebase; keep it that way. Before adding `useState`, check whether the value can be computed during render.

## Server state (reads, upload and job polling exist)

- TanStack Query: `useQuery` for reads (exists: `useReport`), `useMutation` for the upload and the Valorant match id (exists: `submitUpload`, `useStartValorantMatch`), `refetchInterval` as a function for job polling (exists: `useJob`).
- Do not pass the query's `signal` to `fetch` for a request the server finishes anyway: the report endpoint is a plain `def`, so aborting saves the server nothing and throws away a result the cache could keep.
- The hand-written `useEffect` fetch of F4a was a deliberate exercise in the response race and is gone. Do not bring it back.

## Chart (`src/components/WinProbChart.tsx`)

- Recharts. The Y axis is fixed to [0, 1], with a reference line at 0.5.
- The curve is `monotoneX` by default; an "exact steps" toggle switches it to `stepAfter`, which shows that the probability changes only at steps.
- Draw events as `ReferenceDot` with a custom tooltip showing the event type, the sides and Δp.
- Axis, legend, threshold label and calibration note follow "Presentation must be honest" in `web/AGENTS.md`. `attacking_team_id` maps the attackers' frame to a team for each round.

## Done

As in `web/AGENTS.md`, including the dependency cooldown.
