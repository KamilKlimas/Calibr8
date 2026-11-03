---
name: backend-patterns
description: Use before changing code in src/winprob/: CS2 or Valorant adapters, the canonical schema, corpus building, seq/ (model, calibration, artifacts, inference), report/, the CLI, or the planned api/. Pre-change checklist plus pointers to known domain pitfalls.
---

# Backend patterns

The rules live in the root `AGENTS.md` ("Non-negotiable rules") and in `src/winprob/AGENTS.md`. This skill is the procedure for applying them to a concrete change, plus the pitfall reference. It does not restate the rules.

## Before changing anything, answer these

| Question | If yes |
|---|---|
| Does it touch `FEATURE_COLUMNS`, their order, or how a feature is computed? | rule "`FEATURE_COLUMNS` is a contract" |
| Can it change what `parse_demo` returns? | rule "Golden tests stay byte-identical": stop and ask the owner |
| Does it touch `report/schema.py`? | `reference.md`, "Report invariants" |
| Is there a new way for input to be wrong, or a new impossible state? | "Errors" in `src/winprob/AGENTS.md` and rule "Fail loud" |
| Does it handle ticks, T/CT, revives or side switches? | rule "Game specifics stay in adapters" |
| Does it add numeric logic? | rule "The report layer assembles; it does not compute" |
| Does it drop rows or rounds? | rule "Measure before filtering" |
| Does anything pick an epoch, threshold, variant or fold? | rule "Never select anything on a test fold" |
| Does it add an import or a path? | "Dependency direction" and "Code patterns" in `src/winprob/AGENTS.md` |

When a rule needs an owner decision, stop before writing code and say which rule and why.

## Done

The definition of done in the root `AGENTS.md`.

## Reference

Read [reference.md](reference.md) when touching:

- the CS2 adapter or `demoparser2` data: "CS2 pitfalls"
- the Valorant adapter or HenrikDev data: "Valorant pitfalls"
- cross-game metrics: "Comparing games"
- `seq/`: "Artifacts and inference"
- `core/attribution.py`: "Attribution invariants"
- `report/`: "Report invariants"
- the planned `api/`: "Planned HTTP API contract"
