---
name: prepare-release
description: Manual release checklist for Calibr8: version, tag, release notes, secret and local-path scan, publication items. Run only via /prepare-release.
disable-model-invocation: true
---

# Prepare a release

Read the current version from `pyproject.toml` and the last tag from `git describe --tags --abbrev=0` (there may be none yet). This skill prepares and verifies. It never tags, pushes or publishes by itself: at each such step, show the exact command and wait.

## 1. Green state

- `git status` is clean apart from the release changes.
- The definition of done in the root `AGENTS.md` passes for both Python and web.
- CI is green on `main` for the commit being released.
- With local data, list the skipped tests in the release notes.

## 2. Hygiene scan (tracked files only)

- `.env` is not tracked: `git ls-files | grep -E '(^|/)\.env$'` prints nothing.
- No secret values: `git grep -nIiE '(api[_-]?key|secret|token).{0,20}[:=]'`. Review every hit by hand; variable names alone are fine.
- No local paths: `git grep -nIiE 'C:[\\/]+Users'` prints nothing.
- No private files: `git ls-files CLAUDE.local.md docs/learning '**/settings.local.json'` prints nothing.

## 3. Publication checklist

The list is "Phase 7: portfolio completion" in `docs/plan.md`. Report which items are missing. Do not create them unasked. What each item must contain:

- `README.md`: the narrative in this order: problem → game-agnostic architecture → validation on CS2 → transfer to Valorant → calibration → attribution. The interpretation-limits section covers association vs causation, the half of the curve movement that is drift, and the lack of support for player rankings at this scale.
- `CONTRIBUTING.md`: tests, commit convention, green CI.
- The model card: data, features, metrics, calibration, limitations.
- `.env.example`: the `WINPROB_*` variables and `HENRIK_API_KEY`, without values.
- The statement of what CI does not check: the CS2 adapter on real demos and the shape of real HenrikDev responses are tested only locally, because raw game data is not in the repository.

## 4. Version and notes

- Propose `X.Y.Z` with one sentence of reasoning. The owner decides.
- Write release notes from Conventional Commits since the last tag: `git log --oneline <last-tag>..HEAD`. With no tag yet, start where the convention starts (Phase 6). Group them into feat, fix and other.
- `uv build` must succeed.
- After Phase 6 stage H, also build the Docker images. Skip this until `compose.yaml` exists.

## 5. Hand over (show, do not run)

```
git add pyproject.toml uv.lock
git commit -m "chore: release vX.Y.Z"
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin main vX.Y.Z
```