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
- No private files: `git ls-files CLAUDE.local.md docs/learning docs/architecture.md docs/spec.md docs/plan.md '**/settings.local.json'` prints nothing.

## 3. Publication checklist

Report which items are missing. Do not create them unasked. What each item must contain:

- `README.md`: the problem, how it works with a pipeline diagram, a demo GIF whose file is tracked, results that point to the model card instead of copying numbers, an interpretation-limits section (association vs causation, drift, no support for player rankings at this scale), setup with and without game data.
- `CONTRIBUTING.md`: tests, commit convention, green CI.
- `docs/MODEL_CARD.md`: data, features, metrics, calibration, limitations.
- `docs/DATA.md` and `LICENSE`: code license, status of the game data, the Riot disclaimer.
- `.env.example`: `HENRIK_API_KEY` without a value.
- Every relative link in the tracked Markdown files points to a tracked file.
- The statement of what CI does not check: the CS2 adapter on real demos and the shape of real HenrikDev responses are tested only locally, because raw game data is not in the repository.

## 4. Version and notes

- Propose `X.Y.Z` with one sentence of reasoning. The owner decides.
- Write release notes from Conventional Commits since the last tag: `git log --oneline <last-tag>..HEAD`. With no tag yet, start at the first Conventional Commit. Group them into feat, fix and other.
- `uv build` must succeed.
- `docker build -t calibr8 .` must succeed.

## 4a. Release bundle (only when models or corpora changed)

- `uv run winprob build-bundle` writes `dist/calibr8-bundle.zip` and prints its SHA-256.
- Privacy check before anything leaves the machine: no real player id from the local events or rosters parquets occurs in any unpacked member, and the Valorant showcase lists only `Player N` names.
- Bump `BUNDLE_TAG` (`bundle-vN`) and set `BUNDLE_SHA256` in `src/winprob/bundle.py`. Never reuse a tag: a cached older archive under the same URL would fail the checksum.
- Check a clean start from a copy of the tracked files only, with the archive served by a local mirror: `WINPROB_BUNDLE_URL=http://host.docker.internal:<port>/calibr8-bundle.zip docker compose -p calibr8-check up --build`. Both showcases must open and a CS2 upload must end in a report.
- Show, do not run, after the commit with the new pin is pushed: `gh release create bundle-vN dist/calibr8-bundle.zip --title "Model bundle N" --notes "<artifact ids of both games>"`. Downloads work for anonymous users only once the repository is public.

## 5. Hand over (show, do not run)

```
git add pyproject.toml uv.lock
git commit -m "chore: release vX.Y.Z"
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin main vX.Y.Z
```