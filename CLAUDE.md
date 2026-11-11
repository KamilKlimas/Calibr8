@AGENTS.md

## Claude Code

- `src/winprob/CLAUDE.md` and `web/CLAUDE.md` import their own `AGENTS.md`. They load the first time you read or edit a file in that subtree, so before planning a change in `src/winprob/` or `web/`, open a file there.
- Project skills (loaded by their description, or invoked with `/name`):
  - `writing-tests`: anything in `tests/`
  - `backend-patterns`: changes in `src/winprob/` (nested; available after the first file in `src/winprob/` is touched)
  - `frontend-patterns`: changes in `web/` (nested; same rule)
  - `styling-patterns`: CSS changes in `web/` (nested; same rule)
  - `prepare-release`: manual only, `/prepare-release`
- Check what is loaded with `/memory` and `/context`.