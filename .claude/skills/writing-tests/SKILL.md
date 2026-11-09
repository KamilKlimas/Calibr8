---
name: writing-tests
description: Use when writing, changing or reviewing tests in tests/ (unit, integration, golden, or API tests). Layout, house test style, shared helpers and golden-reference rules.
paths:
  - "tests/**"
---

# Writing tests

## Layout

- `tests/unit/`: no external data. These are the only tests CI runs.
- `tests/integration/`: need `demo/` and `data/*.parquet`. Fixtures in `conftest.py` call `pytest.skip` when the files are missing.
- `tests/golden/`: tracked reference parquets. They are kept despite the parquet ignore rules by `!tests/golden/*.parquet`.
- `tests/support/`: shared builders and fakes.
- `tests/probes/`: scripts that generate golden references or measure the running system. They are run by hand and are not tests.
- Import helpers as `from tests.support.canonical import ...`; `tests` is a package.

## Style

- The two hard rules are in `AGENTS.md` ("Tests"). "No comments" includes module docstrings and section comments.
- Name examples:
  - `test_no_corpus_match_is_scored_by_a_fold_that_trained_on_it`
  - `test_game_outside_the_corpus_goes_to_the_fixed_fold`
  - `test_missing_file_is_an_os_error_not_a_rejection`
  - `test_bomb_check_samples_only_the_first_explosion`
  - `test_file_info_outside_the_file_means_truncated`
- Use plain `assert`.
- `pytest.raises(SpecificClass)` checks the exception class. Often also check that it is a subclass of `InputRejected` or `EngineError` (`test_validation_errors_are_input_rejected`).
- Use `@pytest.mark.parametrize` for rejection paths and tolerance edges, e.g. tickrate 62/66 passes and 60/68/128 fails.
- Use `tmp_path` for files such as demo headers and artifacts.

## What to test

- Test properties and invariants, not copied numbers. Examples:
  - `r_step_idx` has no gaps;
  - sequence lengths sum to the row count;
  - the round balance residual is 0;
  - a game is never routed to a fold that trained on it.
- A test must be able to fail. The causality test has a second assertion: changing features after t does change the logits after t. The positive control, a deliberately non-causal model, lives outside the suite.
- Pin known behavior with a test, even when it is debt ("only the first plant is sampled"), so that a change cannot slip through silently.

## Helpers and fakes

- `tests/support/canonical.py`: `snapshot(...)`, `kill(...)`, `explosion(...)` and `metadata_for(rounds=..., players=...)` build valid canonical objects with sensible defaults.
- `tests/support/fold_artifacts.py`: `save_fold(models_dir, fold, test_match_ids, n_rows, temperature)` writes a tiny real artifact (LSTM `hidden=8`, `torch.manual_seed(0)`) into `tmp_path`.
- `tests/support/parse_demo_golden.py` converts parser output into frames that can be compared with the references.
- Fakes satisfy the protocol, and a test proves it: `assert isinstance(ScriptedPredictor({}), WinProbModel)`. Report tests use `ScriptedPredictor` with fixed curves, never a real model.

## Golden references

- They were generated from commit `ccc6fb4`, before any `parse_demo` refactor.
- The test never creates or updates references. If a reference is missing, the test fails with instructions to run the probe manually.
- Regeneration happens only after the owner decides the output change is intended (rule "Golden tests stay byte-identical"). The owner runs `make golden`; the agent's settings deny it. Then record the new source commit in `tests/golden/README.md`: a golden without known provenance is a snapshot, not a baseline.

## API tests

- Use FastAPI's `TestClient` in plain pytest, as a context manager (`with TestClient(app) as client`), because only then does `lifespan` run.
- Build the app with `create_app(fake_loader, games)`, never with real artifacts (`tests/unit/test_api_app.py`).
- Job endpoint tests cover status transitions, 404 for an unknown id, 413 for an oversized file, and `InputRejected` becoming `failed` with a reason. A new job endpoint gets the same coverage.
- Replace the pipeline with a fast fake. Never parse a real demo in API tests.
- Never call HenrikDev in a test: inject a fake through `make_fetcher` in `create_app`, or a fake `get` into `HenrikMatchSource`.

## Before you report

The definition of done and the note on skipped tests in the root `AGENTS.md` ("Definition of done", "Data boundary").