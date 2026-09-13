# parse_demo golden files

Generated from commit `ccc6fb4`, before any `parse_demo` refactor.
If these files are ever regenerated, record the new commit here: a golden
file whose origin is unknown is a snapshot, not a baseline.

Command used:

```powershell
uv run python -m tests.probes.probe_parse_demo_golden
```

The characterization test never creates or updates these files. If a golden file
is missing, the test fails and instructs to run the probe manually.
