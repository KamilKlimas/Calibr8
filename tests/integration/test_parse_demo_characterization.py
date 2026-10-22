from pathlib import Path

import pandas as pd
import pandas.testing as pdt
import pytest

from tests.support.parse_demo_golden import (
    CASES,
    MISSING_MATCH_START_CASE,
    events_to_frame,
    snapshots_to_frame,
)
from winprob.adapters.cs2.adapter import parse_demo
from winprob.adapters.cs2.validation import MatchStartMissing
from winprob.paths import DEMO_DIR, PROJECT_ROOT


def golden_path(case: dict, result_type: str) -> Path:
    return PROJECT_ROOT / "tests" / "golden" / f"{case['name']}.{result_type}.parquet"


@pytest.mark.parametrize(
    "case",
    CASES,
    ids=lambda case: case["name"],
)
def test_parse_demo_matches_golden(case: dict) -> None:
    demo_path = DEMO_DIR / case["filename"]

    if not demo_path.exists():
        pytest.skip(f"Demo file missing: {demo_path}")

    snapshots_path = golden_path(case, "snapshots")
    events_path = golden_path(case, "events")
    missing_paths = [
        path for path in (snapshots_path, events_path) if not path.exists()
    ]

    if missing_paths:
        pytest.fail(
            "Golden files are missing. Run the probe manually with "
            "`uv run python -m tests.probes.probe_parse_demo_golden`. "
            f"Missing: {', '.join(str(path) for path in missing_paths)}"
        )

    snapshots, events = parse_demo(
        demo_path=str(demo_path),
        match_id=case["match_id"],
        game_id=case["game_id"],
    )

    actual_snapshots = snapshots_to_frame(snapshots)
    actual_events = events_to_frame(events)
    expected_snapshots = snapshots_to_frame(
        pd.read_parquet(snapshots_path).to_dict(orient="records")
    )
    expected_events = events_to_frame(
        pd.read_parquet(events_path).to_dict(orient="records")
    )

    pdt.assert_frame_equal(actual_snapshots, expected_snapshots)
    pdt.assert_frame_equal(actual_events, expected_events)


def test_parse_demo_without_match_start_raises() -> None:
    demo_path = DEMO_DIR / MISSING_MATCH_START_CASE["filename"]

    if not demo_path.exists():
        pytest.skip(f"Demo file missing: {demo_path}")

    with pytest.raises(MatchStartMissing):
        parse_demo(
            demo_path=str(demo_path),
            match_id=MISSING_MATCH_START_CASE["match_id"],
            game_id=MISSING_MATCH_START_CASE["game_id"],
        )
