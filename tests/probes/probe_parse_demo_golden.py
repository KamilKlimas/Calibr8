from tests.support.parse_demo_golden import (
    CASES,
    events_to_frame,
    snapshots_to_frame,
)
from winprob.adapters.cs2.adapter import parse_demo
from winprob.paths import DEMO_DIR, PROJECT_ROOT


def main() -> None:
    golden_dir = PROJECT_ROOT / "tests" / "golden"
    golden_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for case in CASES:
        demo_path = DEMO_DIR / case["filename"]

        if not demo_path.exists():
            raise FileNotFoundError(f"Demo file missing: {demo_path}")

        snapshots, events = parse_demo(
            demo_path=str(demo_path),
            match_id=case["match_id"],
            game_id=case["game_id"],
        )

        snapshots_frame = snapshots_to_frame(snapshots)
        events_frame = events_to_frame(events)

        snapshots_path = golden_dir / f"{case['name']}.snapshots.parquet"
        events_path = golden_dir / f"{case['name']}.events.parquet"

        snapshots_frame.to_parquet(
            snapshots_path,
            index=False,
        )
        events_frame.to_parquet(
            events_path,
            index=False,
        )

        print(f"Saved {snapshots_path} ({len(snapshots_frame)} rows)")
        print(f"Saved {events_path} ({len(events_frame)} rows)")


if __name__ == "__main__":
    main()
