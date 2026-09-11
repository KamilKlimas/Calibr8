from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from winprob.paths import DATA_DIR

CASE_FILENAMES = (
    "falcons-vs-vitality-m1-anubis-p1.dem",
    "marsborne-vs-iowa-stormboar-m2-anubis.dem",
)
MISSING_MATCH_START_FILENAME = "falcons-vs-vitality-m1-anubis-p2.dem"

SNAPSHOT_COLUMNS = [
    "id_match",
    "id_round",
    "id_game",
    "round_time_ms",
    "r_step_idx",
    "r_sec",
    "health_att",
    "health_def",
    "players_alive_att",
    "players_alive_def",
    "eq_value_att",
    "eq_value_def",
    "pre_plant_time_left",
    "post_plant_time_left",
    "objective_planted",
    "attackers_won",
]

EVENT_COLUMNS = [
    "id_match",
    "id_round",
    "id_game",
    "round_time_ms",
    "r_step_idx",
    "event_type",
    "actor_id",
    "victim_id",
    "actor_side",
]

SORT_COLUMNS = ["id_game", "id_round", "r_step_idx"]

SNAPSHOT_DTYPES = {
    "id_match": "int64",
    "id_round": "int64",
    "id_game": "int64",
    "round_time_ms": "int64",
    "r_step_idx": "int64",
    "r_sec": "int64",
    "health_att": "int64",
    "health_def": "int64",
    "players_alive_att": "int64",
    "players_alive_def": "int64",
    "eq_value_att": "int64",
    "eq_value_def": "int64",
    "pre_plant_time_left": "int64",
    "post_plant_time_left": "int64",
    "objective_planted": "bool",
    "attackers_won": "bool",
}

EVENT_DTYPES = {
    "id_match": "int64",
    "id_round": "int64",
    "id_game": "int64",
    "round_time_ms": "int64",
    "r_step_idx": "int64",
    "event_type": "object",
    "actor_id": "object",
    "victim_id": "object",
    "actor_side": "object",
}


def _manifest_rows() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "manifest.csv", sep=";")


def _case(filename: str) -> dict[str, Any]:
    row = _manifest_rows().loc[lambda frame: frame["demo_file"] == filename]
    if len(row) != 1:
        raise ValueError(f"Expected one manifest row for {filename!r}, got {len(row)}")

    values = row.iloc[0]
    return {
        "name": Path(filename).stem,
        "filename": filename,
        "match_id": int(values["match_id"]),
        "game_id": int(values["game_id"]),
    }


CASES = [_case(filename) for filename in CASE_FILENAMES]
MISSING_MATCH_START_CASE = _case(MISSING_MATCH_START_FILENAME)


def _records_to_frame(
    records: Sequence[Any],
    columns: list[str],
    dtypes: dict[str, str],
) -> pd.DataFrame:
    normalized_records = []
    for record in records:
        if isinstance(record, Mapping):
            normalized_records.append(dict(record))
        else:
            normalized_records.append(record.model_dump(mode="json"))

    frame = pd.DataFrame.from_records(
        normalized_records,
        columns=columns,
    )
    frame = frame.astype(dtypes)
    return frame.sort_values(
        by=SORT_COLUMNS,
        kind="stable",
    ).reset_index(drop=True)


def snapshots_to_frame(snapshots: Sequence[Any]) -> pd.DataFrame:
    return _records_to_frame(
        snapshots,
        columns=SNAPSHOT_COLUMNS,
        dtypes=SNAPSHOT_DTYPES,
    )


def events_to_frame(events: Sequence[Any]) -> pd.DataFrame:
    return _records_to_frame(
        events,
        columns=EVENT_COLUMNS,
        dtypes=EVENT_DTYPES,
    )
