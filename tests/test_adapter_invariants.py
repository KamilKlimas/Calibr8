from pathlib import Path

import pandas as pd
import pytest

from winprob.adapters.cs2.adapter import parse_demo
from winprob.core.events import EventType, Side

DEMO_PATH = Path("demo/ninjas-in-pyjamas-vs-k27-m1-ancient.dem")


@pytest.fixture(scope="module")
def parsed_demo_data():
    if not DEMO_PATH.exists():
        pytest.skip(f"Demo file missing: {DEMO_PATH}")

    snapshots, events = parse_demo(str(DEMO_PATH), match_id=1, game_id=1)

    df_snap = pd.DataFrame([s.model_dump() for s in snapshots])
    df_ev = pd.DataFrame([e.model_dump() for e in events])

    return df_snap, df_ev


@pytest.fixture
def deaths_data(parsed_demo_data):
    _, df_ev = parsed_demo_data
    return df_ev[df_ev["event_type"].isin([EventType.KILL, EventType.DEATH_NO_ACTOR])]


def test_step_indices_are_continuous(parsed_demo_data):
    df_snap, _ = parsed_demo_data

    for (g_id, r_id), group in df_snap.groupby(["id_game", "id_round"]):
        steps = group["r_step_idx"].sort_values().tolist()
        expected_steps = list(range(len(steps)))

        assert steps == expected_steps, (
            f"Gap in r_step_idx numbering in game {g_id}, round {r_id}"
        )


def test_every_event_ties_to_curve(parsed_demo_data):
    df_snap, df_ev = parsed_demo_data
    snap_dict = {
        (row["id_game"], row["id_round"], row["r_step_idx"]): row["round_time_ms"]
        for _, row in df_snap.iterrows()
    }

    for _, ev in df_ev.iterrows():
        g_id = ev["id_game"]
        r_id = ev["id_round"]
        step = ev["r_step_idx"]
        ev_time = ev["round_time_ms"]

        assert (g_id, r_id, step) in snap_dict, (
            f"Missing snapshot for event (game {g_id}, round {r_id}, step {step})"
        )

        assert (g_id, r_id, step - 1) in snap_dict, (
            f"Missing previous snapshot (game {g_id}, round {r_id}, step {step - 1})"
        )

        assert ev_time == snap_dict[(g_id, r_id, step)], (
            f"Time mismatch in ms (game {g_id}, round {r_id}, step {step})"
        )


def test_kill_mechanics(parsed_demo_data):
    df_snap, df_ev = parsed_demo_data

    kills = df_ev[df_ev["event_type"] == EventType.KILL]

    for _, kill in kills.iterrows():
        g_id = kill["id_game"]
        r_id = kill["id_round"]
        step = kill["r_step_idx"]
        a_side = kill["actor_side"]

        s_prev = df_snap[
            (df_snap["id_game"] == g_id)
            & (df_snap["id_round"] == r_id)
            & (df_snap["r_step_idx"] == step - 1)
        ].iloc[0]
        s_curr = df_snap[
            (df_snap["id_game"] == g_id)
            & (df_snap["id_round"] == r_id)
            & (df_snap["r_step_idx"] == step)
        ].iloc[0]

        diff_att = s_curr["players_alive_att"] - s_prev["players_alive_att"]
        diff_def = s_curr["players_alive_def"] - s_prev["players_alive_def"]

        assert diff_att + diff_def == -1, (
            f"Total alive did not drop by 1 (game {g_id}, round {r_id}, step {step})"
        )

        is_actor_att = a_side == Side.ATTACKERS
        expected_diff_att = 0 if is_actor_att else -1
        expected_diff_def = -1 if is_actor_att else 0

        assert diff_att == expected_diff_att and diff_def == expected_diff_def, (
            f"Wrong victim diff {a_side}, att: {diff_att}, def: {diff_def})"
        )


def test_no_double_deaths_in_round(deaths_data):
    for (g_id, r_id), group in deaths_data.groupby(["id_game", "id_round"]):
        victims = group["victim_id"].dropna()
        assert len(victims) == victims.nunique(), (
            f"Player died twice in game {g_id}, round {r_id}!"
        )


def test_max_10_deaths_per_round(deaths_data):
    for (g_id, r_id), group in deaths_data.groupby(["id_game", "id_round"]):
        assert len(group) <= 10, (
            f"Recorded {len(group)} deaths in game {g_id}, round {r_id} (max 10)!"
        )


def test_strong_invariant_total_deaths_match_final_alive(parsed_demo_data, deaths_data):
    df_snap, _ = parsed_demo_data

    for (g_id, r_id), snap_group in df_snap.groupby(["id_game", "id_round"]):
        last_snap = snap_group.sort_values("r_step_idx").iloc[-1]
        final_alive = last_snap["players_alive_att"] + last_snap["players_alive_def"]

        round_deaths = len(
            deaths_data[
                (deaths_data["id_game"] == g_id) & (deaths_data["id_round"] == r_id)
            ]
        )

        assert round_deaths == 10 - final_alive, (
            f"Balance mismatch in game {g_id}, round {r_id}: {round_deaths} grouped deaths, but {final_alive} players alive at the end"  # noqa: E501
        )


def test_alive_players_never_increase(parsed_demo_data):
    df_snap, _ = parsed_demo_data

    for (g_id, r_id), group in df_snap.groupby(["id_game", "id_round"]):
        group = group.sort_values("r_step_idx")
        total_alive = group["players_alive_att"] + group["players_alive_def"]

        assert total_alive.is_monotonic_decreasing, (
            f"Total alive players increased during game {g_id}, round {r_id}"
        )
