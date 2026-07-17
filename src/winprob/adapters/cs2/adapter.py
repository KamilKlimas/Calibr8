import pandas as pd
from demoparser2 import DemoParser

from winprob.core.state import RoundSnapshot


def parse_demo(demo_path, match_id: int):
    parser = DemoParser(demo_path)

    ticks = parser.parse_ticks(
        [
            "total_rounds_played",
            "game_time",
            "round_start_time",
            "is_alive",
            "team_num",
            "current_equip_value",
            "is_bomb_planted",
            "time_until_next_phase_start",
            "game_phase",
        ]
    )

    events = parser.parse_events(
        [
            "player_death",
            "bomb_planted",
            "bomb_exploded",
            "round_start",
            "round_end",
        ]
    )

    events_dict = dict(events)
    df_round_start = events_dict.get("round_start", pd.DataFrame())
    df_round_end = events_dict.get("round_end", pd.DataFrame())
    df_bomb = events_dict.get("bomb_planted", pd.DataFrame())
    df_death = events_dict.get("player_death", pd.DataFrame())

    TICKRATE = 64
    ROUND_TIME = 115
    BOMB_TIME_SEC = 40
    team_mapping = {2: "T", 3: "CT"}
    ticks["side"] = ticks["team_num"].map(team_mapping)

    df_explode = events_dict.get("bomb_exploded", pd.DataFrame())

    bounds = []

    if not df_bomb.empty and not df_explode.empty:
        explode_tick = df_explode.iloc[0]["tick"]
        plants_before = df_bomb[df_bomb["tick"] < explode_tick]
        if not plants_before.empty:
            plant_tick = plants_before.iloc[-1]["tick"]
            measured = (explode_tick - plant_tick) / BOMB_TIME_SEC
            if abs(measured - TICKRATE) > 3:
                raise ValueError(
                    f"Tickrate mismatch: measured {measured}, expected {TICKRATE}"
                )  # noqa: E501

    for _, end_row in df_round_end.iterrows():
        end_tick = end_row["tick"]

        starts_before = df_round_start[df_round_start["tick"] < end_tick]
        winner = end_row["winner"]
        if starts_before.empty or pd.isna(winner):
            continue

        start_tick = starts_before.iloc[-1]["tick"]

        bounds.append(
            {
                "id_round": len(starts_before),
                "start_tick": start_tick,
                "end_tick": end_tick,
                "winner": winner,
            }
        )

    snapshots = []

    for round in bounds:
        start_tick = round["start_tick"]
        end_tick = round["end_tick"]
        id_round = round["id_round"]
        attackers_won = round["winner"] == "T"

        bomb_plants = df_bomb[
            (df_bomb["tick"] >= start_tick) & (df_bomb["tick"] <= end_tick)
        ]

        bomb_plant_tick = bomb_plants.iloc[0]["tick"] if not bomb_plants.empty else None

        round_ticks = ticks[(ticks["tick"] >= start_tick) & (ticks["tick"] <= end_tick)]

        if round_ticks.empty:
            continue

        second_moments = list(range(int(start_tick), int(end_tick), TICKRATE))
        deaths_in_round = df_death[
            (df_death["tick"] >= start_tick) & (df_death["tick"] <= end_tick)
        ]
        event_ticks = deaths_in_round["tick"].tolist()
        if bomb_plant_tick is not None:
            event_ticks.append(bomb_plant_tick)
        moments = sorted(set(second_moments + event_ticks))

        for current_tick in moments:
            r_sec = (current_tick - start_tick) // TICKRATE

            current_players = round_ticks[round_ticks["tick"] == current_tick]

            if current_players.empty:
                continue

            t_alive = current_players[
                (current_players["side"] == "T") & (current_players["is_alive"])
            ]

            ct_alive = current_players[
                (current_players["side"] == "CT") & (current_players["is_alive"])
            ]

            players_alive_att = len(t_alive)
            players_alive_def = len(ct_alive)

            eq_value_att = int(t_alive["current_equip_value"].sum())
            eq_value_def = int(ct_alive["current_equip_value"].sum())

            objective_planted = (bomb_plant_tick is not None) and (
                current_tick >= bomb_plant_tick
            )

            if not objective_planted:
                pre_plant = max(0, ROUND_TIME - r_sec)
                post_plant = 0
            else:
                pre_plant = 0
                plant_r_sec = (bomb_plant_tick - start_tick) // TICKRATE
                post_plant = max(0, BOMB_TIME_SEC - (r_sec - plant_r_sec))

            snap = RoundSnapshot(
                id_match=match_id,
                id_round=id_round,
                r_sec=int(r_sec),
                players_alive_att=players_alive_att,
                players_alive_def=players_alive_def,
                eq_value_att=eq_value_att,
                eq_value_def=eq_value_def,
                objective_planted=objective_planted,
                pre_plant_time_left=int(pre_plant),
                post_plant_time_left=int(post_plant),
                attackers_won=attackers_won,
            )

            snapshots.append(snap)
    return snapshots
