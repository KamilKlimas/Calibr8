import pandas as pd
from demoparser2 import DemoParser

from winprob.core.state import RoundSnapshot


def parse_demo(demo_path, match_id: int, game_id: int):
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
            "is_coach_team",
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
    df_explode = events_dict.get("bomb_exploded", pd.DataFrame())

    df_players = set(
        pd.concat([df_death["user_steamid"], df_death["attacker_steamid"]]).unique()
    )

    TICKRATE = 64
    ROUND_TIME = 115
    BOMB_TIME_SEC = 40
    FREEZE_BUFOR = 60
    team_mapping = {2: "T", 3: "CT"}
    ticks["side"] = ticks["team_num"].map(team_mapping)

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
                )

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

    for rnd in bounds:
        start_tick = rnd["start_tick"]
        end_tick = rnd["end_tick"]
        id_round = rnd["id_round"]
        attackers_won = rnd["winner"] == "T"

        bomb_plants = df_bomb[
            (df_bomb["tick"] >= start_tick) & (df_bomb["tick"] <= end_tick)
        ]

        bomb_plant_tick = bomb_plants.iloc[0]["tick"] if not bomb_plants.empty else None

        round_ticks = ticks[(ticks["tick"] >= start_tick) & (ticks["tick"] <= end_tick)]

        if round_ticks.empty:
            continue

        round_time = (end_tick - start_tick) / TICKRATE

        if round_time > ROUND_TIME + BOMB_TIME_SEC + FREEZE_BUFOR:
            continue

        second_moments = list(range(int(start_tick), int(end_tick), TICKRATE))
        deaths_in_round = df_death[
            (df_death["tick"] >= start_tick) & (df_death["tick"] <= end_tick)
        ]
        event_ticks = deaths_in_round["tick"].tolist()
        if bomb_plant_tick is not None:
            event_ticks.append(bomb_plant_tick)
        moments = sorted(set(second_moments + event_ticks))

        for r_step_idx, current_tick in enumerate(moments):
            r_sec = (current_tick - start_tick) // TICKRATE
            round_time_ms = int(((current_tick - start_tick) * 1000) / TICKRATE)

            current_players = round_ticks[round_ticks["tick"] == current_tick]

            if current_players.empty:
                continue

            coach_present = current_players["is_coach_team"].astype(bool).any()

            t_alive = current_players[
                (current_players["side"] == "T")
                & (current_players["is_alive"])
                & (current_players["is_coach_team"] == 0)
                & (current_players["steamid"].astype(str).isin(df_players))
            ]

            ct_alive = current_players[
                (current_players["side"] == "CT")
                & (current_players["is_alive"])
                & (current_players["is_coach_team"] == 0)
                & (current_players["steamid"].astype(str).isin(df_players))
            ]

            players_alive_att = len(t_alive)
            players_alive_def = len(ct_alive)

            players_alive = players_alive_att + players_alive_def

            if players_alive > 10:
                ttmp = current_players[current_players["side"] == "T"]
                raise ValueError(
                    ttmp[
                        ["steamid", "team_num", "is_coach_team", "is_alive"]
                    ].to_string(),
                    "in df_players:",
                    ttmp["steamid"].astype(str).isin(df_players).tolist(),
                    "players alive:",
                    players_alive,
                    "att:",
                    players_alive_att,
                    "def:",
                    players_alive_def,
                    "coach_present:",
                    int(coach_present),
                )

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
                id_game=game_id,
                round_time_ms=round_time_ms,
                r_step_idx=int(r_step_idx),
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
