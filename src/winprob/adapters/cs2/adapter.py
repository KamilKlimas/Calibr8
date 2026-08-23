"""CS2 adapter: turns a parsed demo into canonical snapshots and events.

`parse_demo` is the only entry point; everything else here is a helper called from
inside it. Its output is `RoundSnapshot` and `RoundEvent` objects, and that is where
CS2 vocabulary stops. Nothing downstream of this module knows about ticks, steamids,
T/CT or demoparser2.

Rounds are rejected rather than repaired. A round with no tick data, with a
physically impossible duration, or with an alive count that goes up is dropped
whole, because a partly repaired round keeps a label that no longer describes it.
See docs/INTERNALS.md.
"""

import logging
from typing import Any, cast

import pandas as pd
from demoparser2 import DemoParser

from winprob.core.events import EventType, RoundEvent, Side
from winprob.core.state import RoundSnapshot

SIDE_BY_TEAM = {2: "T", 3: "CT"}
"""Raw `team_num` from the demo to CS2 side names."""

CANONICAL_SIDE_BY_TEAM = {
    "T": Side.ATTACKERS,
    "CT": Side.DEFENDERS,
}
"""CS2 side names to the game-agnostic `Side` the core works in."""

TICKRATE = 64
"""Server ticks per second. Fixed for CS2, and measured per demo in `parse_demo`."""

ROUND_TIME = 115
"""Seconds on the round clock before the objective is planted."""

BOMB_TIME_SEC = 40
"""Seconds the bomb ticks down after being planted."""

FREEZE_BUFOR = 60
"""Tolerance added to the round-length filter. Not a real game value."""

logger = logging.getLogger(__name__)


def time_ms(current_tick: int, start_tick: int) -> int:
    """Converts a tick offset from round start into milliseconds at `TICKRATE`."""
    return int(((current_tick - start_tick) * 1000) / TICKRATE)


def filter_by_tick(df: pd.DataFrame, start_tick: int, end_tick: int) -> pd.DataFrame:
    """Keeps the rows of `df` whose tick falls in a closed interval.

    Args:
        df: Any frame with a `tick` column. An empty frame is returned unchanged,
            since it may carry no columns at all.
        start_tick: First tick to keep, inclusive.
        end_tick: Last tick to keep, inclusive.

    Returns:
        The matching rows. Callers that mutate the result copy it first.
    """
    if df.empty:
        return df
    return df[(df["tick"] >= start_tick) & (df["tick"] <= end_tick)]


def get_round_bounds(
    df_round_start: pd.DataFrame,
    df_round_end: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Pairs every decided round end with the round start that preceded it.

    A round runs from the last `round_start` before its `round_end`. Ends with no
    preceding start, or with no winner, are warmup artefacts and are skipped.

    Args:
        df_round_start: `round_start` events; requires `tick`.
        df_round_end: `round_end` events; requires `tick` and `winner`.

    Returns:
        One dict per round, in demo order, with keys `id_round`, `start_tick`,
        `end_tick` and `winner`. `id_round` counts the `round_start` events seen so
        far, so it is not contiguous and means nothing outside one game. See
        docs/INTERNALS.md.
    """
    bounds = []

    for _, end_row in df_round_end.iterrows():
        end_tick = end_row["tick"]
        starts_before = df_round_start[df_round_start["tick"] < end_tick]
        winner = end_row["winner"]
        if starts_before.empty or pd.isna(winner):
            continue

        if winner not in ("T", "CT"):
            raise ValueError(f"Unexpected winner value: {winner}")

        start_tick = starts_before.iloc[-1]["tick"]

        bounds.append(
            {
                "id_round": len(starts_before),
                "start_tick": start_tick,
                "end_tick": end_tick,
                "winner": winner,
            }
        )
    return bounds


def build_side_map(
    round_ticks: pd.DataFrame,
    real_players: set[str],
) -> dict[str, Side]:
    """Maps every real player to the side they played on in this one round.

    Called per round on purpose: sides swap at halftime, and a per-match mapping
    would flip the sign of every WPA number for half of a player's rounds.

    Args:
        round_ticks: Tick rows for one round; requires `is_coach_team`, `steamid`
            and `team_num`. `steamid` is `uint64` here and is cast to `str` before
            matching, because `real_players` holds strings.
        real_players: Steamids, as strings, of everyone who killed or died anywhere
            in the demo. Filters out observers and stale entities.

    Returns:
        `{steamid: Side}` for every player who passed both filters.

    Raises:
        ValueError: If a player appears on two different teams inside one round,
            which means the round boundaries span a side swap; or if some
            `team_num` has no side mapping.
    """
    players = round_ticks[
        (round_ticks["is_coach_team"] == 0)
        & (round_ticks["steamid"].astype(str).isin(real_players))
    ].copy()

    players["steamid"] = players["steamid"].astype(str)

    team_counts_by_player = players.groupby("steamid")["team_num"].nunique()
    if (team_counts_by_player > 1).any():
        bad_players = team_counts_by_player[team_counts_by_player > 1]
        raise ValueError(
            "Players assigned to multiple teams:",
            bad_players.to_dict(),
        )

    player_side = (
        players.groupby("steamid")["team_num"]
        .first()
        .map(SIDE_BY_TEAM)
        .map(CANONICAL_SIDE_BY_TEAM)
    )

    if player_side.isna().any():
        raise ValueError(
            "Some players have no side mapping:",
            player_side[player_side.isna()].index.tolist(),
        )
    # Keys are str because the steamid column was cast above; the pandas stubs
    # only know to promise Hashable.
    return cast(dict[str, Side], player_side.to_dict())


def _get_steamid(row: pd.Series, col: str) -> str | None:
    """Reads a steamid from a row, returning None for missing, NaN or empty.

    The per-round event frame is several event types concatenated, so it holds the
    union of their columns and a column that does not apply to this row is either
    absent or NaN. Collapsing all three cases to None lets callers test the result
    with a plain `if`.
    """
    val = row.get(col)
    if pd.isna(val) or val == "":
        return None
    return str(val)


def emit_events(
    match_id: int,
    game_id: int,
    id_round: int,
    round_events: pd.DataFrame,
    start_tick: int,
    step_dict_by_tick: dict[int, int],
    player_side_map: dict[str, Side],
) -> list[RoundEvent]:
    """Translates one round's raw demo events into canonical `RoundEvent` objects.

    Actor extraction is written out per event type rather than shared, because the
    raw frames use `user_steamid` for the victim of a kill and for the actor of a
    plant. Anomalies are collected and raised once at the end, so a single parse
    reports every problem instead of stopping at the first.

    Args:
        match_id: Series identifier.
        game_id: Game identifier within the series.
        id_round: Round identifier within the game.
        round_events: This round's raw events concatenated across types, with an
            `event_type` column holding the raw parser name. Missing columns and
            NaN are expected, since the types have different schemas.
        start_tick: Tick the round started on, used to convert ticks to round time.
        step_dict_by_tick: `tick -> r_step_idx` for every snapshot that was actually
            emitted. Membership doubles as the test for whether an event has a point
            on the curve.
        player_side_map: Output of `build_side_map` for this round.

    Returns:
        One `RoundEvent` per translated event, in the order they appear in
        `round_events`.

    Raises:
        ValueError: If any event has no emitted snapshot on its tick, carries an
            unknown raw type, or has an actor missing from `player_side_map`. All
            offending events are collected first and reported together.
    """
    events, anomalies = [], []

    for _, row in round_events.iterrows():
        tick = row["tick"]
        raw_type = row.get("event_type")
        round_time_ms = time_ms(tick, start_tick)

        if tick not in step_dict_by_tick:
            anomalies.append(
                {
                    "id_match": match_id,
                    "id_game": game_id,
                    "id_round": id_round,
                    "tick": tick,
                    "round_time_ms": round_time_ms,
                    "event_type": raw_type,
                    "reason": "tick not in step_dict_by_tick",
                }
            )
            continue

        actor, victim, can_type = None, None, None

        match raw_type:
            case "player_death":
                actor, victim = (
                    _get_steamid(row, "attacker_steamid"),
                    _get_steamid(row, "user_steamid"),
                )
                can_type = EventType.KILL if actor else EventType.DEATH_NO_ACTOR
            case "bomb_planted":
                actor, can_type = _get_steamid(row, "user_steamid"), EventType.PLANT
            case "bomb_defused":
                actor, can_type = _get_steamid(row, "user_steamid"), EventType.DEFUSE
            case "bomb_exploded":
                can_type = EventType.EXPLODE
            case _:
                anomalies.append(
                    {
                        "id_match": match_id,
                        "id_game": game_id,
                        "id_round": id_round,
                        "tick": tick,
                        "round_time_ms": round_time_ms,
                        "event_type": raw_type,
                        "reason": f"unknown event_type: {raw_type}",
                    }
                )
                continue

        actor_side = None
        if actor:
            if actor not in player_side_map:
                anomalies.append(
                    {
                        "id_match": match_id,
                        "id_game": game_id,
                        "id_round": id_round,
                        "tick": tick,
                        "round_time_ms": round_time_ms,
                        "event_type": raw_type,
                        "reason": f"actor {actor} missing in player_side_map",
                    }
                )
                continue
            actor_side = player_side_map[actor]

        events.append(
            RoundEvent(
                id_match=match_id,
                id_round=id_round,
                id_game=game_id,
                round_time_ms=round_time_ms,
                r_step_idx=step_dict_by_tick[tick],
                event_type=can_type,
                actor_id=actor,
                victim_id=victim,
                actor_side=actor_side,
            )
        )

    if anomalies:
        raise ValueError(f"Anomalies detected ({len(anomalies)}): {anomalies}")

    return events


def parse_demo(
    demo_path: str,
    match_id: int,
    game_id: int,
) -> tuple[list[RoundSnapshot], list[RoundEvent]]:
    """Parses one CS2 demo into canonical snapshots and events.

    Snapshots are sampled once per second and again on every event tick, so every
    event has a state immediately before and after it. `r_step_idx` counts emitted
    snapshots rather than candidate moments, so it never has gaps.

    Rounds are dropped whole, never repaired, when they have no tick data, run
    longer than a CS2 round physically can, or contain an alive count that rises.
    Dropped rounds are reported on stdout, as are deaths discarded during cleanup.

    Args:
        demo_path: Path to the `.dem` file.
        match_id: Series identifier, shared by every game of one match. The
            grouping key for leakage-safe splits.
        game_id: Identifier of this demo within the series.

    Returns:
        `(snapshots, events)`, covering only the rounds that survived the filters.
        Events reference snapshots by `(id_round, r_step_idx)`.

    Raises:
        ValueError: If the tickrate measured from the bomb timer disagrees with
            `TICKRATE`, if more than ten players are alive at a sampled moment, or
            if `build_side_map` or `emit_events` reject the round's data.
    """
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
            "health",
        ]
    )

    parsed_events = parser.parse_events(
        [
            "player_death",
            "bomb_planted",
            "bomb_defused",
            "bomb_exploded",
            "round_start",
            "round_end",
        ]
    )

    events_dict = dict(parsed_events)
    df_round_start = events_dict.get("round_start", pd.DataFrame())
    df_round_end = events_dict.get("round_end", pd.DataFrame())
    df_bomb = events_dict.get("bomb_planted", pd.DataFrame())
    df_defuse = events_dict.get("bomb_defused", pd.DataFrame())
    df_death = events_dict.get("player_death", pd.DataFrame())
    df_explode = events_dict.get("bomb_exploded", pd.DataFrame())

    if not df_death.empty:
        missing_victim = df_death["user_steamid"].isna() | (
            df_death["user_steamid"] == ""
        )
        missing_count = missing_victim.sum()
        if missing_count > 0:
            logger.info(
                f"[M:{match_id} G:{game_id}] Dropped {missing_count} deaths (no victim)"
            )
            df_death = df_death[~missing_victim].copy()

    if not df_death.empty:
        df_players = set(
            pd.concat([df_death["user_steamid"], df_death["attacker_steamid"]]).unique()
        )
    else:
        raise ValueError(f"[M:{match_id} G:{game_id}] No players found in deaths")

    ticks["side"] = ticks["team_num"].map(SIDE_BY_TEAM)
    unique_ticks = ticks.drop_duplicates(subset=["tick"]).sort_values("tick")
    median_time_diff = unique_ticks["game_time"].diff().median()

    if pd.isna(median_time_diff) or median_time_diff <= 0:
        raise ValueError(f"[M:{match_id} G:{game_id}] can't measure tickrate.")

    measured_tickrate = 1.0 / median_time_diff
    if abs(measured_tickrate - TICKRATE) > 3:
        raise ValueError(
            f"[M:{match_id} G:{game_id}] Tickrate mismatch:{measured_tickrate:.4f}"
        )

    if not df_bomb.empty and not df_explode.empty:
        explode_tick = df_explode.iloc[0]["tick"]
        plants_before = df_bomb[df_bomb["tick"] < explode_tick]
        if not plants_before.empty:
            plant_tick = plants_before.iloc[-1]["tick"]
            measured = (explode_tick - plant_tick) / BOMB_TIME_SEC
            if abs(measured - TICKRATE) > 3:
                raise ValueError(
                    f"[M:{match_id} G:{game_id}] Tickrate mismatch:{measured}"
                )

    bounds = get_round_bounds(df_round_start, df_round_end)

    if not df_death.empty and bounds:
        start_ticks = {b["start_tick"] for b in bounds}
        on_start = df_death["tick"].isin(start_ticks)
        on_start_count = on_start.sum()
        if on_start_count > 0:
            logger.info(
                f"[M:{match_id} G:{game_id}] Dropped {on_start_count} deaths start_tick"
            )
            df_death = df_death[~on_start].copy()

    snapshots = []
    events = []
    rejected_rounds_tick = []
    rejected_rounds_monotonic = []
    time_rejected_rounds = []

    for rnd in bounds:
        start_tick = rnd["start_tick"]
        end_tick = rnd["end_tick"]
        id_round = rnd["id_round"]
        attackers_won = rnd["winner"] == "T"

        bomb_plants = filter_by_tick(df_bomb, start_tick, end_tick)
        bomb_plant_tick = (
            int(bomb_plants.iloc[0]["tick"]) if not bomb_plants.empty else None
        )

        bomb_defuses = filter_by_tick(df_defuse, start_tick, end_tick)
        bomb_defuse_tick = (
            int(bomb_defuses.iloc[0]["tick"]) if not bomb_defuses.empty else None
        )

        bomb_explodes = filter_by_tick(df_explode, start_tick, end_tick)
        bomb_explode_tick = (
            int(bomb_explodes.iloc[0]["tick"]) if not bomb_explodes.empty else None
        )

        round_ticks = filter_by_tick(ticks, start_tick, end_tick)
        deaths_in_round = filter_by_tick(df_death, start_tick, end_tick)

        if round_ticks.empty:
            rejected_rounds_tick.append((game_id, id_round))
            continue

        dfs_to_concat = []
        for df, ev_type in [
            (deaths_in_round, "player_death"),
            (bomb_plants, "bomb_planted"),
            (bomb_defuses, "bomb_defused"),
            (bomb_explodes, "bomb_exploded"),
        ]:
            if not df.empty:
                df_copy = df.copy()
                df_copy["event_type"] = ev_type
                dfs_to_concat.append(df_copy)

        if dfs_to_concat:
            round_events_df = pd.concat(dfs_to_concat, ignore_index=True)
            round_events_df["tick"] = round_events_df["tick"].astype(int)
        else:
            round_events_df = pd.DataFrame(
                columns=["tick", "event_type", "attacker_steamid", "user_steamid"]
            )

        round_time = time_ms(end_tick, start_tick) // 1000

        if round_time > ROUND_TIME + BOMB_TIME_SEC + FREEZE_BUFOR:
            time_rejected_rounds.append((game_id, id_round))
            continue

        side_map = build_side_map(round_ticks, df_players)

        second_moments = list(range(int(start_tick), int(end_tick), TICKRATE))
        event_ticks = deaths_in_round["tick"].tolist()

        if bomb_plant_tick is not None:
            event_ticks.append(bomb_plant_tick)
        if bomb_defuse_tick is not None:
            event_ticks.append(bomb_defuse_tick)
        if bomb_explode_tick is not None:
            event_ticks.append(bomb_explode_tick)

        moments = sorted(set(second_moments + event_ticks))

        step_idx = 0

        step_dict_by_tick = {}
        snaps_per_round = []

        for current_tick in moments:
            r_sec = time_ms(current_tick, start_tick) // 1000
            round_time_ms = time_ms(current_tick, start_tick)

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

            if players_alive == 0:
                raise ValueError(
                    f"[M:{match_id} G:{game_id}]: 0 players alive tick {current_tick}. "
                )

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

            health_att = int(t_alive["health"].sum())
            health_def = int(ct_alive["health"].sum())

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
                r_step_idx=step_idx,
                r_sec=int(r_sec),
                players_alive_att=players_alive_att,
                players_alive_def=players_alive_def,
                eq_value_att=eq_value_att,
                eq_value_def=eq_value_def,
                objective_planted=objective_planted,
                pre_plant_time_left=int(pre_plant),
                post_plant_time_left=int(post_plant),
                attackers_won=attackers_won,
                health_att=health_att,
                health_def=health_def,
            )
            snaps_per_round.append(snap)

            step_dict_by_tick[current_tick] = step_idx
            step_idx += 1

        is_monotonic = True
        for i in range(1, len(snaps_per_round)):
            prev = snaps_per_round[i - 1]
            curr = snaps_per_round[i]
            prev_alive = prev.players_alive_att + prev.players_alive_def
            curr_alive = curr.players_alive_att + curr.players_alive_def

            if curr_alive > prev_alive:
                is_monotonic = False
                break

        if not is_monotonic:
            rejected_rounds_monotonic.append((game_id, id_round))
            continue

        snapshots.extend(snaps_per_round)

        round_new_events = emit_events(
            match_id=match_id,
            game_id=game_id,
            id_round=id_round,
            round_events=round_events_df,
            start_tick=start_tick,
            step_dict_by_tick=step_dict_by_tick,
            player_side_map=side_map,
        )
        events.extend(round_new_events)

    if rejected_rounds_tick:
        logger.info(
            f"[M:{match_id} G:{game_id}] Rejected (tick): {rejected_rounds_tick}"
        )
    if rejected_rounds_monotonic:
        logger.info(
            f"[M:{match_id} G:{game_id}] Rejected (mono): {rejected_rounds_monotonic}"
        )
    if time_rejected_rounds:
        logger.info(f"[M:{match_id} G:{game_id}] Time rejected: {time_rejected_rounds}")

    return snapshots, events
