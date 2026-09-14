"""Turns a parsed CS2 demo into the canonical schema: one RoundSnapshot per second of
each round, plus a RoundEvent log. Everything game-specific - ticks, T/CT, weapon
names - stops here, so core/ never has to know which game the data came from.
"""

import logging
from dataclasses import dataclass, field, replace
from typing import Any, cast

import pandas as pd
from demoparser2 import DemoParser

from winprob.core.events import EventType, RoundEvent, Side
from winprob.core.state import RoundSnapshot
from winprob.errors import InputRejected

SIDE_BY_TEAM = {2: "T", 3: "CT"}
"""Raw `team_num` from the demo to CS2 side names."""

CANONICAL_SIDE_BY_TEAM = {
    "T": Side.ATTACKERS,
    "CT": Side.DEFENDERS,
}
"""CS2 side names to the game-agnostic `Side` the core works in."""

TICKRATE = 64
"""Server ticks per second. Fixed for CS2; `verify_tickrate` checks it per demo."""

TICKRATE_TOLERANCE = 3
"""How far a measured tickrate may drift from `TICKRATE` before a demo is rejected."""

ROUND_TIME = 115
"""Seconds on the round clock before the objective is planted."""

BOMB_TIME_SEC = 40
"""Seconds the bomb ticks down after being planted."""

ROUND_END_MARGIN_SEC = 5
"""Small margin for delay between round resolution and round_end."""

MAX_ROUND_SEC = ROUND_TIME + BOMB_TIME_SEC + ROUND_END_MARGIN_SEC
"""Longest a round can physically last, from freeze end to round end."""

TICK_COLUMNS = (
    "game_time",
    "is_alive",
    "team_num",
    "current_equip_value",
    "is_coach_team",
    "health",
)
"""Per-tick fields requested from the parser. Every one of them is read downstream."""

DEMO_EVENTS = (
    "player_death",
    "bomb_planted",
    "bomb_defused",
    "bomb_exploded",
    "round_start",
    "round_freeze_end",
    "round_end",
    "round_announce_match_start",
)
"""Event types requested from the parser, and therefore all the adapter can see."""

logger = logging.getLogger(__name__)


class MatchStartMissing(InputRejected):
    pass


class TickrateMismatch(InputRejected):
    pass


class NoPlayersFound(InputRejected):
    pass


@dataclass(frozen=True)
class DemoFrames:
    """One demo, already split into one frame per requested event type."""

    ticks: pd.DataFrame
    round_start: pd.DataFrame
    round_freeze_end: pd.DataFrame
    round_end: pd.DataFrame
    player_death: pd.DataFrame
    bomb_planted: pd.DataFrame
    bomb_defused: pd.DataFrame
    bomb_exploded: pd.DataFrame
    match_start: pd.DataFrame


@dataclass
class RejectionReport:
    """What parse_demo dropped from one demo, and why."""

    deaths_without_victim: int = 0
    missing_freeze_end: list[tuple[int, int]] = field(default_factory=list)
    multiple_freeze_end_candidates: int = 0
    empty_ticks: list[tuple[int, int]] = field(default_factory=list)
    too_long: list[tuple[int, int]] = field(default_factory=list)
    non_monotonic: list[tuple[int, int]] = field(default_factory=list)

    def log(self, label: str) -> None:
        """Logs each reason that has rejections. Dropped deaths are logged earlier."""
        if self.missing_freeze_end:
            logger.info(
                f"{label} Rejected (missing round_freeze_end): "
                f"{self.missing_freeze_end}"
            )
        if self.multiple_freeze_end_candidates:
            logger.info(
                f"{label} Rounds with multiple round_freeze_end candidates: "
                f"{self.multiple_freeze_end_candidates}"
            )
        if self.empty_ticks:
            logger.info(f"{label} Rejected (tick): {self.empty_ticks}")
        if self.non_monotonic:
            logger.info(f"{label} Rejected (mono): {self.non_monotonic}")
        if self.too_long:
            logger.info(f"{label} Time rejected: {self.too_long}")


def _first_tick(frame: pd.DataFrame) -> int | None:
    return int(frame.iloc[0]["tick"]) if not frame.empty else None


@dataclass(frozen=True)
class RoundFrames:
    """The frames of one demo cut down to a single round, both ends included."""

    ticks: pd.DataFrame
    deaths: pd.DataFrame
    plants: pd.DataFrame
    defuses: pd.DataFrame
    explosions: pd.DataFrame

    @property
    def plant_tick(self) -> int | None:
        return _first_tick(self.plants)

    @property
    def defuse_tick(self) -> int | None:
        return _first_tick(self.defuses)

    @property
    def explode_tick(self) -> int | None:
        return _first_tick(self.explosions)


def load_demo_frames(demo_path: str) -> DemoFrames:
    """Reads one demo. An event type the demo never recorded comes back empty."""
    parser = DemoParser(demo_path)

    ticks = parser.parse_ticks(list(TICK_COLUMNS))
    events = dict(parser.parse_events(list(DEMO_EVENTS)))

    def frame(event_type: str) -> pd.DataFrame:
        return events.get(event_type, pd.DataFrame())

    return DemoFrames(
        ticks=ticks,
        round_start=frame("round_start"),
        round_freeze_end=frame("round_freeze_end"),
        round_end=frame("round_end"),
        player_death=frame("player_death"),
        bomb_planted=frame("bomb_planted"),
        bomb_defused=frame("bomb_defused"),
        bomb_exploded=frame("bomb_exploded"),
        match_start=frame("round_announce_match_start"),
    )


def resolve_match_start_tick(match_start: pd.DataFrame, *, label: str) -> int:
    """Tick of the last `round_announce_match_start`. Raises `MatchStartMissing`."""
    if match_start.empty:
        raise MatchStartMissing(f"{label} Dropping game (no match_start_tick).")
    return int(match_start["tick"].max())


def verify_tickrate(
    ticks: pd.DataFrame,
    bomb_planted: pd.DataFrame,
    bomb_exploded: pd.DataFrame,
    *,
    label: str,
) -> None:
    """Raises `TickrateMismatch` if the game clock or the bomb timer disagrees."""
    unique_ticks = ticks.drop_duplicates(subset=["tick"]).sort_values("tick")
    median_time_diff = unique_ticks["game_time"].diff().median()

    if pd.isna(median_time_diff) or median_time_diff <= 0:
        raise TickrateMismatch(f"{label} can't measure tickrate.")

    measured_tickrate = 1.0 / median_time_diff
    if abs(measured_tickrate - TICKRATE) > TICKRATE_TOLERANCE:
        raise TickrateMismatch(f"{label} Tickrate mismatch:{measured_tickrate:.4f}")

    if bomb_planted.empty or bomb_exploded.empty:
        return

    explode_tick = bomb_exploded.iloc[0]["tick"]
    plants_before = bomb_planted[bomb_planted["tick"] < explode_tick]
    if plants_before.empty:
        return

    plant_tick = plants_before.iloc[-1]["tick"]
    measured = (explode_tick - plant_tick) / BOMB_TIME_SEC
    if abs(measured - TICKRATE) > TICKRATE_TOLERANCE:
        raise TickrateMismatch(f"{label} Tickrate mismatch:{measured}")


def drop_deaths_without_victim(deaths: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Deaths with a missing or empty victim removed, and how many there were."""
    if deaths.empty:
        return deaths, 0

    missing_victim = deaths["user_steamid"].isna() | (deaths["user_steamid"] == "")
    missing_count = int(missing_victim.sum())
    if missing_count == 0:
        return deaths, 0
    return deaths[~missing_victim].copy(), missing_count


def collect_real_players(deaths: pd.DataFrame, *, label: str) -> set[str]:
    """Everyone who killed or died. Raises `NoPlayersFound` when nobody did."""
    if deaths.empty:
        raise NoPlayersFound(f"{label} No players found in deaths")
    players = pd.concat([deaths["user_steamid"], deaths["attacker_steamid"]])
    return set(players.unique())


def time_ms(current_tick: int, start_tick: int) -> int:
    return int(((current_tick - start_tick) * 1000) / TICKRATE)


def filter_by_tick(df: pd.DataFrame, start_tick: int, end_tick: int) -> pd.DataFrame:
    if df.empty:
        return df
    return df[(df["tick"] >= start_tick) & (df["tick"] <= end_tick)]


def slice_round(
    frames: DemoFrames,
    freeze_end_tick: int,
    end_tick: int,
) -> RoundFrames:
    """Cuts every per-round frame to `[freeze_end_tick, end_tick]`."""
    return RoundFrames(
        ticks=filter_by_tick(frames.ticks, freeze_end_tick, end_tick),
        deaths=filter_by_tick(frames.player_death, freeze_end_tick, end_tick),
        plants=filter_by_tick(frames.bomb_planted, freeze_end_tick, end_tick),
        defuses=filter_by_tick(frames.bomb_defused, freeze_end_tick, end_tick),
        explosions=filter_by_tick(frames.bomb_exploded, freeze_end_tick, end_tick),
    )


def build_round_events(round_frames: RoundFrames) -> pd.DataFrame:
    """Raw events of one round in one frame, each tagged with its `event_type`."""
    parts = []
    for frame, event_type in (
        (round_frames.deaths, "player_death"),
        (round_frames.plants, "bomb_planted"),
        (round_frames.defuses, "bomb_defused"),
        (round_frames.explosions, "bomb_exploded"),
    ):
        if not frame.empty:
            tagged = frame.copy()
            tagged["event_type"] = event_type
            parts.append(tagged)

    if not parts:
        return pd.DataFrame(
            columns=["tick", "event_type", "attacker_steamid", "user_steamid"]
        )
    round_events = pd.concat(parts, ignore_index=True)
    round_events["tick"] = round_events["tick"].astype(int)
    return round_events


def is_round_too_long(freeze_end_tick: int, end_tick: int) -> bool:
    """Whether the round outlasts `MAX_ROUND_SEC`, counted in whole seconds."""
    return time_ms(end_tick, freeze_end_tick) // 1000 > MAX_ROUND_SEC


def build_sampling_moments(
    freeze_end_tick: int,
    end_tick: int,
    round_frames: RoundFrames,
) -> list[int]:
    """Every whole second of the round plus every event tick, sorted, no duplicates."""
    second_moments = list(range(int(freeze_end_tick), int(end_tick), TICKRATE))
    event_ticks = round_frames.deaths["tick"].tolist()
    for tick in (
        round_frames.plant_tick,
        round_frames.defuse_tick,
        round_frames.explode_tick,
    ):
        if tick is not None:
            event_ticks.append(tick)
    return sorted(set(second_moments + event_ticks))


def get_round_bounds(
    df_round_start: pd.DataFrame,
    df_round_freeze_end: pd.DataFrame,
    df_round_end: pd.DataFrame,
    match_start_tick: int | None = None,
) -> tuple[list[dict[str, Any]], list[tuple[int, int]], int]:
    """Pairs round_start, round_freeze_end and round_end events.

    id_round is a running counter over round_start events, not the round number the
    game shows: warmups and restarts shift it. Rounds with missing or invalid bounds
    are dropped. The first round_freeze_end candidate is used; callers can inspect
    the returned count of rounds with multiple candidates.
    """

    bounds = []
    missing_freeze_end_rounds = []
    multiple_freeze_end_rounds = 0

    for _, end_row in df_round_end.iterrows():
        end_tick = int(end_row["tick"])
        starts_before = df_round_start[df_round_start["tick"] < end_tick]
        winner = end_row["winner"]

        if starts_before.empty or pd.isna(winner):
            continue

        if winner not in ("T", "CT"):
            raise ValueError(f"Unexpected winner value: {winner}")

        start_tick = int(starts_before.iloc[-1]["tick"])
        id_round = len(starts_before)

        freeze_end_candidates = df_round_freeze_end[
            (df_round_freeze_end["tick"] > start_tick)
            & (df_round_freeze_end["tick"] < end_tick)
        ]

        if freeze_end_candidates.empty:
            missing_freeze_end_rounds.append((id_round, start_tick))
            continue

        if len(freeze_end_candidates) > 1:
            multiple_freeze_end_rounds += 1

        freeze_end_tick = int(freeze_end_candidates.iloc[0]["tick"])

        bounds.append(
            {
                "id_round": id_round,
                "start_tick": start_tick,
                "freeze_end_tick": freeze_end_tick,
                "end_tick": end_tick,
                "winner": winner,
            }
        )

    if match_start_tick is not None:
        n = len(df_round_start[df_round_start["tick"] < match_start_tick])

        filtered_bounds = []
        for bound in bounds:
            if bound["id_round"] >= n:
                bound["id_round"] -= n - 1
                filtered_bounds.append(bound)

        bounds = filtered_bounds

    return bounds, missing_freeze_end_rounds, multiple_freeze_end_rounds


def build_side_map(
    round_ticks: pd.DataFrame,
    real_players: set[str],
) -> dict[str, Side]:
    """Maps steamid -> side for one game.

    The keys are str, not the uint64 the parser hands back. Looking this map up with
    a raw steamid column misses on every player without raising.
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

    return cast(dict[str, Side], player_side.to_dict())


def _get_steamid(row: pd.Series, col: str) -> str | None:
    val = row.get(col)
    if pd.isna(val) or val == "":
        return None
    return str(val)


def has_monotonic_alive_count(snapshots: list[RoundSnapshot]) -> bool:
    for previous, current in zip(snapshots, snapshots[1:], strict=False):
        previous_alive = previous.players_alive_att + previous.players_alive_def
        current_alive = current.players_alive_att + current.players_alive_def

        if current_alive > previous_alive:
            return False

    return True


def emit_events(
    match_id: int,
    game_id: int,
    id_round: int,
    round_events: pd.DataFrame,
    freeze_end_tick: int,
    step_dict_by_tick: dict[int, int],
    player_side_map: dict[str, Side],
) -> list[RoundEvent]:
    """Builds the canonical event log from the raw demo events.

    Covers kills, plants, defuses and explosions. Everything else the demo carries
    (damage, utility, weapon fire) is deliberately left out for now - the coverage is
    a decision, not a limit of the parser.
    """
    events, anomalies = [], []

    for _, row in round_events.iterrows():
        tick = row["tick"]
        raw_type = row.get("event_type")
        round_time_ms = time_ms(tick, freeze_end_tick)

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
    """Parses one demo into snapshots and events.

    Samples one snapshot per game second between round bounds. Quality filters run
    per round, and a round that fails any of them is dropped whole rather than
    truncated - a truncated round would keep its label and quietly become a lie.
    """
    frames = load_demo_frames(demo_path)

    label = f"[M:{match_id} G:{game_id}]"
    match_start_tick = resolve_match_start_tick(frames.match_start, label=label)

    deaths, dropped_deaths = drop_deaths_without_victim(frames.player_death)
    if dropped_deaths:
        logger.info(f"{label} Dropped {dropped_deaths} deaths (no victim)")
    df_players = collect_real_players(deaths, label=label)
    frames = replace(frames, player_death=deaths)
    report = RejectionReport(deaths_without_victim=dropped_deaths)

    ticks = frames.ticks
    ticks["side"] = ticks["team_num"].map(SIDE_BY_TEAM)
    verify_tickrate(ticks, frames.bomb_planted, frames.bomb_exploded, label=label)

    (
        bounds,
        report.missing_freeze_end,
        report.multiple_freeze_end_candidates,
    ) = get_round_bounds(
        frames.round_start,
        frames.round_freeze_end,
        frames.round_end,
        match_start_tick=match_start_tick,
    )

    snapshots = []
    events = []

    for rnd in bounds:
        freeze_end_tick = rnd["freeze_end_tick"]
        end_tick = rnd["end_tick"]
        id_round = rnd["id_round"]
        attackers_won = rnd["winner"] == "T"

        round_frames = slice_round(frames, freeze_end_tick, end_tick)
        round_ticks = round_frames.ticks
        bomb_plant_tick = round_frames.plant_tick

        if round_ticks.empty:
            report.empty_ticks.append((game_id, id_round))
            continue

        if is_round_too_long(freeze_end_tick, end_tick):
            report.too_long.append((game_id, id_round))
            continue

        round_events_df = build_round_events(round_frames)
        side_map = build_side_map(round_ticks, df_players)
        moments = build_sampling_moments(freeze_end_tick, end_tick, round_frames)

        step_idx = 0

        step_dict_by_tick = {}
        snaps_per_round = []

        for current_tick in moments:
            r_sec = time_ms(current_tick, freeze_end_tick) // 1000
            round_time_ms = time_ms(current_tick, freeze_end_tick)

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

            if players_alive == 0 and current_tick < end_tick:
                raise ValueError(
                    f"[M:{match_id} G:{game_id}] No players alive"
                    f"at tick {current_tick} before round end."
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
                plant_r_sec = (bomb_plant_tick - freeze_end_tick) // TICKRATE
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

        if not has_monotonic_alive_count(snaps_per_round):
            report.non_monotonic.append((game_id, id_round))
            continue

        snapshots.extend(snaps_per_round)

        round_new_events = emit_events(
            match_id=match_id,
            game_id=game_id,
            id_round=id_round,
            round_events=round_events_df,
            freeze_end_tick=freeze_end_tick,
            step_dict_by_tick=step_dict_by_tick,
            player_side_map=side_map,
        )
        events.extend(round_new_events)

    report.log(label)

    return snapshots, events
