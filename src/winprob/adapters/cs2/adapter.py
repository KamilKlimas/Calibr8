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
from winprob.errors import EngineError, InputRejected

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


class UnexpectedWinner(InputRejected):
    pass


class SideMappingFailed(InputRejected):
    pass


class NoPlayersAlive(EngineError):
    pass


class TooManyPlayersAlive(EngineError):
    pass


@dataclass(frozen=True)
class EventAnomaly:
    """One raw event that could not become a `RoundEvent`, and why."""

    id_match: int
    id_game: int
    id_round: int
    tick: int
    round_time_ms: int
    event_type: object
    reason: str


class AnomalousEvents(EngineError):
    """Raw events that do not line up with the round's own snapshots."""

    def __init__(self, message: str, anomalies: list[EventAnomaly]) -> None:
        super().__init__(message)
        self.anomalies = anomalies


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


@dataclass(frozen=True)
class SideTotals:
    """Alive players of one side at one tick, with their summed equipment and health."""

    alive: int
    equipment: int
    health: int


@dataclass(frozen=True)
class RoundContext:
    """Identity and bounds of one round, shared by everything that builds it."""

    match_id: int
    game_id: int
    id_round: int
    freeze_end_tick: int
    end_tick: int
    attackers_won: bool
    label: str

    @classmethod
    def from_bounds(
        cls,
        bounds: dict[str, Any],
        *,
        match_id: int,
        game_id: int,
        label: str,
    ) -> "RoundContext":
        return cls(
            match_id=match_id,
            game_id=game_id,
            id_round=bounds["id_round"],
            freeze_end_tick=bounds["freeze_end_tick"],
            end_tick=bounds["end_tick"],
            attackers_won=bounds["winner"] == "T",
            label=label,
        )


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


def side_totals(
    players_at_tick: pd.DataFrame,
    side: str,
    real_players: set[str],
) -> SideTotals:
    """Counts one side's living real players, excluding coaches, and sums their kit."""
    alive = players_at_tick[
        (players_at_tick["side"] == side)
        & (players_at_tick["is_alive"])
        & (players_at_tick["is_coach_team"] == 0)
        & (players_at_tick["steamid"].astype(str).isin(real_players))
    ]
    return SideTotals(
        alive=len(alive),
        equipment=int(alive["current_equip_value"].sum()),
        health=int(alive["health"].sum()),
    )


def objective_clock(
    current_tick: int,
    plant_tick: int | None,
    freeze_end_tick: int,
) -> tuple[bool, int, int]:
    """Whether the bomb is down, and the seconds left before and after the plant."""
    r_sec = time_ms(current_tick, freeze_end_tick) // 1000
    if plant_tick is None or current_tick < plant_tick:
        return False, int(max(0, ROUND_TIME - r_sec)), 0
    plant_r_sec = (plant_tick - freeze_end_tick) // TICKRATE
    return True, 0, int(max(0, BOMB_TIME_SEC - (r_sec - plant_r_sec)))


def verify_alive_counts(
    players_at_tick: pd.DataFrame,
    attackers: SideTotals,
    defenders: SideTotals,
    *,
    tick: int,
    end_tick: int,
    real_players: set[str],
    label: str,
) -> None:
    """Raises when nobody is alive before the round ends, or more than ten are."""
    alive = attackers.alive + defenders.alive
    if alive == 0 and tick < end_tick:
        raise NoPlayersAlive(
            f"{label} No players alive at tick {tick} before round end."
        )
    if alive > 10:
        t_side = players_at_tick[players_at_tick["side"] == "T"]
        columns = ["steamid", "team_num", "is_coach_team", "is_alive"]
        in_real_players = t_side["steamid"].astype(str).isin(real_players).tolist()
        coach_present = int(players_at_tick["is_coach_team"].astype(bool).any())
        raise TooManyPlayersAlive(
            f"{label} {alive} players alive at tick {tick} "
            f"(att: {attackers.alive}, def: {defenders.alive}, "
            f"coach_present: {coach_present}). T side:\n"
            f"{t_side[columns].to_string()}\n"
            f"in real players: {in_real_players}"
        )


def build_round_snapshots(
    round_ticks: pd.DataFrame,
    moments: list[int],
    context: RoundContext,
    *,
    real_players: set[str],
    plant_tick: int | None,
) -> tuple[list[RoundSnapshot], dict[int, int]]:
    """One snapshot per moment that has tick rows, and each moment's `r_step_idx`."""
    snapshots: list[RoundSnapshot] = []
    step_by_tick: dict[int, int] = {}

    for tick in moments:
        players_at_tick = round_ticks[round_ticks["tick"] == tick]
        if players_at_tick.empty:
            continue

        attackers = side_totals(players_at_tick, "T", real_players)
        defenders = side_totals(players_at_tick, "CT", real_players)
        verify_alive_counts(
            players_at_tick,
            attackers,
            defenders,
            tick=tick,
            end_tick=context.end_tick,
            real_players=real_players,
            label=context.label,
        )
        planted, pre_plant, post_plant = objective_clock(
            tick, plant_tick, context.freeze_end_tick
        )
        round_time_ms = time_ms(tick, context.freeze_end_tick)
        step_idx = len(snapshots)

        snapshots.append(
            RoundSnapshot(
                id_match=context.match_id,
                id_round=context.id_round,
                id_game=context.game_id,
                round_time_ms=round_time_ms,
                r_step_idx=step_idx,
                r_sec=int(round_time_ms // 1000),
                players_alive_att=attackers.alive,
                players_alive_def=defenders.alive,
                eq_value_att=attackers.equipment,
                eq_value_def=defenders.equipment,
                objective_planted=planted,
                pre_plant_time_left=pre_plant,
                post_plant_time_left=post_plant,
                attackers_won=context.attackers_won,
                health_att=attackers.health,
                health_def=defenders.health,
            )
        )
        step_by_tick[tick] = step_idx

    return snapshots, step_by_tick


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
            raise UnexpectedWinner(f"Unexpected winner value: {winner}")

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
        raise SideMappingFailed(
            f"Players assigned to multiple teams: {bad_players.to_dict()}"
        )

    player_side = (
        players.groupby("steamid")["team_num"]
        .first()
        .map(SIDE_BY_TEAM)
        .map(CANONICAL_SIDE_BY_TEAM)
    )

    if player_side.isna().any():
        raise SideMappingFailed(
            "Some players have no side mapping: "
            f"{player_side[player_side.isna()].index.tolist()}"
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


def _anomaly(
    row: pd.Series,
    context: RoundContext,
    round_time_ms: int,
    reason: str,
) -> EventAnomaly:
    return EventAnomaly(
        id_match=context.match_id,
        id_game=context.game_id,
        id_round=context.id_round,
        tick=row["tick"],
        round_time_ms=round_time_ms,
        event_type=row.get("event_type"),
        reason=reason,
    )


def canonical_event(row: pd.Series) -> tuple[EventType, str | None, str | None] | None:
    """Maps one raw demo event to its canonical type, actor and victim."""
    match row.get("event_type"):
        case "player_death":
            actor = _get_steamid(row, "attacker_steamid")
            victim = _get_steamid(row, "user_steamid")
            kind = EventType.KILL if actor else EventType.DEATH_NO_ACTOR
            return kind, actor, victim
        case "bomb_planted":
            return EventType.PLANT, _get_steamid(row, "user_steamid"), None
        case "bomb_defused":
            return EventType.DEFUSE, _get_steamid(row, "user_steamid"), None
        case "bomb_exploded":
            return EventType.EXPLODE, None, None
        case _:
            return None


def emit_events(
    round_events: pd.DataFrame,
    context: RoundContext,
    step_dict_by_tick: dict[int, int],
    player_side_map: dict[str, Side],
) -> list[RoundEvent]:
    """Builds the canonical event log from the raw demo events.

    Covers kills, plants, defuses and explosions. Everything else the demo carries
    (damage, utility, weapon fire) is deliberately left out for now - the coverage is
    a decision, not a limit of the parser.
    """
    events: list[RoundEvent] = []
    anomalies: list[EventAnomaly] = []

    for _, row in round_events.iterrows():
        tick = row["tick"]
        round_time_ms = time_ms(tick, context.freeze_end_tick)

        if tick not in step_dict_by_tick:
            reason = "tick not in step_dict_by_tick"
            anomalies.append(_anomaly(row, context, round_time_ms, reason))
            continue

        canonical = canonical_event(row)
        if canonical is None:
            reason = f"unknown event_type: {row.get('event_type')}"
            anomalies.append(_anomaly(row, context, round_time_ms, reason))
            continue

        event_type, actor, victim = canonical

        actor_side = None
        if actor:
            if actor not in player_side_map:
                reason = f"actor {actor} missing in player_side_map"
                anomalies.append(_anomaly(row, context, round_time_ms, reason))
                continue
            actor_side = player_side_map[actor]

        events.append(
            RoundEvent(
                id_match=context.match_id,
                id_round=context.id_round,
                id_game=context.game_id,
                round_time_ms=round_time_ms,
                r_step_idx=step_dict_by_tick[tick],
                event_type=event_type,
                actor_id=actor,
                victim_id=victim,
                actor_side=actor_side,
            )
        )

    if anomalies:
        reasons = sorted({anomaly.reason.split(":")[0] for anomaly in anomalies})
        raise AnomalousEvents(
            f"{context.label} {len(anomalies)} anomalous events. Reasons: {reasons}",
            anomalies,
        )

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
    real_players = collect_real_players(deaths, label=label)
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
        context = RoundContext.from_bounds(
            rnd, match_id=match_id, game_id=game_id, label=label
        )
        freeze_end_tick = context.freeze_end_tick
        end_tick = context.end_tick
        id_round = context.id_round

        round_frames = slice_round(frames, freeze_end_tick, end_tick)
        round_ticks = round_frames.ticks

        if round_ticks.empty:
            report.empty_ticks.append((game_id, id_round))
            continue

        if is_round_too_long(freeze_end_tick, end_tick):
            report.too_long.append((game_id, id_round))
            continue

        round_events_df = build_round_events(round_frames)
        side_map = build_side_map(round_ticks, real_players)
        moments = build_sampling_moments(freeze_end_tick, end_tick, round_frames)

        snaps_per_round, step_dict_by_tick = build_round_snapshots(
            round_ticks,
            moments,
            context,
            real_players=real_players,
            plant_tick=round_frames.plant_tick,
        )

        if not has_monotonic_alive_count(snaps_per_round):
            report.non_monotonic.append((game_id, id_round))
            continue

        snapshots.extend(snaps_per_round)

        events.extend(
            emit_events(round_events_df, context, step_dict_by_tick, side_map)
        )

    report.log(label)

    return snapshots, events


class Cs2Adapter:
    """`MatchAdapter` reading a demo file from disk."""

    def parse(
        self,
        source: str,
        match_id: int,
        game_id: int,
    ) -> tuple[list[RoundSnapshot], list[RoundEvent]]:
        return parse_demo(source, match_id, game_id)
