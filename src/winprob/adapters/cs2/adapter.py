import logging
from dataclasses import replace

from winprob.adapters.cs2.constants import SIDE_BY_TEAM
from winprob.adapters.cs2.event_log import build_side_map, emit_events
from winprob.adapters.cs2.frames import load_demo_frames, slice_round
from winprob.adapters.cs2.rounds import (
    RejectionReport,
    RoundContext,
    build_round_events,
    build_sampling_moments,
    get_round_bounds,
    has_monotonic_alive_count,
    is_round_too_long,
)
from winprob.adapters.cs2.snapshots import build_round_snapshots
from winprob.adapters.cs2.teams import build_game_metadata, last_value_by_player
from winprob.adapters.cs2.validation import (
    collect_real_players,
    drop_deaths_without_victim,
    resolve_match_start_tick,
    verify_tickrate,
)
from winprob.core.events import RoundEvent, Side
from winprob.core.metadata import GameMetadata
from winprob.core.ports import ParsedGame
from winprob.core.state import RoundSnapshot

logger = logging.getLogger(__name__)


def parse_demo(
    demo_path: str,
    match_id: int,
    game_id: int,
) -> tuple[list[RoundSnapshot], list[RoundEvent]]:
    snapshots, events, _ = parse_demo_with_metadata(demo_path, match_id, game_id)
    return snapshots, events


def parse_demo_with_metadata(
    demo_path: str,
    match_id: int,
    game_id: int,
) -> tuple[list[RoundSnapshot], list[RoundEvent], GameMetadata]:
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
        report.aborted,
    ) = get_round_bounds(
        frames.round_start,
        frames.round_freeze_end,
        frames.round_end,
        match_start_tick=match_start_tick,
    )

    snapshots = []
    events = []
    side_maps: list[tuple[int, dict[str, Side]]] = []

    for rnd in bounds:
        context = RoundContext.from_bounds(
            rnd, match_id=match_id, game_id=game_id, label=label
        )
        round_frames = slice_round(frames, context.freeze_end_tick, context.end_tick)
        round_ticks = round_frames.ticks

        if round_ticks.empty:
            report.empty_ticks.append((game_id, context.id_round))
            continue

        if is_round_too_long(context.freeze_end_tick, context.end_tick):
            report.too_long.append((game_id, context.id_round))
            continue

        round_events_df = build_round_events(round_frames)
        side_map = build_side_map(round_ticks, real_players)
        moments = build_sampling_moments(
            context.freeze_end_tick, context.end_tick, round_frames
        )

        snaps_per_round, step_dict_by_tick = build_round_snapshots(
            round_ticks,
            moments,
            context,
            real_players=real_players,
            plant_tick=round_frames.plant_tick,
        )

        if not has_monotonic_alive_count(snaps_per_round):
            report.non_monotonic.append((game_id, context.id_round))
            continue

        snapshots.extend(snaps_per_round)

        events.extend(
            emit_events(round_events_df, context, step_dict_by_tick, side_map)
        )
        side_maps.append((context.id_round, side_map))

    report.log(label)

    metadata = build_game_metadata(
        side_maps,
        player_names=last_value_by_player(ticks, "name"),
        player_clans=last_value_by_player(frames.clans, "team_clan_name"),
    )
    return snapshots, events, metadata


class Cs2Adapter:
    def parse(
        self,
        source: str,
        match_id: int,
        game_id: int,
    ) -> ParsedGame:
        return ParsedGame(*parse_demo_with_metadata(source, match_id, game_id))
