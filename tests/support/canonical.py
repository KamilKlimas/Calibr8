from winprob.core.events import EventType, RoundEvent, Side
from winprob.core.metadata import GameMetadata, PlayerInfo, RoundInfo, TeamInfo
from winprob.core.state import RoundSnapshot


def snapshot(
    match_id: int,
    game_id: int,
    id_round: int = 1,
    r_step_idx: int = 0,
    attackers_won: bool = True,
) -> RoundSnapshot:
    return RoundSnapshot(
        id_match=match_id,
        id_round=id_round,
        id_game=game_id,
        round_time_ms=r_step_idx * 1000,
        r_step_idx=r_step_idx,
        r_sec=r_step_idx,
        health_att=500,
        health_def=500,
        players_alive_att=5,
        players_alive_def=5,
        eq_value_att=0,
        eq_value_def=0,
        pre_plant_time_left=115,
        post_plant_time_left=0,
        objective_planted=False,
        attackers_won=attackers_won,
    )


def explosion(match_id: int, game_id: int) -> RoundEvent:
    return RoundEvent(
        id_match=match_id,
        id_round=1,
        id_game=game_id,
        round_time_ms=0,
        r_step_idx=0,
        event_type=EventType.EXPLODE,
    )


def kill(
    actor: str,
    victim: str,
    id_round: int = 1,
    r_step_idx: int = 0,
    actor_side: Side = Side.ATTACKERS,
) -> RoundEvent:
    return RoundEvent(
        id_match=1,
        id_round=id_round,
        id_game=1,
        round_time_ms=r_step_idx * 1000,
        r_step_idx=r_step_idx,
        event_type=EventType.KILL,
        actor_id=actor,
        victim_id=victim,
        actor_side=actor_side,
    )


def metadata_for(rounds=(), players=()) -> GameMetadata:
    return GameMetadata(
        teams=(TeamInfo(team_id="A", name="A"), TeamInfo(team_id="B", name="B")),
        players={p: PlayerInfo(name=p, team_id="A") for p in players},
        rounds={
            r: RoundInfo(attacking_team="A", roster=frozenset(players)) for r in rounds
        },
    )
