from winprob.core.events import Side

DEMO_MAGIC = b"PBDEMS2\x00"
"""First 8 bytes of a CS2 demo; the next 4 hold the file-info offset."""

SIDE_BY_TEAM = {2: "T", 3: "CT"}

CANONICAL_SIDE_BY_TEAM = {
    "T": Side.ATTACKERS,
    "CT": Side.DEFENDERS,
}

TICKRATE = 64

TICKRATE_TOLERANCE = 3

ROUND_TIME = 115
"""Seconds on the round clock before the objective is planted."""

BOMB_TIME_SEC = 40

ROUND_END_MARGIN_SEC = 5

MAX_ROUND_SEC = ROUND_TIME + BOMB_TIME_SEC + ROUND_END_MARGIN_SEC

TICK_COLUMNS = (
    "game_time",
    "is_alive",
    "team_num",
    "current_equip_value",
    "is_coach_team",
    "health",
)

CLAN_COLUMNS = ("team_num", "team_clan_name")
"""Read only at freeze-end ticks: a column on every tick costs ~160 MiB at peak."""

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
