"""Canonical round event log shared by CS2 and Valorant adapters.

Snapshot data in state.py describes game state. This module describes
events that change the state, together with actor identity, so we can
compute per-player attribution (WPA).

Naming rule: this dictionary is canonical and game-agnostic.
Raw parser event names (for example from demoparser2) stay in adapters.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class EventType(StrEnum):
    """Closed set of event types emitted by adapters.

    Add a new type only when an adapter actually starts emitting it.

    Example mapping:
    - PLANT: CS2 ``bomb_planted``, Valorant ``spike planted``
    - DEFUSE: CS2 ``bomb_defused``
    - EXPLODE: CS2 ``bomb_exploded`` / spike timer end
    - KILL: CS2 ``player_death``, Valorant ``player killed``
    - DEATH_NO_ACTOR: death with no attacking player id
    """

    PLANT = "PLANT"
    DEFUSE = "DEFUSE"
    EXPLODE = "EXPLODE"
    KILL = "KILL"
    DEATH_NO_ACTOR = "DEATH_NO_ACTOR"


class Side(StrEnum):
    """Canonical actor side for one specific round, not the whole match.

    Core logic does not use T/CT or game-specific side names.
    Adapters map game sides to ATTACKERS/DEFENDERS.
    """

    ATTACKERS = "ATTACKERS"
    DEFENDERS = "DEFENDERS"


class Role(StrEnum):
    """Canonical role of a player in a single event.

    ACTOR: the player who caused the event (e.g., killer, planter, defuser)
    VICTIM: the player who was affected by the event (e.g., victim of a kill)
    """

    ACTOR = "ACTOR"
    VICTIM = "VICTIM"


class RoundEvent(BaseModel):
    """Single round event on the same timeline as snapshots.

    ``round_time_ms`` is the time key linking this event to snapshot rows:
    it uses the same unit and the same timeline as ``RoundSnapshot``.

    ``r_step_idx`` points to the snapshot index *after* this event is applied.
    This means the "before event" state is at ``r_step_idx - 1``.

    Optional fields by event type:
    - KILL: requires ``actor_id``, ``victim_id``, ``actor_side``
    - DEATH_NO_ACTOR: requires ``victim_id``; no actor fields
    - PLANT/DEFUSE: require ``actor_id``, ``actor_side``; no ``victim_id``
    - EXPLODE: has no ``actor_id``, ``victim_id``, or ``actor_side``
    """

    id_match: int = Field(gt=0)
    id_round: int = Field(ge=0)
    id_game: int = Field(gt=0)

    round_time_ms: int = Field(ge=0)
    r_step_idx: int = Field(ge=0)
    event_type: EventType

    actor_id: str | None = None
    victim_id: str | None = None
    actor_side: Side | None = None

    @model_validator(mode="after")
    def validate_actor_fields_by_event_type(self) -> Self:
        if self.event_type is EventType.KILL:
            if (
                self.actor_id is None
                or self.victim_id is None
                or self.actor_side is None
            ):
                raise ValueError("KILL requires actor_id, victim_id and actor_side.")
            return self

        if self.event_type is EventType.DEATH_NO_ACTOR:
            if self.victim_id is None:
                raise ValueError("DEATH_NO_ACTOR requires victim_id.")
            if self.actor_id is not None or self.actor_side is not None:
                raise ValueError(
                    "DEATH_NO_ACTOR should not have actor_id or actor_side."
                )
            return self

        if self.event_type in (EventType.PLANT, EventType.DEFUSE):
            if self.actor_id is None or self.actor_side is None:
                raise ValueError("PLANT/DEFUSE require actor_id and actor_side.")
            if self.victim_id is not None:
                raise ValueError("PLANT/DEFUSE should not have a victim_id.")
            return self

        if self.event_type is EventType.EXPLODE:
            if (
                self.actor_id is not None
                or self.victim_id is not None
                or self.actor_side is not None
            ):
                raise ValueError(
                    "EXPLODE should not have actor_id/victim_id/actor_side."
                )
            return self

        raise ValueError(f"Unhandled event_type validation branch: {self.event_type}")
