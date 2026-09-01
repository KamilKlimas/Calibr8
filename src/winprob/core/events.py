"""Canonical event schema, shared by every game adapter.

An adapter's job is to produce these. core/ never sees a demo file or an API
payload, only finished RoundEvents.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class EventType(StrEnum):
    PLANT = "PLANT"
    DEFUSE = "DEFUSE"
    EXPLODE = "EXPLODE"
    KILL = "KILL"
    DEATH_NO_ACTOR = "DEATH_NO_ACTOR"


class Side(StrEnum):
    ATTACKERS = "ATTACKERS"
    DEFENDERS = "DEFENDERS"


class Role(StrEnum):
    ACTOR = "ACTOR"
    VICTIM = "VICTIM"


class RoundEvent(BaseModel):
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
        """Which actor and victim fields each event type is required to carry.

        KILL needs both, PLANT and DEFUSE need an actor only, EXPLODE has neither.
        """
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
