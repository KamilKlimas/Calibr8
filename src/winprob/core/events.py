"""Canonical round event log shared by every adapter.

`RoundSnapshot` in `winprob.core.state` describes state. This module describes
the events that change it, together with the identity of the player responsible.
That identity is what makes per-player attribution possible, since snapshots are
side-aggregated and anonymous.

The vocabulary is canonical and game-agnostic: raw parser names (`player_death`,
`bomb_planted`) stay in the adapters, and sides are attackers/defenders rather
than T/CT. This module is pure schema. The arithmetic that turns events into WPA
lives in `winprob.core.attribution`.
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class EventType(StrEnum):
    """Closed set of event types an adapter may emit.

    Add a new type only when an adapter starts emitting it: the validator on
    `RoundEvent` refuses any type it has no branch for. `StrEnum` rather than
    `Enum` for a reason, see docs/INTERNALS.md.

    Example mappings:

    - `PLANT`: CS2 `bomb_planted`, Valorant spike planted
    - `DEFUSE`: CS2 `bomb_defused`
    - `EXPLODE`: CS2 `bomb_exploded`, or spike timer expiry
    - `KILL`: CS2 `player_death` that has an attacker
    - `DEATH_NO_ACTOR`: a death with no attacking player, such as fall damage,
      bomb damage or suicide
    """

    PLANT = "PLANT"
    DEFUSE = "DEFUSE"
    EXPLODE = "EXPLODE"
    KILL = "KILL"
    DEATH_NO_ACTOR = "DEATH_NO_ACTOR"


class Side(StrEnum):
    """Which side an actor played, in one specific round.

    Recorded per round rather than per match, because sides swap at halftime.
    Adapters map game-specific names (CS2 T/CT) onto these two members; core
    logic never sees T or CT.
    """

    ATTACKERS = "ATTACKERS"
    DEFENDERS = "DEFENDERS"


class Role(StrEnum):
    """How a player participated in an event.

    Not a field of `RoundEvent`. It is attached in `winprob.core.attribution`,
    when the event log is reshaped into one row per player per event.

    Attributes:
        ACTOR: The player who caused the event. Killer, planter, defuser.
        VICTIM: The player the event happened to.
    """

    ACTOR = "ACTOR"
    VICTIM = "VICTIM"


class RoundEvent(BaseModel):
    """One event that changed round state, placed on the snapshot timeline.

    `round_time_ms` uses the same unit and origin as in `RoundSnapshot`, and
    `r_step_idx` points at the snapshot describing the state after the event was
    applied. The state before it is at `r_step_idx - 1`, so this event's WPA is
    `p(r_step_idx) - p(r_step_idx - 1)`.

    `validate_actor_fields_by_event_type` enforces which optional fields may be
    set:

    | `event_type`     | `actor_id` | `victim_id` | `actor_side` |
    | ---------------- | ---------- | ----------- | ------------ |
    | `KILL`           | required   | required    | required     |
    | `DEATH_NO_ACTOR` | forbidden  | required    | forbidden    |
    | `PLANT`/`DEFUSE` | required   | forbidden   | required     |
    | `EXPLODE`        | forbidden  | forbidden   | forbidden    |

    Attributes:
        id_match: Series identifier; the grouping key for leakage-safe splits.
        id_round: Round number within a game. Not globally unique.
        id_game: One game of a series (one CS2 demo file).
        round_time_ms: Milliseconds since round start, on the `RoundSnapshot`
            timeline.
        r_step_idx: Index of the snapshot describing the state after this event.
        event_type: What happened. Decides which fields below are required.
        actor_id: The player who caused the event. Typed `str`, so one field
            holds both a CS2 `steamid` and a Valorant `puuid`.
        victim_id: The player the event happened to, same encoding.
        actor_side: The actor's side in this round, not in this match.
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
        """Enforces the actor/victim field matrix documented on the class.

        The final unconditional raise is an exhaustiveness guard for new members
        of `EventType`. See docs/INTERNALS.md.

        Returns:
            The validated model, unchanged.

        Raises:
            ValueError: If the fields that are set contradict `event_type`, or if
                `event_type` has no validation branch.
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
