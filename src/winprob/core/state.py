"""Canonical round-state schema shared by every adapter and every model.

`RoundSnapshot` is the boundary where raw, game-specific data (CS2 demo ticks,
Valorant API events) becomes game-agnostic. Adapters translate into it, and
everything downstream reads only from it. Nothing in this module knows what CS2
or Valorant is.

The schema is side-aggregated and identity-free: no field names an individual
player. Per-player and per-event information lives in `winprob.core.events`.
"""

from typing import Self

from pydantic import BaseModel, Field, model_validator

FEATURE_COLUMNS = [
    "players_alive_att",
    "players_alive_def",
    "eq_value_att",
    "eq_value_def",
    "pre_plant_time_left",
    "post_plant_time_left",
    "objective_planted",
    "r_sec",
]
"""The eight model inputs, in tensor order.

Order matters here in a way it does not for a tree model: this list is the column
axis of every feature tensor, so a fitted scaler and a saved checkpoint are both tied
to it. `winprob.seq.inference` refuses to run an artifact whose recorded feature list
does not match.

'winprob.seval.run' and 'winprob.seq' import this list from here.
"""


class RoundSnapshot(BaseModel):
    """One observation of round state at a single point in time.

    A round is a sequence of snapshots sampled once per second and again at every
    event tick, so two snapshots can share an `r_sec`. `r_step_idx` is the field
    that orders a round. Sides are attackers/defenders, never T/CT.

    Keys:

    - `(id_game, id_round)` identifies a round.
    - `(id_game, id_round, r_step_idx)` identifies a snapshot and is the join key
      against `RoundEvent`.
    - `id_match` is the grouping key for train/test splits. Never split on
      rounds. See docs/INTERNALS.md.

    Attributes:
        id_match: Series identifier, shared by every game of one match.
        id_round: Round number within a game. Not globally unique, and offset by
            warmup/knife rounds.
        id_game: One game of a series (one CS2 demo file). An abstract index, not
            a map name.
        round_time_ms: Milliseconds since round start. Timeline coordinate, not a
            model feature. Includes freeze time.
        r_step_idx: Position within the round, counting emitted snapshots from 0
            with no gaps. Timeline coordinate, not a model feature. `RoundEvent`
            relies on the state before an event sitting at `r_step_idx - 1`.
        r_sec: `round_time_ms // 1000`, enforced by `validate_time_consistency`.
            Redundant, but it is the model's time feature, so removing the field
            removes the model's sense of time.
        health_att: Summed HP of alive attackers. Collected but not a model
            feature.
        health_def: Summed HP of alive defenders. Same.
        players_alive_att: Alive attackers, 0-5. Coaches and non-players are
            filtered out by the adapter.
        players_alive_def: Alive defenders, 0-5.
        eq_value_att: Equipment value of alive attackers only.
        eq_value_def: Equipment value of alive defenders only.
        pre_plant_time_left: Seconds left on the round clock, clamped at 0, and
            always 0 once `objective_planted` is True (CS2: 115 s, Valorant:
            100 s).
        post_plant_time_left: Seconds left on the objective timer, clamped at 0,
            and always 0 while `objective_planted` is False (CS2: 40 s, Valorant:
            45 s). At most one of the two clocks is non-zero.
        objective_planted: Whether the bomb/spike is planted at this instant.
        attackers_won: Supervision target. A round-level outcome, identical on
            every snapshot of the round. A label, never an input.
    """

    # Identity and grouping keys.
    id_match: int = Field(gt=0)
    id_round: int = Field(ge=0)
    id_game: int = Field(gt=0)

    # Timeline coordinates.
    round_time_ms: int = Field(ge=0)
    r_step_idx: int = Field(ge=0)

    # Model feature, despite being derived from round_time_ms.
    r_sec: int = Field(ge=0)

    health_att: int = Field(ge=0, le=500)
    health_def: int = Field(ge=0, le=500)

    # Model features.
    players_alive_att: int = Field(ge=0, le=5)
    players_alive_def: int = Field(ge=0, le=5)

    eq_value_att: int = Field(ge=0)
    eq_value_def: int = Field(ge=0)

    pre_plant_time_left: int = Field(ge=0)
    post_plant_time_left: int = Field(ge=0)

    objective_planted: bool

    # Supervision target.
    attackers_won: bool

    @model_validator(mode="after")
    def validate_time_consistency(self) -> Self:
        """Rejects a snapshot whose `r_sec` disagrees with `round_time_ms`.

        Returns:
            The validated model, unchanged.

        Raises:
            ValueError: If `r_sec != round_time_ms // 1000`.
        """
        if self.r_sec != self.round_time_ms // 1000:
            raise ValueError("r_sec must be equal to floor(round_time_ms / 1000).")
        return self
