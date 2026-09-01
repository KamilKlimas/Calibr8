"""Canonical game-state schema — the contract between adapters and the model.

Both the CS2 and the Valorant adapter have to produce exactly this, which is why
nothing game-specific appears here.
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
    # Identity and grouping keys.
    """One step of one round.

    The framing is always attacker/defender, never T/CT, so a row means the same
    thing in both games. Two things are easy to get wrong: id_round is unique only
    within a game, not across the dataset, and r_step_idx is guaranteed gapless, so
    it can be used as a position. health_att and health_def are collected but are not
    model inputs - FEATURE_COLUMNS below is what decides that.
    """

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
        if self.r_sec != self.round_time_ms // 1000:
            raise ValueError("r_sec must be equal to floor(round_time_ms / 1000).")
        return self
