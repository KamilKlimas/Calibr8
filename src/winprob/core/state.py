from typing import Self

from pydantic import BaseModel, Field, model_validator


class RoundSnapshot(BaseModel):
    """Canonical per-step round state used by the win-probability model.

    The timeline key is shared with events:
    - ``round_time_ms`` is the round time since round start, in milliseconds.
    - ``r_step_idx`` is the step index on that timeline.

    These two fields are timeline coordinates, not model features.
    ``r_sec`` is a derived second-level view of time, mainly for grouping and
    diagnostics, and should stay consistent with ``round_time_ms``.
    """

    id_match: int = Field(gt=0)
    id_round: int = Field(ge=0)
    id_game: int = Field(gt=0)

    # Timeline coordinates (not feature columns).
    round_time_ms: int = Field(ge=0)
    r_step_idx: int = Field(ge=0)

    # Derived from round_time_ms for second-level grouping/analysis.
    r_sec: int = Field(ge=0)

    health_att: int = Field(ge=0, le=500)
    health_def: int = Field(ge=0, le=500)

    # Model features.
    players_alive_att: int = Field(ge=0, le=5)
    players_alive_def: int = Field(ge=0, le=5)

    eq_value_att: int = Field(ge=0)
    eq_value_def: int = Field(ge=0)

    # Pre-/post-plant clocks in seconds.
    # CS2: 115s pre-plant, 40s post-plant. Valorant: 100s pre-plant, 45s post-plant.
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
