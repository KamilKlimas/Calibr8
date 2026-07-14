from pydantic import BaseModel, Field


class RoundSnapshot(BaseModel):
    id_match: int = Field(gt=0)
    id_round: int = Field(gt=0)
    r_sec: int = Field(ge=0)

    players_alive_att: int = Field(ge=0, le=5)
    players_alive_def: int = Field(ge=0, le=5)

    eq_value_att: int = Field(ge=0)
    eq_value_def: int = Field(ge=0)

    objective_planted: bool

    pre_plant_time_left: int = Field(ge=0)  # For CS2-115sec/VALORANT-100sec
    post_plant_time_left: int = Field(ge=0)  # For CS2-40sec/VALORANT-45sec

    attackers_won: bool
