from pydantic import BaseModel, Field


class RoundSnapshot(BaseModel):
    id_match: int = Field(gt=0)
    id_round: int = Field(ge=0)
    id_game: int = Field(gt=0)
    r_sec: int = Field(ge=0)  # Attribute

    players_alive_att: int = Field(ge=0, le=5)  # Attribute
    players_alive_def: int = Field(ge=0, le=5)  # Attribute

    eq_value_att: int = Field(ge=0)  # Attribute
    eq_value_def: int = Field(ge=0)  # Attribute

    pre_plant_time_left: int = Field(
        ge=0
    )  # Attribute  # For CS2-115sec/VALORANT-100sec
    post_plant_time_left: int = Field(ge=0)  # Attribute  # For CS2-40sec/VALORANT-45sec

    objective_planted: bool  # Attribute

    attackers_won: bool  # Target
