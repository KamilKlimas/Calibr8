from typing import Self

from pydantic import BaseModel, Field, model_validator


class TeamInfo(BaseModel):
    team_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class PlayerInfo(BaseModel):
    name: str
    team_id: str


class RoundInfo(BaseModel):
    attacking_team: str
    roster: set[str]
    """Everyone who played the round, not only those who left an event."""


class GameMetadata(BaseModel):
    """Who played. Lives next to the snapshots, never inside them."""

    teams: tuple[TeamInfo, TeamInfo]
    players: dict[str, PlayerInfo]
    rounds: dict[int, RoundInfo]

    @model_validator(mode="after")
    def validate_references(self) -> Self:
        team_ids = {team.team_id for team in self.teams}
        if len(team_ids) != 2:
            raise ValueError("The two teams must have distinct team_ids.")

        referenced = {player.team_id for player in self.players.values()}
        referenced |= {info.attacking_team for info in self.rounds.values()}
        if not referenced <= team_ids:
            raise ValueError(f"Unknown team_ids: {sorted(referenced - team_ids)}")

        rostered = set().union(*(info.roster for info in self.rounds.values()))
        unknown = rostered - self.players.keys()
        if unknown:
            raise ValueError(f"Unknown players: {sorted(unknown)}")
        return self
