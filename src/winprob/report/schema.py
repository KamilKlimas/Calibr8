from datetime import timedelta
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from winprob.core.events import EventType, Side

GameName = Literal["cs2", "valorant"]

Routing = Literal["out_of_fold", "fixed_fold"]

DERIVED_TOLERANCE = 1e-9
"""Derived fields are exact functions of other fields; any visible gap is a bug."""


ARTIFACT_ID_PATTERN = r"^[0-9a-f]{16}$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"
UUID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"


class ReportModel(BaseModel):
    # NaN from pandas would otherwise pass and serialize as null.
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        json_schema_serialization_defaults_required=True,
    )


class Calibration(ReportModel):
    brier: float = Field(ge=0, le=1)
    logloss: float = Field(ge=0)
    reliability: float = Field(ge=0)
    rms_gap: float = Field(ge=0, le=1)
    n_rows: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_gap_matches_reliability(self) -> Self:
        if abs(self.rms_gap**2 - self.reliability) > DERIVED_TOLERANCE:
            raise ValueError("rms_gap must be the square root of reliability.")
        return self


class ModelProvenance(ReportModel):
    artifact_id: str = Field(pattern=ARTIFACT_ID_PATTERN)
    fold: int = Field(ge=0)
    routing: Routing
    temperature: float = Field(gt=0)
    calibration: Calibration


class HighlightThreshold(ReportModel):
    value: float = Field(ge=0)
    quantile: float = Field(gt=0, lt=1)


class Team(ReportModel):
    team_id: str = Field(min_length=1)
    name: str = Field(min_length=1)


class Player(ReportModel):
    name: str = Field(min_length=1)
    team_id: str


class CurvePoint(ReportModel):
    r_step_idx: int = Field(ge=0)
    t_ms: int = Field(ge=0)
    p: float = Field(ge=0, le=1)
    p_by_team: dict[str, Annotated[float, Field(ge=0, le=1)]]


class ReportEvent(ReportModel):
    event_id: int = Field(ge=0)
    r_step_idx: int = Field(ge=0)
    t_ms: int = Field(ge=0)
    event_type: EventType
    actor_id: str | None
    victim_id: str | None
    actor_side: Side | None
    delta_p: float = Field(ge=-1, le=1)
    wpa: float | None = Field(ge=-1, le=1)
    delta_p_by_team: dict[str, Annotated[float, Field(ge=-1, le=1)]]

    @model_validator(mode="after")
    def validate_wpa_matches_actor(self) -> Self:
        if (self.wpa is None) != (self.actor_side is None):
            raise ValueError("wpa must be set exactly when actor_side is set.")
        return self


class Round(ReportModel):
    id_round: int = Field(ge=1)
    attacking_team_id: str
    attackers_won: bool
    curve: list[CurvePoint] = Field(min_length=1)
    events: list[ReportEvent]
    highlights: list[int]

    @model_validator(mode="after")
    def validate_steps_and_highlights(self) -> Self:
        steps = [point.r_step_idx for point in self.curve]
        if steps != list(range(len(steps))):
            raise ValueError("Curve r_step_idx must run 0..n-1 without gaps.")

        if any(event.r_step_idx >= len(steps) for event in self.events):
            raise ValueError("Every event must sit on a step of the curve.")

        event_ids = {event.event_id for event in self.events}
        highlights = set(self.highlights)
        if len(highlights) != len(self.highlights) or not highlights <= event_ids:
            raise ValueError("Highlights must be distinct event_ids of this round.")
        return self


class Cs2DemoSource(ReportModel):
    kind: Literal["cs2_demo"] = "cs2_demo"
    sha256: str = Field(pattern=SHA256_PATTERN)


class ValorantMatchSource(ReportModel):
    kind: Literal["valorant_match"] = "valorant_match"
    match_id: str = Field(pattern=UUID_PATTERN)


class CorpusSource(ReportModel):
    kind: Literal["corpus"] = "corpus"
    game_id: int = Field(ge=0)


ReportSource = Annotated[
    Cs2DemoSource | ValorantMatchSource | CorpusSource, Field(discriminator="kind")
]


class Report(ReportModel):
    schema_version: Literal[2] = 2
    game: GameName
    source: ReportSource
    created_at: AwareDatetime
    model: ModelProvenance
    highlight_threshold: HighlightThreshold
    teams: tuple[Team, Team]
    players: dict[str, Player]
    rounds: list[Round] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_created_at_is_utc(self) -> Self:
        if self.created_at.utcoffset() != timedelta(0):
            raise ValueError("created_at must be in UTC.")
        return self

    @model_validator(mode="after")
    def validate_play_order(self) -> Self:
        # Gaps are allowed: a missing id_round is a round the adapter rejected.
        id_rounds = [round_.id_round for round_ in self.rounds]
        if id_rounds != sorted(set(id_rounds)):
            raise ValueError("Rounds must be in play order, with unique id_round.")
        return self

    @model_validator(mode="after")
    def validate_identities(self) -> Self:
        team_ids = {team.team_id for team in self.teams}
        if len(team_ids) != 2:
            raise ValueError("The two teams must have distinct team_ids.")

        if any(player.team_id not in team_ids for player in self.players.values()):
            raise ValueError("Every player must belong to one of the two teams.")

        if any(round_.attacking_team_id not in team_ids for round_ in self.rounds):
            raise ValueError("Every attacking_team_id must be one of the two teams.")

        events = [event for round_ in self.rounds for event in round_.events]
        if len({event.event_id for event in events}) != len(events):
            raise ValueError("event_id must be unique across the report.")

        parties = {event.actor_id for event in events} | {
            event.victim_id for event in events
        }
        if not parties - {None} <= self.players.keys():
            raise ValueError("Every actor and victim must be listed in players.")
        return self

    @model_validator(mode="after")
    def validate_team_frames(self) -> Self:
        team_ids = {team.team_id for team in self.teams}
        for round_ in self.rounds:
            att = round_.attacking_team_id
            for point in round_.curve:
                frame = point.p_by_team
                if (
                    frame.keys() != team_ids
                    or frame[att] != point.p
                    or abs(sum(frame.values()) - 1.0) > DERIVED_TOLERANCE
                ):
                    raise ValueError(
                        f"Round {round_.id_round}: p_by_team must give the attacking "
                        "team p and the other team 1 - p."
                    )
            for event in round_.events:
                frame = event.delta_p_by_team
                if (
                    frame.keys() != team_ids
                    or frame[att] != event.delta_p
                    or abs(sum(frame.values())) > DERIVED_TOLERANCE
                ):
                    raise ValueError(
                        f"Event {event.event_id}: delta_p_by_team must give the "
                        "attacking team delta_p and the other team -delta_p."
                    )
        return self
