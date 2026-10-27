from typing import Any

import pytest
from pydantic import ValidationError

from winprob.core.metadata import GameMetadata, RoundInfo


def metadata_data() -> dict[str, Any]:
    return {
        "teams": [
            {"team_id": "A", "name": "FURIA"},
            {"team_id": "B", "name": "Team Vitality"},
        ],
        "players": {
            "1": {"name": "FalleN", "team_id": "A"},
            "2": {"name": "ZywOo", "team_id": "B"},
        },
        "rounds": {
            1: {"attacking_team": "A", "roster": {"1", "2"}},
            3: {"attacking_team": "B", "roster": {"1", "2"}},
        },
    }


def test_valid_metadata_passes():
    metadata = GameMetadata.model_validate(metadata_data())

    assert metadata.rounds[3].attacking_team == "B"
    assert metadata.rounds[1].roster == {"1", "2"}


def test_team_ids_must_be_distinct():
    data = metadata_data()
    data["teams"][1]["team_id"] = "A"

    with pytest.raises(ValidationError, match="distinct team_ids"):
        GameMetadata.model_validate(data)


@pytest.mark.parametrize("n_teams", [1, 3])
def test_metadata_has_exactly_two_teams(n_teams: int) -> None:
    data = metadata_data()
    data["teams"] = [{"team_id": f"t{i}", "name": f"Team {i}"} for i in range(n_teams)]

    with pytest.raises(ValidationError, match="teams"):
        GameMetadata.model_validate(data)


def test_player_of_an_unknown_team_is_rejected():
    data = metadata_data()
    data["players"]["2"]["team_id"] = "C"

    with pytest.raises(ValidationError, match=r"Unknown team_ids: \['C'\]"):
        GameMetadata.model_validate(data)


def test_attacking_team_must_be_known():
    data = metadata_data()
    data["rounds"][3]["attacking_team"] = "C"

    with pytest.raises(ValidationError, match=r"Unknown team_ids: \['C'\]"):
        GameMetadata.model_validate(data)


def test_misspelled_field_is_rejected_by_name():
    data = {"attacking_team": "A", "roster": set(), "rooster": set()}

    with pytest.raises(ValidationError, match="rooster"):
        RoundInfo.model_validate(data)


def test_metadata_cannot_be_edited_after_the_adapter_built_it():
    metadata = GameMetadata.model_validate(metadata_data())

    with pytest.raises(ValidationError):
        metadata.rounds[1].attacking_team = "B"
    assert isinstance(metadata.rounds[1].roster, frozenset)


def test_roster_must_list_known_players():
    data = metadata_data()
    data["rounds"][1]["roster"] = {"1", "ghost"}

    with pytest.raises(ValidationError, match=r"Unknown players: \['ghost'\]"):
        GameMetadata.model_validate(data)
