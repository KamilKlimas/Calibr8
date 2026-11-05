from typing import get_args

from winprob.core.ports import MatchAdapter
from winprob.games import GAMES, game_adapter
from winprob.report.schema import GameName


def test_registry_covers_exactly_the_games_of_the_report_contract():
    assert set(GAMES) == set(get_args(GameName))


def test_every_registered_game_has_an_adapter_satisfying_the_port():
    for game in GAMES:
        assert isinstance(game_adapter(game), MatchAdapter)
