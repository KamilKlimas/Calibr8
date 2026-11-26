import json

import pytest

from winprob.api.app import create_app
from winprob.api.openapi import OPENAPI_PATH, main, openapi_json


def schemas() -> dict:
    return json.loads(openapi_json())["components"]["schemas"]


def test_committed_openapi_matches_the_current_api():
    committed = OPENAPI_PATH.read_text(encoding="utf-8")

    assert committed == openapi_json(), (
        "web/openapi.json is stale: run `uv run python -m winprob.api.openapi`"
    )


def test_openapi_is_built_without_loading_any_game():
    def load(game, defaults):
        pytest.fail("the contract must not need artifacts")

    paths = create_app(load).openapi()["paths"]

    assert "/api/games/{game}/{game_id}/report" in paths
    assert "/api/games/{game}/model" in paths


def test_fields_with_defaults_are_required_in_the_contract():
    assert {"schema_version", "source", "created_at"} <= set(
        schemas()["Report"]["required"]
    )
    assert schemas()["Ping"]["required"] == ["status"]


def test_export_writes_the_contract_with_unix_line_endings(tmp_path):
    path = tmp_path / "openapi.json"

    main([str(path)])

    assert path.read_bytes() == openapi_json().encode("utf-8")
    assert b"\r\n" not in path.read_bytes()
