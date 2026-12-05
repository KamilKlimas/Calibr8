from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest
import requests

from winprob.bundle import (
    BUNDLE_URL,
    BUNDLE_URL_ENV,
    MARKER_NAME,
    PLAYER_COLUMNS,
    anonymize_report,
    bundle_url,
    install_bundle,
    load_showcase,
    pseudonymize_players,
    write_bundle,
)
from winprob.core.events import EventType, Side
from winprob.errors import ArtifactError
from winprob.report.schema import (
    Calibration,
    CorpusSource,
    CurvePoint,
    GameName,
    HighlightThreshold,
    ModelProvenance,
    Player,
    Report,
    ReportEvent,
    Round,
    Team,
)

ARTIFACT_ID = "0123456789abcdef"


def events_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id_round": [1, 1, 2, 2],
            "event_type": ["KILL", "KILL", "PLANT", "KILL"],
            "actor_id": ["765611", "765622", "765611", None],
            "victim_id": ["765622", "765633", None, "765611"],
            "actor_side": ["ATTACKERS", "DEFENDERS", "ATTACKERS", None],
        }
    )


def test_no_original_player_id_survives():
    original = events_frame()
    hidden = pseudonymize_players(original)
    real_ids = set(original["actor_id"].dropna()) | set(original["victim_id"].dropna())
    seen = set(hidden["actor_id"].dropna()) | set(hidden["victim_id"].dropna())
    assert seen.isdisjoint(real_ids)


def test_events_that_shared_a_player_still_share_one():
    original = events_frame()
    hidden = pseudonymize_players(original)
    before = pd.concat([original[c] for c in PLAYER_COLUMNS]).factorize()[0]
    after = pd.concat([hidden[c] for c in PLAYER_COLUMNS]).factorize()[0]
    assert (before == after).all()


def test_missing_players_stay_missing():
    original = events_frame()
    hidden = pseudonymize_players(original)
    for column in PLAYER_COLUMNS:
        assert (hidden[column].isna() == original[column].isna()).all()


def test_columns_other_than_players_are_untouched():
    original = events_frame()
    hidden = pseudonymize_players(original)
    others = [c for c in original.columns if c not in PLAYER_COLUMNS]
    pd.testing.assert_frame_equal(hidden[others], original[others])


def test_same_events_get_the_same_pseudonyms_on_every_run():
    first = pseudonymize_players(events_frame())
    second = pseudonymize_players(events_frame().sample(frac=1, random_state=0))
    pd.testing.assert_frame_equal(first, second.sort_index())


def test_input_frame_is_not_modified():
    original = events_frame()
    pseudonymize_players(original)
    pd.testing.assert_frame_equal(original, events_frame())


def scored_report(game: GameName = "cs2", artifact_id: str = ARTIFACT_ID) -> Report:
    team_ids = ("t1", "t2")
    curve = [
        CurvePoint(r_step_idx=i, t_ms=i * 1000, p=p, p_by_team={"t1": p, "t2": 1 - p})
        for i, p in enumerate([0.5, 0.75])
    ]
    kill = ReportEvent(
        event_id=0,
        r_step_idx=1,
        t_ms=1000,
        event_type=EventType.KILL,
        actor_id="765611",
        victim_id="765622",
        actor_side=Side.ATTACKERS,
        delta_p=0.25,
        wpa=0.25,
        delta_p_by_team={"t1": 0.25, "t2": -0.25},
    )
    return Report(
        game=game,
        source=CorpusSource(game_id=12),
        created_at=datetime(2026, 12, 5, tzinfo=UTC),
        model=ModelProvenance(
            artifact_id=artifact_id,
            fold=3,
            routing="out_of_fold",
            temperature=1.1,
            calibration=Calibration(
                brier=0.16, logloss=0.47, reliability=0.0004, rms_gap=0.02, n_rows=9
            ),
        ),
        highlight_threshold=HighlightThreshold(value=0.05, quantile=0.95),
        teams=(Team(team_id="t1", name="Alpha"), Team(team_id="t2", name="Bravo")),
        players={
            "765611": Player(name="shooter", team_id=team_ids[0]),
            "765622": Player(name="target", team_id=team_ids[1]),
        },
        rounds=[
            Round(
                id_round=1,
                attacking_team_id="t1",
                attackers_won=True,
                curve=curve,
                events=[kill],
                highlights=[0],
            )
        ],
    )


def test_anonymized_report_keeps_every_number():
    original = scored_report()
    hidden = anonymize_report(original, keep_names=False)
    assert hidden.rounds[0].curve == original.rounds[0].curve
    assert hidden.rounds[0].events[0].wpa == original.rounds[0].events[0].wpa
    assert hidden.model == original.model


def test_anonymized_report_drops_real_player_ids():
    hidden = anonymize_report(scored_report(), keep_names=True)
    event = hidden.rounds[0].events[0]
    assert {event.actor_id, event.victim_id} == set(hidden.players)
    assert set(hidden.players).isdisjoint({"765611", "765622"})


def test_private_player_names_are_replaced_and_public_ones_kept():
    private = anonymize_report(scored_report(), keep_names=False)
    public = anonymize_report(scored_report(), keep_names=True)
    assert {p.name for p in private.players.values()} == {"Player 1", "Player 2"}
    assert {p.name for p in public.players.values()} == {"shooter", "target"}


def test_anonymized_player_stays_on_their_team():
    hidden = anonymize_report(scored_report(), keep_names=True)
    actor = hidden.rounds[0].events[0].actor_id
    assert actor is not None
    assert hidden.players[actor].team_id == "t1"


def source_files(tmp_path: Path) -> dict[str, Path]:
    model = tmp_path / "fold_0.pt"
    model.write_bytes(b"weights")
    corpus = tmp_path / "dataset.parquet"
    corpus.write_bytes(b"corpus")
    return {"models/fold_0.pt": model, "data/dataset.parquet": corpus}


def install_roots(tmp_path: Path) -> dict[str, Path]:
    return {"data": tmp_path / "data", "models": tmp_path / "models"}


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body = body
        self.status = status

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status}")

    def iter_content(self, chunk_size: int):
        yield self.body


class FakeGet:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.calls = 0

    def __call__(self, url: str, **kwargs: object) -> FakeResponse:
        self.calls += 1
        return FakeResponse(self.body, self.status)


def packed(tmp_path: Path, members: dict[str, Path] | None = None) -> tuple[bytes, str]:
    archive = tmp_path / "bundle.zip"
    sha256 = write_bundle(members or source_files(tmp_path), archive)
    return archive.read_bytes(), sha256


def test_same_files_always_pack_into_the_same_bytes(tmp_path):
    files = source_files(tmp_path)
    first = write_bundle(files, tmp_path / "a.zip")
    second = write_bundle(dict(reversed(files.items())), tmp_path / "b.zip")
    assert first == second


def test_bundle_installs_each_member_under_its_root(tmp_path):
    body, sha256 = packed(tmp_path)
    roots = install_roots(tmp_path)
    install_bundle("u", sha256, roots, roots["data"] / MARKER_NAME, FakeGet(body))
    assert (roots["models"] / "fold_0.pt").read_bytes() == b"weights"
    assert (roots["data"] / "dataset.parquet").read_bytes() == b"corpus"


def test_installed_bundle_is_not_downloaded_again(tmp_path):
    body, sha256 = packed(tmp_path)
    roots = install_roots(tmp_path)
    get = FakeGet(body)
    marker = roots["data"] / MARKER_NAME
    assert install_bundle("u", sha256, roots, marker, get)
    assert not install_bundle("u", sha256, roots, marker, get)
    assert get.calls == 1


def test_bundle_with_a_wrong_checksum_is_refused_and_installs_nothing(tmp_path):
    body, _ = packed(tmp_path)
    roots = install_roots(tmp_path)
    with pytest.raises(ArtifactError):
        install_bundle("u", "f" * 64, roots, roots["data"] / MARKER_NAME, FakeGet(body))
    assert not (roots["models"] / "fold_0.pt").exists()
    assert not (roots["data"] / MARKER_NAME).exists()


def test_new_bundle_replaces_one_it_installed_before(tmp_path):
    roots = install_roots(tmp_path)
    marker = roots["data"] / MARKER_NAME
    files = source_files(tmp_path)
    old_body, old_sha = packed(tmp_path, files)
    install_bundle("u", old_sha, roots, marker, FakeGet(old_body))
    files["models/fold_0.pt"].write_bytes(b"retrained")
    new_body, new_sha = packed(tmp_path, files)
    install_bundle("u", new_sha, roots, marker, FakeGet(new_body))
    assert (roots["models"] / "fold_0.pt").read_bytes() == b"retrained"


def test_bundle_never_overwrites_files_it_did_not_install(tmp_path):
    body, sha256 = packed(tmp_path)
    roots = install_roots(tmp_path)
    local = roots["models"] / "fold_0.pt"
    local.parent.mkdir(parents=True)
    local.write_bytes(b"my own model")
    with pytest.raises(ArtifactError):
        install_bundle("u", sha256, roots, roots["data"] / MARKER_NAME, FakeGet(body))
    assert local.read_bytes() == b"my own model"


@pytest.mark.parametrize(
    "name",
    ["../escape.txt", "data/../../escape.txt", "/abs/file", "other/file", "data"],
)
def test_member_outside_the_install_roots_is_refused(tmp_path, name):
    payload = tmp_path / "payload"
    payload.write_bytes(b"x")
    body, sha256 = packed(tmp_path, {name: payload})
    roots = install_roots(tmp_path)
    with pytest.raises(ArtifactError):
        install_bundle("u", sha256, roots, roots["data"] / MARKER_NAME, FakeGet(body))
    assert not (tmp_path / "escape.txt").exists()


def test_failed_download_is_an_artifact_error(tmp_path):
    roots = install_roots(tmp_path)
    with pytest.raises(ArtifactError):
        install_bundle(
            "u", "0" * 64, roots, roots["data"] / MARKER_NAME, FakeGet(b"", 404)
        )


def test_bundle_url_can_be_overridden_for_a_local_mirror(monkeypatch):
    monkeypatch.setenv(BUNDLE_URL_ENV, "http://mirror/bundle.zip")
    assert bundle_url() == "http://mirror/bundle.zip"
    monkeypatch.setenv(BUNDLE_URL_ENV, "")
    assert bundle_url() == BUNDLE_URL


def test_showcase_is_keyed_by_its_corpus_game(tmp_path):
    path = tmp_path / "showcase.json"
    path.write_text(scored_report().model_dump_json(), encoding="utf-8")
    assert set(load_showcase(path, "cs2", ARTIFACT_ID)) == {12}


def test_missing_showcase_means_no_fallback(tmp_path):
    assert load_showcase(tmp_path / "absent.json", "cs2", ARTIFACT_ID) == {}
    assert load_showcase(None, "cs2", ARTIFACT_ID) == {}


def test_showcase_scored_by_other_artifacts_stops_startup(tmp_path):
    path = tmp_path / "showcase.json"
    stale = scored_report(artifact_id="fedcba9876543210")
    path.write_text(stale.model_dump_json(), encoding="utf-8")
    with pytest.raises(ArtifactError):
        load_showcase(path, "cs2", ARTIFACT_ID)


def test_showcase_of_another_game_stops_startup(tmp_path):
    path = tmp_path / "showcase.json"
    path.write_text(scored_report(game="valorant").model_dump_json(), encoding="utf-8")
    with pytest.raises(ArtifactError):
        load_showcase(path, "cs2", ARTIFACT_ID)
