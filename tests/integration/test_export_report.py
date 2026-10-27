import pytest

from winprob.cli import app
from winprob.corpus import read_cs2_manifest
from winprob.paths import DATA_DIR, DEMO_DIR
from winprob.report.sanity import END_AGREEMENT_FLOOR, end_agreement
from winprob.report.schema import Report


def test_export_writes_a_valid_out_of_fold_report(demo_path, dataset_df, tmp_path):
    entries = read_cs2_manifest(DATA_DIR / "manifest.csv", DEMO_DIR)
    entry = next(e for e in entries if e.source.endswith(demo_path.name))
    output = tmp_path / "report.json"

    app.main(
        [
            "export-report",
            "--game",
            "cs2",
            "--game-id",
            str(entry.game_id),
            "--output",
            str(output),
        ]
    )

    report = Report.model_validate_json(output.read_text(encoding="utf-8"))
    assert report.model.routing == "out_of_fold"
    assert {team.name for team in report.teams} == {"Ninjas in Pyjamas", "K27"}
    assert end_agreement(report) >= END_AGREEMENT_FLOOR
    assert report.highlight_threshold.value == pytest.approx(0.0147, abs=1e-4)
