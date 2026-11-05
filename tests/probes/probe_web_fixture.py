import argparse
import json
from typing import Any

from winprob.paths import PROJECT_ROOT, REPORTS_DIR
from winprob.report.schema import Report

FIXTURES_DIR = PROJECT_ROOT / "web" / "src" / "fixtures"

HEADER = (
    "// Generated from reports/{name}.json by tests/probes/probe_web_fixture.py; "
    "do not edit by hand.\n"
    "/* eslint-disable no-loss-of-precision -- shortest round-trip floats; "
    "the rule misreads exact ties */\n"
    "import type {{ Report }} from '../api/report'\n"
    "\n"
    "export const report: Report = "
)


def _inline(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _block(items: list[str], indent: str) -> str:
    inner = "".join(f"{indent}  {item},\n" for item in items)
    return f"[\n{inner}{indent}]"


def _round(round_: dict[str, Any]) -> str:
    pad = "      "
    fields = [
        f'"id_round": {_inline(round_["id_round"])}',
        f'"attacking_team_id": {_inline(round_["attacking_team_id"])}',
        f'"attackers_won": {_inline(round_["attackers_won"])}',
        f'"curve": {_block([_inline(p) for p in round_["curve"]], pad)}',
        f'"events": {_block([_inline(e) for e in round_["events"]], pad)}',
        f'"highlights": {_inline(round_["highlights"])}',
    ]
    return "{\n" + "".join(f"{pad}{field},\n" for field in fields) + "    }"


def render(report: Report) -> str:
    data = report.model_dump(mode="json")
    players = "".join(
        f"    {_inline(player_id)}: {_inline(player)},\n"
        for player_id, player in sorted(
            data["players"].items(),
            key=lambda item: (item[1]["team_id"], item[1]["name"].lower()),
        )
    )
    fields = [
        f'"schema_version": {_inline(data["schema_version"])}',
        f'"game": {_inline(data["game"])}',
        '"model": {\n'
        + "".join(
            f"    {_inline(key)}: {_inline(value)},\n"
            for key, value in data["model"].items()
        )
        + "  }",
        f'"highlight_threshold": {_inline(data["highlight_threshold"])}',
        f'"teams": {_block([_inline(t) for t in data["teams"]], "  ")}',
        '"players": {\n' + players + "  }",
        f'"rounds": {_block([_round(r) for r in data["rounds"]], "  ")}',
    ]
    return "{\n" + "".join(f"  {field},\n" for field in fields) + "}\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="report_cs2_12")
    name = parser.parse_args().name

    source = REPORTS_DIR / f"{name}.json"
    report = Report.model_validate_json(source.read_text(encoding="utf-8"))

    target = FIXTURES_DIR / f"{name}.ts"
    target.write_text(
        HEADER.format(name=name) + render(report), encoding="utf-8", newline="\n"
    )
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
