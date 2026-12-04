from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from winprob.core.attribution import (
    compute_event_wpa,
    compute_round_balance,
    find_round_highlights,
    prepare_step_deltas,
)
from winprob.core.events import RoundEvent
from winprob.core.perspective import delta_by_team, probability_by_team
from winprob.core.ports import ParsedGame, WinProbModel
from winprob.errors import EngineError, InputRejected
from winprob.report.schema import (
    CurvePoint,
    GameName,
    HighlightThreshold,
    ModelProvenance,
    Player,
    Report,
    ReportEvent,
    ReportSource,
    Round,
    Team,
)

TOP_HIGHLIGHTS = 3

BALANCE_TOLERANCE = 1e-9
"""Phase 4 measured the residual at exactly zero; anything visible is a bug."""


class NoRoundsToReport(InputRejected):
    pass


def score_rounds(snapshots: pd.DataFrame, predictor: WinProbModel) -> pd.DataFrame:
    """Adds `win_prob` round by round, each curve in `r_step_idx` order."""
    scored = snapshots.sort_values(["id_game", "id_round", "r_step_idx"])
    scored = scored.reset_index(drop=True)
    scored["win_prob"] = np.nan

    for _, round_df in scored.groupby(["id_game", "id_round"]):
        curve = np.asarray(predictor.predict_round(round_df), dtype=float)
        if len(curve) != len(round_df):
            raise EngineError(
                f"Round {round_df['id_round'].iloc[0]}: "
                f"the predictor returned {len(curve)} "
                f"probabilities for {len(round_df)} snapshots."
            )
        scored.loc[round_df.index, "win_prob"] = curve

    return scored


def _optional(value: Any) -> Any:
    return None if pd.isna(value) else value


def _curve(
    round_snaps: pd.DataFrame, attacking_team: str, team_ids: tuple[str, str]
) -> list[CurvePoint]:
    steps = round_snaps["r_step_idx"].astype(int).tolist()
    times = round_snaps["round_time_ms"].astype(int).tolist()
    probs = round_snaps["win_prob"].astype(float).tolist()
    return [
        CurvePoint(
            r_step_idx=step,
            t_ms=t_ms,
            p=p,
            p_by_team=probability_by_team(p, attacking_team, team_ids),
        )
        for step, t_ms, p in zip(steps, times, probs, strict=True)
    ]


def _event(
    row: dict[Any, Any], attacking_team: str, team_ids: tuple[str, str]
) -> ReportEvent:
    delta_p = float(row["delta_p"])
    return ReportEvent(
        event_id=int(row["event_id"]),
        r_step_idx=int(row["r_step_idx"]),
        t_ms=int(row["round_time_ms"]),
        event_type=row["event_type"],
        actor_id=_optional(row["actor_id"]),
        victim_id=_optional(row["victim_id"]),
        actor_side=_optional(row["actor_side"]),
        delta_p=delta_p,
        wpa=_optional(row["wpa"]),
        delta_p_by_team=delta_by_team(delta_p, attacking_team, team_ids),
    )


def build_report(
    game: GameName,
    parsed: ParsedGame,
    predictor: WinProbModel,
    provenance: ModelProvenance,
    threshold: HighlightThreshold,
    source: ReportSource,
    created_at: datetime,
) -> Report:
    if not parsed.snapshots:
        raise NoRoundsToReport("No round survived validation.")

    snapshots = pd.DataFrame([snapshot.model_dump() for snapshot in parsed.snapshots])
    if snapshots["id_game"].nunique() != 1:
        raise EngineError("A report describes exactly one game.")
    events = pd.DataFrame(
        [event.model_dump() for event in parsed.events],
        columns=list(RoundEvent.model_fields),
    )

    scored = score_rounds(snapshots, predictor)
    # One call per report: event_id is positional and must not meet another run.
    wpa = compute_event_wpa(scored, events)

    balance = compute_round_balance(prepare_step_deltas(scored, wpa), wpa)
    worst = balance["residual"].abs().max()
    if worst > BALANCE_TOLERANCE:
        raise EngineError(f"Round balance does not close: residual {worst:.2e}.")

    highlights = find_round_highlights(wpa, threshold.value, top_n=TOP_HIGHLIGHTS)

    metadata = parsed.metadata
    team_ids = (metadata.teams[0].team_id, metadata.teams[1].team_id)
    rounds: list[Round] = []
    # ParsedGame guarantees these keys are exactly the snapshot rounds.
    for id_round, info in sorted(metadata.rounds.items()):
        round_snaps = scored.loc[scored["id_round"] == id_round]
        round_events = wpa.loc[wpa["id_round"] == id_round].sort_values("event_id")
        round_highlights = highlights.loc[
            highlights["id_round"] == id_round, "event_id"
        ]
        rounds.append(
            Round(
                id_round=id_round,
                attacking_team_id=info.attacking_team,
                attackers_won=bool(round_snaps["attackers_won"].iloc[0]),
                curve=_curve(round_snaps, info.attacking_team, team_ids),
                events=[
                    _event(row, info.attacking_team, team_ids)
                    for row in round_events.to_dict("records")
                ],
                highlights=round_highlights.astype(int).tolist(),
            )
        )

    return Report(
        game=game,
        source=source,
        created_at=created_at,
        model=provenance,
        highlight_threshold=threshold,
        teams=(
            Team(team_id=metadata.teams[0].team_id, name=metadata.teams[0].name),
            Team(team_id=metadata.teams[1].team_id, name=metadata.teams[1].name),
        ),
        players={
            player_id: Player(name=info.name or player_id, team_id=info.team_id)
            for player_id, info in metadata.players.items()
        },
        rounds=rounds,
    )
