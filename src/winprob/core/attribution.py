import logging

import numpy as np
import pandas as pd

from winprob.core.events import EventType, Role, Side

logger = logging.getLogger(__name__)

PLAYER_ROUND = ["player_id", "id_game", "id_round"]


def compute_event_wpa(
    df_snap: pd.DataFrame,
    df_events: pd.DataFrame,
    prob_col: str = "win_prob",
) -> pd.DataFrame:
    """Adds delta_p (attackers' frame) and wpa (actor's frame) to every event."""
    df_events = df_events.copy()

    snap_view = df_snap[["id_game", "id_round", "r_step_idx", prob_col]].copy()

    df_events = df_events.merge(
        snap_view.rename(columns={prob_col: "p_after"}),
        on=["id_game", "id_round", "r_step_idx"],
        how="left",
    )

    # Shifting the step key up by one makes a plain join fetch the previous step,
    # with no per-round lookup logic.
    snap_view_before = snap_view.copy()
    snap_view_before["r_step_idx"] += 1

    df_events = df_events.merge(
        snap_view_before.rename(columns={prob_col: "p_before"}),
        on=["id_game", "id_round", "r_step_idx"],
        how="left",
    )

    if df_events["p_before"].isna().any() or df_events["p_after"].isna().any():
        missing_count = (
            df_events["p_before"].isna().sum() + df_events["p_after"].isna().sum()
        )
        raise ValueError(
            f"Missing probabilities found: {missing_count} rows with missing "
            f"p_before or p_after. Check if events align with snapshot steps perfectly."
        )

    df_events["delta_p"] = df_events["p_after"] - df_events["p_before"]

    event_counts = (
        df_events.groupby(["id_game", "id_round", "r_step_idx"])
        .size()
        .reset_index(name="concurrent_events")
    )

    df_events = df_events.merge(
        event_counts, on=["id_game", "id_round", "r_step_idx"], how="left"
    )

    df_events["delta_p"] = df_events["delta_p"] / df_events["concurrent_events"]

    df_events = df_events.drop(columns=["concurrent_events"])

    # NaN, not 0.0: "nobody is credited" has to stay distinguishable from
    # "credited exactly zero", because dropna() downstream relies on it.
    df_events["wpa"] = np.nan

    is_attacker = df_events["actor_side"] == Side.ATTACKERS
    is_defender = df_events["actor_side"] == Side.DEFENDERS

    df_events.loc[is_attacker, "wpa"] = df_events.loc[is_attacker, "delta_p"]
    df_events.loc[is_defender, "wpa"] = -df_events.loc[is_defender, "delta_p"]

    df_events["event_id"] = range(len(df_events))
    return df_events


def prepare_step_deltas(
    df_snap: pd.DataFrame,
    df_wpa: pd.DataFrame,
    prob_col: str = "win_prob",
) -> pd.DataFrame:
    df_snap = df_snap.copy()

    df_snap = df_snap.sort_values(["id_game", "id_round", "r_step_idx"])
    df_snap["step_diff"] = df_snap.groupby(["id_game", "id_round"])[prob_col].diff()

    unique_events = (
        df_wpa[["id_game", "id_round", "r_step_idx"]].drop_duplicates().copy()
    )
    unique_events["has_event"] = True

    df_snap = df_snap.merge(
        unique_events, on=["id_game", "id_round", "r_step_idx"], how="left"
    )
    df_snap["has_event"] = df_snap["has_event"].fillna(False).astype(bool)

    return df_snap


def compute_round_balance(
    df_snap_deltas: pd.DataFrame,
    df_wpa: pd.DataFrame,
    prob_col: str = "win_prob",
) -> pd.DataFrame:
    df_snap = df_snap_deltas.copy()

    df_snap["drift_contrib"] = np.where(
        ~df_snap["has_event"], df_snap["step_diff"], 0.0
    )

    df_snap["abs_diff"] = df_snap["step_diff"].abs()
    df_snap["abs_attr_contrib"] = np.where(
        df_snap["has_event"], df_snap["abs_diff"], 0.0
    )

    round_balance = (
        df_snap.groupby(["id_game", "id_round"])
        .agg(
            p_first=(prob_col, "first"),
            p_last=(prob_col, "last"),
            drift=("drift_contrib", "sum"),
            abs_total=("abs_diff", "sum"),
            abs_attributed=("abs_attr_contrib", "sum"),
        )
        .reset_index()
    )

    round_balance["total_swing"] = round_balance["p_last"] - round_balance["p_first"]

    event_sums = (
        df_wpa.groupby(["id_game", "id_round"])["delta_p"]
        .sum()
        .reset_index(name="event_sum")
    )

    final_balance = round_balance.merge(
        event_sums, on=["id_game", "id_round"], how="left"
    )
    final_balance["event_sum"] = final_balance["event_sum"].fillna(0.0)
    final_balance["residual"] = (
        final_balance["event_sum"]
        + final_balance["drift"]
        - final_balance["total_swing"]
    )

    return final_balance


def compute_noise_floor(
    df_snap_deltas: pd.DataFrame,
    quantile: float = 0.95,
) -> dict[str, float]:
    background = (
        df_snap_deltas.loc[~df_snap_deltas["has_event"], "step_diff"].dropna().abs()
    )

    threshold = background.quantile(quantile)

    stats = {
        "threshold": float(threshold),
        "count": len(background),
        "median": float(background.median()),
        "q0.90": float(background.quantile(0.90)),
        "q0.95": float(background.quantile(0.95)),
        "q0.99": float(background.quantile(0.99)),
        "max": float(background.max()),
    }

    return stats


def build_contribution_table(df_wpa: pd.DataFrame) -> pd.DataFrame:
    base_cols = [
        "event_id",
        "id_match",
        "id_game",
        "id_round",
        "r_step_idx",
        "round_time_ms",
        "event_type",
    ]

    df_actors = df_wpa.dropna(subset=["actor_id", "wpa"]).copy()
    df_actors = df_actors[base_cols + ["actor_id", "wpa"]]
    df_actors = df_actors.rename(columns={"actor_id": "player_id", "wpa": "value"})
    df_actors["role"] = Role.ACTOR

    is_teamkill = (df_wpa["event_type"] == EventType.KILL) & (df_wpa["wpa"] < 0)

    excluded_count = is_teamkill.sum()
    if excluded_count > 0:
        logger.info(f"Filtered out {excluded_count} victim rows due to teamkill")

    df_valid_victims = (
        df_wpa[~is_teamkill].dropna(subset=["victim_id", "delta_p"]).copy()
    )

    df_victims = df_valid_victims[base_cols + ["victim_id", "delta_p"]].copy()
    df_victims = df_victims.rename(columns={"victim_id": "player_id"})

    df_victims["value"] = -df_victims["delta_p"].abs()
    df_victims = df_victims.drop(columns=["delta_p"])
    df_victims["role"] = Role.VICTIM

    contributions = pd.concat([df_actors, df_victims], ignore_index=True)
    contributions = contributions.sort_values(
        ["id_game", "id_round", "r_step_idx", "role"]
    ).reset_index(drop=True)

    return contributions


def find_round_highlights(
    df_wpa: pd.DataFrame,
    threshold: float,
    top_n: int = 3,
) -> pd.DataFrame:
    df = df_wpa.copy()

    df = df.dropna(subset=["delta_p"])
    df["abs_delta"] = df["delta_p"].abs()
    df = df[df["abs_delta"] >= threshold]

    all_highlights: list[pd.DataFrame] = []

    for _, round_events in df.groupby(["id_game", "id_round"]):
        top_events = round_events.nlargest(top_n, "abs_delta")
        all_highlights.append(top_events)

    if not all_highlights:
        return df_wpa.iloc[0:0]

    final_highlights = pd.concat(all_highlights, ignore_index=True)
    final_highlights = final_highlights.drop(columns=["abs_delta"])

    return final_highlights


def aggregate_player_totals(
    contributions: pd.DataFrame,
    rosters: pd.DataFrame,
) -> pd.DataFrame:
    """Per-player totals over every round each player played, with an event or not."""
    round_stats = (
        contributions.groupby(PLAYER_ROUND)
        .agg(round_wpa=("value", "sum"), round_events=("event_id", "count"))
        .reset_index()
    )

    played = rosters[PLAYER_ROUND].drop_duplicates()
    per_round = played.merge(round_stats, on=PLAYER_ROUND, how="outer", indicator=True)
    outside = per_round["_merge"] == "right_only"
    if outside.any():
        raise ValueError(
            "Contributions in rounds the roster does not list: "
            f"{per_round.loc[outside, PLAYER_ROUND].head().to_dict('records')}"
        )

    # A round the player played without an event is worth zero, not missing
    per_round["round_wpa"] = per_round["round_wpa"].fillna(0.0)
    per_round["round_events"] = per_round["round_events"].fillna(0).astype(int)
    per_round["had_event"] = per_round["round_events"] > 0

    player_totals = (
        per_round.groupby("player_id")
        .agg(
            total_wpa=("round_wpa", "sum"),
            total_events=("round_events", "sum"),
            rounds_played=("round_wpa", "size"),
            rounds_with_event=("had_event", "sum"),
            wpa_std=("round_wpa", "std"),
        )
        .reset_index()
    )

    player_totals["wpa_sem"] = player_totals["wpa_std"] / np.sqrt(
        player_totals["rounds_played"]
    )

    player_totals["wpa_per_round"] = (
        player_totals["total_wpa"] / player_totals["rounds_played"]
    )
    has_events = player_totals["total_events"] > 0
    player_totals["wpa_per_event"] = player_totals["total_wpa"] / player_totals[
        "total_events"
    ].where(has_events)

    sorted_totals = player_totals.sort_values("total_wpa", ascending=False).reset_index(
        drop=True
    )
    return sorted_totals
