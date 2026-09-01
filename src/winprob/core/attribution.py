"""Splits the movement of a win-probability curve between the players who caused it.

Two columns do different jobs. delta_p is the raw movement at a step, always in
the attackers' frame, and it is what the round balance is built from. wpa exists
only where an event has an actor, and carries the sign of that actor's side.

The correctness test for the whole module is the round balance:

    sum(delta_p over events) + drift = p_last - p_first
"""

import logging

import numpy as np
import pandas as pd

from winprob.core.events import EventType, Role, Side

logger = logging.getLogger(__name__)


def compute_event_wpa(
    df_snap: pd.DataFrame,
    df_events: pd.DataFrame,
    prob_col: str = "win_prob",
) -> pd.DataFrame:
    """Attaches curve movement to the events that caused it.

    delta_p stays in the attackers' frame; wpa flips it into the actor's. Events
    sharing a step split delta_p evenly, which is what keeps the round balance exact.
    event_id is assigned here because (id_game, id_round, r_step_idx) is not unique
    when two events land on the same tick, and without it an actor cannot be paired
    with their own victim.
    """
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
    """Consecutive differences of the curve, attached to the step each move ends on."""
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
    """Checks that every bit of curve movement is accounted for.

    sum(delta_p) + drift has to equal p_last - p_first in every round. It is not a
    tautology: the left side is rebuilt from the merged event table, the right comes
    straight off the curve, so agreement means the merges lost and duplicated
    nothing.
    """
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
    """Distribution of curve movement at steps where nothing happened.

    Used as the threshold for highlights. Known limitation: "background" here mixes
    model noise with genuine time decay, so the threshold comes out somewhat too
    high.
    """
    background = (
        df_snap_deltas.loc[~df_snap_deltas["has_event"], "step_diff"].dropna().abs()
    )

    threshold = background.quantile(quantile)

    stats = {
        "threshold": threshold,
        "count": len(background),
        "median": background.median(),
        "q0.90": background.quantile(0.90),
        "q0.95": background.quantile(0.95),
        "q0.99": background.quantile(0.99),
        "max": background.max(),
    }

    return stats


def build_contribution_table(df_wpa: pd.DataFrame) -> pd.DataFrame:
    """One row per party per event — actors and victims kept separate.

    The victim's side is never stored; it is derived from the sign of delta_p, which
    works only because delta_p is in the attackers' frame. Teamkills produce an actor
    row carrying the penalty but no victim row: charging both would count one loss
    twice.
    """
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

    all_highlights = []

    for _, round_events in df.groupby(["id_game", "id_round"]):
        top_events = round_events.nlargest(top_n, "abs_delta")
        all_highlights.append(top_events)

    if not all_highlights:
        return df_wpa.iloc[0:0]

    final_highlights = pd.concat(all_highlights, ignore_index=True)
    final_highlights = final_highlights.drop(columns=["abs_delta"])

    return final_highlights


def aggregate_player_totals(contributions: pd.DataFrame) -> pd.DataFrame:
    """Per-player totals over the contribution table.

    rounds_played is a misnomer worth knowing about: it counts rounds in which the
    player left an event, not rounds they were on the server. Someone who survives a
    round without a frag never enters their own denominator, so quiet players get an
    overstated per-round score.
    """
    df = contributions.copy()
    df["round_key"] = list(zip(df["id_game"], df["id_round"], strict=True))

    round_stats = (
        df.groupby(["player_id", "round_key"])
        .agg(round_wpa=("value", "sum"), round_events=("event_id", "count"))
        .reset_index()
    )

    player_totals = (
        round_stats.groupby("player_id")
        .agg(
            total_wpa=("round_wpa", "sum"),
            total_events=("round_events", "sum"),
            rounds_played=("round_key", "count"),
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
    player_totals["wpa_per_event"] = (
        player_totals["total_wpa"] / player_totals["total_events"]
    )

    sorted_totals = player_totals.sort_values("total_wpa", ascending=False).reset_index(
        drop=True
    )
    return sorted_totals
