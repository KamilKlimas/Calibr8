"""Turns a win-probability curve and an event log into per-player credit.

Three stages. `compute_event_wpa` attaches curve movement to the events it
coincided with. `prepare_step_deltas`, `compute_round_balance` and
`compute_noise_floor` check that arithmetic against the curve itself: whether the
credited movement adds up, and whether it is large enough to mean anything.
`build_contribution_table`, `find_round_highlights` and `aggregate_player_totals`
reshape the result.

An event is credited with the probability change that coincided with it, which is
an association and not a cause. See docs/INTERNALS.md for the mechanics and for
the limits of reading these numbers.
"""

import numpy as np
import pandas as pd

from winprob.core.events import EventType, Role, Side


def compute_event_wpa(
    df_snap: pd.DataFrame,
    df_events: pd.DataFrame,
    prob_col: str = "win_prob",
) -> pd.DataFrame:
    """Credits every event with the win-probability change it coincided with.

    An event at step `k` gets `p(k) - p(k - 1)`. Events landing on the same step
    split that movement equally.

    Args:
        df_snap: Snapshot rows, one per emitted step. Requires `id_game`,
            `id_round`, `r_step_idx` and `prob_col`.
        df_events: Canonical events with the columns of `RoundEvent`. Every event
            needs a snapshot on its own step and on the preceding one, so an
            event at `r_step_idx == 0` always fails.
        prob_col: Column in `df_snap` holding P(attackers win) in [0, 1].

    Returns:
        A copy of `df_events` with `p_before`, `p_after`, `delta_p` (attacker
        perspective, split across concurrent events), `wpa` (the same movement
        signed for the actor's own side, NaN when the event has no actor side)
        and `event_id`, positional and stable only within one call.

    Raises:
        ValueError: If an event has no snapshot at its own step or at the
            preceding one.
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
    """Splits each round's curve into per-step movements and flags event steps.

    Differences are taken within `(id_game, id_round)`, so no step subtracts the
    previous round's last probability.

    Args:
        df_snap: Snapshot rows; requires `id_game`, `id_round`, `r_step_idx` and
            `prob_col`.
        df_wpa: Output of `compute_event_wpa`. Only the step keys are read, so an
            unscored event log works here too.
        prob_col: Column in `df_snap` holding P(attackers win).

    Returns:
        A copy of `df_snap` sorted by `(id_game, id_round, r_step_idx)`, with
        `step_diff` (movement since the previous step, NaN on each round's first
        step) and a boolean `has_event`. Consumers rely on that sort order.
    """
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
    """Checks that attributed movement plus drift equals the round's swing.

    `residual` is the error term of that identity. Anything far from zero means
    movement is being double-counted or dropped, and the round's attribution
    cannot be trusted. See docs/INTERNALS.md.

    Args:
        df_snap_deltas: Output of `prepare_step_deltas`, still sorted by
            `(id_game, id_round, r_step_idx)`. `p_first` and `p_last` are
            positional, so unsorted input gives a wrong `total_swing` and no
            error.
        df_wpa: Output of `compute_event_wpa`. `delta_p` is summed per round.
        prob_col: Column holding P(attackers win).

    Returns:
        One row per round with `p_first`, `p_last`, `total_swing`, `drift`,
        `abs_total`, `abs_attributed`, `event_sum` (0.0 for rounds with no
        events) and `residual`.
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
    """Measures how far the curve moves on steps where nothing happened.

    Used as the cutoff in `find_round_highlights`. It bounds more than model
    noise, so read docs/INTERNALS.md before treating it as one.

    Args:
        df_snap_deltas: Output of `prepare_step_deltas`; requires `step_diff` and
            `has_event`.
        quantile: Quantile of the background distribution reported as
            `threshold`.

    Returns:
        Diagnostics keyed by name: `threshold`, `count` of background steps,
        `median`, `q0.90`, `q0.95`, `q0.99` and `max`.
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
    """Reshapes the event log into one row per player per event.

    Actor rows carry `wpa`, victim rows carry `-abs(delta_p)`. Victims of
    teamkills are dropped while the teamkiller keeps their negative actor row.
    See docs/INTERNALS.md.

    Prints a one-line count of the victim rows that were dropped.

    Args:
        df_wpa: Output of `compute_event_wpa`. Requires `event_id`, `id_match`,
            `id_game`, `id_round`, `r_step_idx`, `round_time_ms`, `event_type`,
            `actor_id`, `victim_id`, `wpa` and `delta_p`.

    Returns:
        Long-format contributions with `player_id`, `value`, `role` and the
        identifying columns, sorted by `(id_game, id_round, r_step_idx, role)`.
        Events with no actor produce no actor row and events with no victim
        produce no victim row.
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

    print(
        f"Contribution Table: Filtered out {excluded_count} victim rows due to teamkills."  # noqa: E501
    )

    df_valid_victims = (
        df_wpa[~is_teamkill].dropna(subset=["victim_id", "delta_p"]).copy()
    )

    df_victims = df_valid_victims[base_cols + ["victim_id", "delta_p"]].copy()
    df_victims = df_victims.rename(columns={"victim_id": "player_id"})

    df_victims["value"] = -df_victims["delta_p"].abs()
    df_victims = df_victims.drop(columns=["delta_p"])
    df_victims["role"] = Role.VICTIM  # (B2)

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
    """Picks each round's most decisive events above a threshold.

    Ranks by |delta_p|, so an event is judged by how much it moved the round
    rather than by which side gained.

    Args:
        df_wpa: Output of `compute_event_wpa`; requires `delta_p`, `id_game` and
            `id_round`.
        threshold: Minimum |delta_p| to qualify, normally `threshold` from
            `compute_noise_floor`.
        top_n: Maximum events kept per round.

    Returns:
        The qualifying events with the columns of `df_wpa`. If nothing qualifies,
        an empty frame with the same columns but object dtypes.
    """
    df = df_wpa.copy()

    df = df.dropna(subset=["delta_p"])
    df["abs_delta"] = df["delta_p"].abs()
    df = df[df["abs_delta"] >= threshold]

    all_highlights = []

    for _, round_events in df.groupby(["id_game", "id_round"]):
        top_events = round_events.nlargest(top_n, "abs_delta")
        all_highlights.append(top_events)

    if not all_highlights:
        return pd.DataFrame(columns=df_wpa.columns)

    final_highlights = pd.concat(all_highlights, ignore_index=True)
    final_highlights = final_highlights.drop(columns=["abs_delta"])

    return final_highlights


def aggregate_player_totals(contributions: pd.DataFrame) -> pd.DataFrame:
    """Aggregates contributions into per-player totals.

    Groups by `(player, round)` first and by player second, so the unit of
    analysis is the round. `wpa_sem` describes `wpa_per_round`, not `total_wpa`.
    See docs/INTERNALS.md before ranking anyone by this table.

    Args:
        contributions: Output of `build_contribution_table`. Requires
            `player_id`, `id_game`, `id_round`, `value` and `event_id`.

    Returns:
        One row per player, sorted by `total_wpa` descending, with `total_wpa`,
        `total_events`, `rounds_played`, `wpa_std` (spread of per-round WPA),
        `wpa_sem`, `wpa_per_round` and `wpa_per_event`. `wpa_std` and `wpa_sem`
        are filled with 0.0 for players with a single round, where a sample
        standard deviation is undefined.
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

    player_totals["wpa_std"] = player_totals["wpa_std"].fillna(0.0)
    player_totals["wpa_sem"] = player_totals["wpa_sem"].fillna(0.0)

    sorted_totals = player_totals.sort_values("total_wpa", ascending=False).reset_index(
        drop=True
    )
    return sorted_totals
