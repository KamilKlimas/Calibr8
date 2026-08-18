import numpy as np

from winprob.core.events import Side


def compute_event_wpa(df_snap, df_events, prob_col="win_prob"):
    df_events = df_events.copy()

    snap_view = df_snap[["id_game", "id_round", "r_step_idx", prob_col]].copy()

    df_events = df_events.merge(
        snap_view.rename(columns={prob_col: "p_after"}),
        on=["id_game", "id_round", "r_step_idx"],
        how="left",
    )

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

    df_events["wpa"] = np.nan

    is_attacker = df_events["actor_side"] == Side.ATTACKERS
    is_defender = df_events["actor_side"] == Side.DEFENDERS

    df_events.loc[is_attacker, "wpa"] = df_events.loc[is_attacker, "delta_p"]
    df_events.loc[is_defender, "wpa"] = -df_events.loc[is_defender, "delta_p"]

    return df_events


def prepare_step_deltas(df_snap, df_wpa, prob_col="win_prob"):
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


def compute_round_balance(df_snap_deltas, df_wpa, prob_col="win_prob"):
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


def compute_noise_floor(df_snap_deltas, quantile=0.95):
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
