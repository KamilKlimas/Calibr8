import pandas as pd
import pytest

from winprob.core.attribution import (
    aggregate_player_totals,
    build_contribution_table,
    compute_event_wpa,
    compute_round_balance,
    find_round_highlights,
    prepare_step_deltas,
)
from winprob.core.events import EventType, Role, Side

TOL = 1e-12


def make_snapshots(probs, id_game=1, id_round=1):
    return pd.DataFrame(
        {
            "id_game": id_game,
            "id_round": id_round,
            "r_step_idx": range(len(probs)),
            "win_prob": probs,
        }
    )


def make_event(
    r_step_idx: int,
    event_type: EventType = EventType.KILL,
    actor_side: Side | None = Side.ATTACKERS,
    actor_id: str | None = "A1",
    victim_id: str | None = "D1",
    id_game: int = 1,
    id_round: int = 1,
    id_match: int = 1,
) -> dict:
    return {
        "id_match": id_match,
        "id_game": id_game,
        "id_round": id_round,
        "round_time_ms": r_step_idx * 1000,
        "r_step_idx": r_step_idx,
        "event_type": event_type,
        "actor_id": actor_id,
        "victim_id": victim_id,
        "actor_side": actor_side,
    }


def roster(*players: str, id_round: int = 1, id_game: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {"player_id": list(players), "id_game": id_game, "id_round": id_round}
    )


def balance_of(df_snap, df_events):
    df_wpa = compute_event_wpa(df_snap, df_events)
    deltas = prepare_step_deltas(df_snap, df_wpa)
    return compute_round_balance(deltas, df_wpa)


def test_residual_is_zero_on_a_hand_built_round():
    df_snap = make_snapshots([0.50, 0.52, 0.72, 0.70, 0.60])
    df_events = pd.DataFrame(
        [
            make_event(2, actor_side=Side.ATTACKERS),
            make_event(4, actor_side=Side.DEFENDERS, actor_id="D2", victim_id="A3"),
        ]
    )

    balance = balance_of(df_snap, df_events)

    assert len(balance) == 1
    assert balance.at[0, "total_swing"] == pytest.approx(0.10, abs=TOL)
    assert balance.at[0, "event_sum"] == pytest.approx(0.10, abs=TOL)
    assert balance.at[0, "drift"] == pytest.approx(0.00, abs=TOL)
    assert balance.at[0, "residual"] == pytest.approx(0.0, abs=TOL)


def test_residual_is_zero_when_the_round_has_no_events():
    df_snap = pd.concat(
        [
            make_snapshots([0.4, 0.45, 0.6], id_round=1),
            make_snapshots([0.5, 0.9], id_round=2),
        ],
        ignore_index=True,
    )
    df_events = pd.DataFrame([make_event(1, id_round=2)])

    balance = balance_of(df_snap, df_events).set_index("id_round")

    assert balance.at[1, "event_sum"] == pytest.approx(0.0, abs=TOL)
    assert balance.at[1, "drift"] == pytest.approx(0.2, abs=TOL)
    assert balance.at[1, "residual"] == pytest.approx(0.0, abs=TOL)


def test_residual_is_zero_across_several_rounds_and_games():
    frames = [
        make_snapshots([0.5, 0.6, 0.4], id_game=1, id_round=1),
        make_snapshots([0.2, 0.3, 0.9], id_game=1, id_round=2),
        make_snapshots([0.8, 0.1], id_game=2, id_round=1),
    ]
    df_snap = pd.concat(frames, ignore_index=True)
    df_events = pd.DataFrame(
        [
            make_event(1, id_game=1, id_round=1),
            make_event(2, id_game=1, id_round=2),
            make_event(1, id_game=2, id_round=1, actor_side=Side.DEFENDERS),
        ]
    )

    balance = balance_of(df_snap, df_events)

    assert len(balance) == 3
    assert balance["residual"].abs().max() == pytest.approx(0.0, abs=TOL)


def test_attacker_keeps_the_sign_and_defender_flips_it():
    df_snap = make_snapshots([0.5, 0.7, 0.5])
    df_events = pd.DataFrame(
        [
            make_event(1, actor_side=Side.ATTACKERS, actor_id="A1"),
            make_event(2, actor_side=Side.DEFENDERS, actor_id="D1", victim_id="A2"),
        ]
    )

    df_wpa = compute_event_wpa(df_snap, df_events).set_index("actor_id")

    assert df_wpa.at["A1", "delta_p"] == pytest.approx(0.2, abs=TOL)
    assert df_wpa.at["A1", "wpa"] == pytest.approx(0.2, abs=TOL)

    assert df_wpa.at["D1", "delta_p"] == pytest.approx(-0.2, abs=TOL)
    assert df_wpa.at["D1", "wpa"] == pytest.approx(0.2, abs=TOL)


def test_events_without_an_actor_side_get_nan_wpa_not_zero():
    df_snap = make_snapshots([0.5, 0.9])
    df_events = pd.DataFrame(
        [
            make_event(
                1,
                event_type=EventType.EXPLODE,
                actor_side=None,
                actor_id=None,
                victim_id=None,
            )
        ]
    )

    df_wpa = compute_event_wpa(df_snap, df_events)

    assert pd.isna(df_wpa.at[0, "wpa"])
    assert df_wpa.at[0, "delta_p"] == pytest.approx(0.4, abs=TOL)


def test_concurrent_events_split_one_step_between_them():
    df_snap = make_snapshots([0.5, 0.5, 0.8])
    df_events = pd.DataFrame(
        [
            make_event(2, actor_id="A1", victim_id="D1"),
            make_event(2, actor_id="A1", victim_id="D2"),
        ]
    )

    df_wpa = compute_event_wpa(df_snap, df_events)

    assert len(df_wpa) == 2
    assert df_wpa["delta_p"].tolist() == pytest.approx([0.15, 0.15], abs=TOL)
    assert df_wpa["delta_p"].sum() == pytest.approx(0.3, abs=TOL)


def test_concurrent_events_still_balance():
    df_snap = make_snapshots([0.5, 0.5, 0.8])
    df_events = pd.DataFrame(
        [
            make_event(2, actor_id="A1", victim_id="D1"),
            make_event(2, actor_id="A2", victim_id="D2"),
        ]
    )

    balance = balance_of(df_snap, df_events)

    assert balance.at[0, "residual"] == pytest.approx(0.0, abs=TOL)


def test_event_on_the_first_step_raises():
    df_snap = make_snapshots([0.5, 0.6])
    df_events = pd.DataFrame([make_event(0)])

    with pytest.raises(ValueError, match="Missing probabilities"):
        compute_event_wpa(df_snap, df_events)


def test_event_on_a_step_that_has_no_snapshot_raises():
    df_snap = make_snapshots([0.5, 0.6])
    df_events = pd.DataFrame([make_event(7)])

    with pytest.raises(ValueError, match="Missing probabilities"):
        compute_event_wpa(df_snap, df_events)


def test_first_step_of_each_round_has_no_diff():
    df_snap = pd.concat(
        [
            make_snapshots([0.5, 0.6], id_round=1),
            make_snapshots([0.2, 0.3], id_round=2),
        ],
        ignore_index=True,
    )
    df_events = pd.DataFrame([make_event(1, id_round=1)])

    deltas = prepare_step_deltas(df_snap, df_events)

    firsts = deltas.loc[deltas["r_step_idx"] == 0, "step_diff"]
    assert bool(firsts.isna().all())
    assert len(firsts) == 2


def test_has_event_flags_exactly_the_event_steps():
    df_snap = make_snapshots([0.5, 0.6, 0.7, 0.8])
    df_events = pd.DataFrame([make_event(2)])

    deltas = prepare_step_deltas(df_snap, df_events)

    flagged = set(deltas.loc[deltas["has_event"], "r_step_idx"])
    assert flagged == {2}


def test_step_deltas_does_not_add_or_drop_rows():
    df_snap = make_snapshots([0.5, 0.6, 0.7])
    df_events = pd.DataFrame(
        [make_event(2, victim_id="D1"), make_event(2, victim_id="D2")]
    )

    deltas = prepare_step_deltas(df_snap, df_events)

    assert len(deltas) == len(df_snap)


def test_teamkill_drops_the_victim_but_keeps_the_killer():
    df_snap = make_snapshots([0.5, 0.4])
    df_events = pd.DataFrame(
        [make_event(1, actor_side=Side.ATTACKERS, actor_id="A1", victim_id="A2")]
    )

    df_wpa = compute_event_wpa(df_snap, df_events)
    contributions = build_contribution_table(df_wpa)

    assert set(contributions["player_id"]) == {"A1"}
    assert contributions.at[0, "role"] == Role.ACTOR


def test_victim_rows_are_never_positive():
    df_snap = make_snapshots([0.5, 0.7, 0.4])
    df_events = pd.DataFrame(
        [
            make_event(1, actor_side=Side.ATTACKERS, actor_id="A1", victim_id="D1"),
            make_event(2, actor_side=Side.DEFENDERS, actor_id="D2", victim_id="A2"),
        ]
    )

    df_wpa = compute_event_wpa(df_snap, df_events)
    contributions = build_contribution_table(df_wpa)

    victims = contributions[contributions["role"] == Role.VICTIM]
    assert len(victims) == 2
    assert bool((victims["value"] <= 0).all())


def test_actor_and_victim_rows_are_produced_per_event():
    df_snap = make_snapshots([0.5, 0.7])
    df_events = pd.DataFrame([make_event(1, actor_id="A1", victim_id="D1")])

    contributions = build_contribution_table(compute_event_wpa(df_snap, df_events))

    assert sorted(contributions["player_id"]) == ["A1", "D1"]
    assert set(contributions["role"]) == {Role.ACTOR, Role.VICTIM}


def test_highlights_drop_events_below_the_threshold():
    df_snap = make_snapshots([0.50, 0.51, 0.81])
    df_events = pd.DataFrame(
        [
            make_event(1, actor_id="A1", victim_id="D1"),  # 0.01
            make_event(2, actor_id="A2", victim_id="D2"),  # 0.30
        ]
    )

    df_wpa = compute_event_wpa(df_snap, df_events)
    highlights = find_round_highlights(df_wpa, threshold=0.1)

    assert len(highlights) == 1
    assert highlights.at[0, "actor_id"] == "A2"


def test_highlights_keep_at_most_top_n_per_round():
    df_snap = make_snapshots([0.0, 0.2, 0.4, 0.6, 0.8])
    df_events = pd.DataFrame([make_event(i, actor_id=f"A{i}") for i in range(1, 5)])

    df_wpa = compute_event_wpa(df_snap, df_events)
    highlights = find_round_highlights(df_wpa, threshold=0.0, top_n=2)

    assert len(highlights) == 2


def test_highlights_return_empty_frame_when_nothing_qualifies():
    df_snap = make_snapshots([0.5, 0.51])
    df_events = pd.DataFrame([make_event(1)])

    df_wpa = compute_event_wpa(df_snap, df_events)
    highlights = find_round_highlights(df_wpa, threshold=0.9)

    assert len(highlights) == 0
    assert list(highlights.columns) == list(df_wpa.columns)
    assert highlights.dtypes.equals(df_wpa.dtypes)


def test_player_totals_equal_the_sum_of_their_contributions():
    df_snap = pd.concat(
        [
            make_snapshots([0.5, 0.7], id_round=1),
            make_snapshots([0.5, 0.3], id_round=2),
        ],
        ignore_index=True,
    )
    df_events = pd.DataFrame(
        [
            make_event(1, id_round=1, actor_id="A1", victim_id="D1"),
            make_event(
                1,
                id_round=2,
                actor_side=Side.DEFENDERS,
                actor_id="D1",
                victim_id="A1",
            ),
        ]
    )

    contributions = build_contribution_table(compute_event_wpa(df_snap, df_events))
    rosters = pd.concat(
        [roster("A1", "D1", id_round=1), roster("A1", "D1", id_round=2)]
    )
    totals = aggregate_player_totals(contributions, rosters).set_index("player_id")

    expected: dict[str, float] = {}
    for player, value in zip(
        contributions["player_id"], contributions["value"], strict=True
    ):
        expected[player] = expected.get(player, 0.0) + value

    for player, total in expected.items():
        assert totals.at[player, "total_wpa"] == pytest.approx(total, abs=TOL)


def test_rounds_count_distinct_rounds_not_events():
    df_snap = make_snapshots([0.5, 0.6, 0.7])
    df_events = pd.DataFrame(
        [
            make_event(1, actor_id="A1", victim_id="D1"),
            make_event(2, actor_id="A1", victim_id="D2"),
        ]
    )

    contributions = build_contribution_table(compute_event_wpa(df_snap, df_events))
    rosters = roster("A1", "D1", "D2")
    totals = aggregate_player_totals(contributions, rosters).set_index("player_id")

    assert totals.at["A1", "rounds_played"] == 1
    assert totals.at["A1", "rounds_with_event"] == 1
    assert totals.at["A1", "total_events"] == 2


def two_rounds_one_kill():
    df_snap = pd.concat(
        [
            make_snapshots([0.5, 0.7], id_round=1),
            make_snapshots([0.5, 0.5], id_round=2),
        ],
        ignore_index=True,
    )
    df_events = pd.DataFrame([make_event(1, id_round=1, actor_id="A1")])
    return build_contribution_table(compute_event_wpa(df_snap, df_events))


def test_a_silent_round_still_counts_as_played():
    contributions = two_rounds_one_kill()
    rosters = pd.concat(
        [roster("A1", "D1", id_round=1), roster("A1", "D1", id_round=2)]
    )

    totals = aggregate_player_totals(contributions, rosters).set_index("player_id")

    assert totals.at["A1", "rounds_played"] == 2
    assert totals.at["A1", "rounds_with_event"] == 1
    assert totals.at["A1", "wpa_per_round"] == pytest.approx(0.2 / 2, abs=TOL)
    assert totals.at["A1", "wpa_std"] == pytest.approx(
        pd.Series([0.2, 0.0]).std(), abs=TOL
    )


def test_a_player_without_any_event_still_appears():
    contributions = two_rounds_one_kill()
    rosters = pd.concat(
        [roster("A1", "D1", "P9", id_round=1), roster("A1", "D1", id_round=2)]
    )

    totals = aggregate_player_totals(contributions, rosters).set_index("player_id")

    assert totals.at["P9", "total_wpa"] == 0.0
    assert totals.at["P9", "rounds_played"] == 1
    assert totals.at["P9", "total_events"] == 0
    assert pd.isna(totals.at["P9", "wpa_per_event"])


def test_a_contribution_outside_the_roster_is_rejected():
    contributions = two_rounds_one_kill()

    with pytest.raises(ValueError, match="roster does not list"):
        aggregate_player_totals(contributions, roster("A1", id_round=1))
