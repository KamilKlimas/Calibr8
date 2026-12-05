import sys

import pandas as pd

from winprob.bundle import pseudonymize_players
from winprob.core.attribution import compute_event_wpa
from winprob.games import GAMES
from winprob.report.routing import load_fold_router
from winprob.report.schema import GameName
from winprob.report.serving import compute_serving_stats, score_out_of_fold


def players(events: pd.DataFrame) -> set[str]:
    return set(events["actor_id"].dropna()) | set(events["victim_id"].dropna())


def compare(game: GameName) -> bool:
    defaults = GAMES[game]
    corpus = pd.read_parquet(defaults.snapshots)
    events = pd.read_parquet(defaults.events)
    hidden = pseudonymize_players(events)
    router = load_fold_router(defaults.models, corpus)

    stats_real = compute_serving_stats(corpus, events, router)
    stats_hidden = compute_serving_stats(corpus, hidden, router)
    same_stats = stats_real == stats_hidden

    scored = score_out_of_fold(corpus, router)
    wpa_real = compute_event_wpa(scored, events)
    wpa_hidden = compute_event_wpa(scored, hidden)
    numeric = wpa_real.select_dtypes("number").columns
    same_wpa = wpa_real[numeric].equals(wpa_hidden[numeric])

    ids = players(events)
    leaked = ids & players(hidden)

    print(f"{game}: events={len(events)} players={len(ids)}")
    real, hidden_value = stats_real.threshold.value, stats_hidden.threshold.value
    print(f"  threshold real={real!r} hidden={hidden_value!r}")
    print(f"  serving stats identical: {same_stats}")
    print(f"  event wpa identical ({len(numeric)} numeric columns): {same_wpa}")
    print(f"  real ids left after pseudonymization: {len(leaked)}")
    return same_stats and same_wpa and not leaked


if __name__ == "__main__":
    results = [compare(game) for game in GAMES]
    sys.exit(0 if all(results) else 1)
