# Decisions

## Known issues (to fix later)

- **`r_sec` includes freeze time** — counted from `round_start`, so it contains the ~15–20 s buy/freeze phase. Consequence: `pre_plant_time_left` is slightly offset. Conscious, non-blocking for the baseline.
- **`id_round` is shifted** — warmup and knife rounds add extra `round_start` events, so numbering starts at 2, not 1. It's metadata, not a model feature → no impact on training.
- **`bounds.append` in parser might be incorect** due to restarted rounds (technical timeout) 

## Decisions

- **Economy = equipment value of ALIVE players only** — dead players *retain* `current_equip_value` (verified empirically in the data), so summing everyone would overcount. Aggregated per side.
- **`TICKRATE = 64` (constant) + sanity check** — the CS2 engine is fixed at 64 tick regardless of mode. Verified per demo via the bomb timer: `(explode_tick − plant_tick) / 40 ≈ 64`; raises an error if it deviates (fail-loud).
- **Sampling: every second + every event, no duplicate ticks** — per-second gives a regular curve; event ticks capture the exact moment state changes (kills, plant), which matters for attribution (Phase 4). Dedup only removes repeated tick numbers, nothing meaningful.
- **`match_id` grouped by series** — all maps of one series share a `match_id`, because the same 10 players appear across maps. Prevents player-identity leakage in the match-level train/test split.