# Decisions

## Known issues (to fix later)

- **`r_sec` includes freeze time** — counted from `round_start`, so it contains the ~15–20 s buy/freeze phase. Consequence: `pre_plant_time_left` is slightly offset. Conscious, non-blocking for the baseline.
- **`id_round` is shifted** — warmup and knife rounds add extra `round_start` events, so numbering starts at 2, not 1. It's metadata, not a model feature → no impact on training.
- **`bounds.append` in parser might be incorect** due to restarted rounds (technical timeout) — *partly mitigated* in Phase 3 by the per-round duration filter (see Decisions), which drops rounds whose span is physically impossible. Root cause (missing/`NaN` `round_end` at stoppages) is not fixed, only its worst artifacts are filtered out.

## Decisions

- **Economy = equipment value of ALIVE players only** — dead players *retain* `current_equip_value` (verified empirically in the data), so summing everyone would overcount. Aggregated per side.
- **`TICKRATE = 64` (constant) + sanity check** — the CS2 engine is fixed at 64 tick regardless of mode. Verified per demo via the bomb timer: `(explode_tick − plant_tick) / 40 ≈ 64`; raises an error if it deviates (fail-loud).
- **Sampling: every second + every event, no duplicate ticks** — per-second gives a regular curve; event ticks capture the exact moment state changes (kills, plant), which matters for attribution (Phase 4). Dedup only removes repeated tick numbers, nothing meaningful.
- **`match_id` grouped by series** — all maps of one series share a `match_id`, because the same 10 players appear across maps. Prevents player-identity leakage in the match-level train/test split.
- **Filter coaches and non-players from alive counts** — `is_coach_team` is NOT a bool: it is `0` (player) / `2` or `3` (coach of that team). Some coaches also appear in `player_death` (they fragged earlier / player-coach), so a real-player filter alone is not enough. Alive masks now require `is_coach_team == 0` **and** `steamid ∈ real_players`, where `real_players = set(user_steamid) ∪ set(attacker_steamid)` from `player_death` (a real player is anyone who killed or died in the match). Belt-and-suspenders: the coach flag removes fragging coaches, the real-player set removes non-fragging observers/stale entities. **dtype trap:** ticks `steamid` is `uint64`, death `*_steamid` is `str` → both cast to `str` before `.isin`, otherwise the filter matches nothing (0v0 everywhere). A fail-loud `raise` guards `players_alive > 10`.
- **Residual leakage: shared rosters across match_id** — the same team can appear in different series (e.g. Vitality in match 1 and match 2), so player identity leaks weakly across groups. Conscious and non-blocking: the model has **no identity features** (only game-state), so it cannot key on "who plays". Could be tightened by unioning any shared-roster matches into one group, but not needed given no identity features.

## Phase 3 decisions (sequential model — data)

- **`id_game` distinguishes games within a series** — a `match_id` (series) contains multiple demo files (different maps, and sometimes `p1`/`p2` splits of one map), and each demo restarts `id_round` from a low number. Grouping rounds by `(match_id, id_round)` therefore **merged unrelated rounds** from different maps into one group (mixed `attackers_won`, reset `r_sec` → interleaved on sort). This silently survived Phase 2 (the snapshot baseline is row-independent with correct per-row labels) but breaks the sequential framing. Fix: added `id_game` (unique per demo/game, assigned from the manifest), so the **unique round key is `(id_game, id_round)`** while the leakage split stays on `match_id`. Game-agnostic on purpose: `id_game` is an abstract game index, **not** a CS2 map name — the same concept maps onto a Valorant series.
- **Drop rounds longer than the physical CS2 maximum** — round-boundary detection mishandles match stoppages (missing/`NaN` `round_end`, tactical timeouts, half/OT transitions), producing rounds with long **dead-time** segments (worst case: one round spanned 664 s of ticks with ~450 s of frozen 5v5). Filter is **per-round**, in the `bounds` loop *before* emitting snapshots: drop the whole round if `(end_tick − start_tick) / TICKRATE > ROUND_TIME + BOMB_TIME_SEC + FREEZE_BUFOR` (`115 + 40 + 60 = 215 s`). Key point: the threshold is on **gameplay time, not wall-clock** — a pause inflates ticks (hence `r_sec`) but adds no game state; keeping those snapshots would poison the sequence model's tempo/momentum signal, and truncating (per-snapshot) would leave a mislabeled half-round, so the whole round is dropped. Effect: **879 → 861 rounds** (18 dropped, ~2%), `109 661 → 104 012` snapshots, max round `T` 670 → 223. Residual: 4 rounds at `r_sec` 200–213 still pass (tactical-timeout-in-freeze — dead time sits at the round *start*, less harmful). `FREEZE_BUFOR = 60` is deliberately generous; tighten to ~20–30 to also drop those 4.
- **Dataset rebuilt for Phase 3** — `data/dataset.parquet` now has the `id_game` column and the duration filter applied: **15 `match_id`, 42 `id_game`, 861 rounds, 104 012 snapshots, `attackers_won.mean() ≈ 0.498`.** NB: the Phase 2 results table below was computed on the *pre-rebuild* snapshot set (109 661); the baseline should be re-run on this rebuilt dataset before comparing the sequential model, so Phase 3 comparison is apples-to-apples.

## Phase 2 results (baseline + harness)

Dataset: 15 `match_id`, 109 661 snapshots, `attackers_won.mean() ≈ 0.501`. Split: `GroupKFold` by `match_id` (leave-no-leakage). Metrics pooled out-of-fold.

| model | log_loss | Brier | AUC |
|---|---|---|---|
| baseline (man-advantage lookup) | **0.563** | **0.196** | 0.705 |
| XGBoost (default) | 0.633 | 0.209 | 0.748 |
| XGBoost calibrated (isotonic) | 0.646 | 0.2015 | **0.752** |

**Finding:** the man-advantage baseline still beats XGBoost on Brier / log_loss even at 15 matches; XGBoost only wins on AUC (ranking). Reason: man-advantage is the dominant signal and the empirical lookup is calibrated by construction; snapshot features add ranking power but not calibrated probability quality (default XGBoost slightly overfits out-of-fold). Honest conclusion: snapshot models do not beat the baseline here — the expected gain lies in **temporal dynamics (Phase 3, sequential model)**, not more snapshot features.

## Phase 3 results (sequential model)

**Setup.** Rebuilt dataset (104 012 snapshots, 15 `match_id`, 42 `id_game`, 861 rounds). Model: unidirectional LSTM (`hidden_size=64`, 1 layer) → per-timestep linear head → logits, **many-to-many** (`attackers_won` broadcast over every timestep). Trained with masked `BCEWithLogitsLoss` (padded steps excluded), Adam `lr=1e-3`, 30 epochs. Features **standardized per fold** (`StandardScaler` fit on the train fold only). Evaluation mirrors the baseline exactly: `GroupKFold` by `match_id` (`n_splits=5`), out-of-fold predictions pooled to snapshot level (`sigmoid(logits)` at real timesteps), same `compute_metrics` harness. **Baseline re-run on the same 104k dataset and split** for an apples-to-apples comparison. **Results are seed-fixed** (`set_seed(42)`: `random` + `numpy` + `torch.manual_seed`, covering weight init and DataLoader shuffle) and reproducible; the baseline is deterministic anyway.

| model (104k, GroupKFold n=5, out-of-fold, seed=42) | log_loss | Brier | AUC |
|---|---|---|---|
| **LSTM (sequential)** | **0.507** | **0.173** | **0.813** |
| baseline (man-advantage lookup) | 0.558 | 0.193 | 0.721 |

**Finding — thesis confirmed.** The sequential model beats the baseline on **all three** metrics, and crucially on **calibration** (log_loss, Brier) — exactly where the Phase 2 snapshot XGBoost failed (it won only AUC). Temporal dynamics (momentum, tempo of a round developing) add genuine, *calibrated* predictive value that a single snapshot cannot capture. This is the whole thesis of Phase 3, measured honestly on the same data, split, and harness as the baseline.

**Calibration / temperature scaling.** Post-hoc temperature scaling (single scalar `T`, fit by minimizing BCE on the pooled out-of-fold logits; `T = exp(log_T)` to keep it positive) gave **`T = 1.07`** — the model was only marginally over-confident. AUC unchanged (0.815 before = after; temperature is monotonic → ranking untouched, a sanity check that passed). log_loss 0.5044 → 0.5040, Brier 0.1725 → 0.1724 (negligible). Brier-decomposition **reliability 0.00035 → 0.00021** — already near-perfect *before* scaling (Phase 2 XGBoost reliability was 0.034, ~100× worse). Conclusion: the small LSTM is **well-calibrated out of the box** (unlike the large, over-confident nets in Guo et al. 2017 — ours is too small / too briefly trained to over-fit into over-confidence). Headroom now lives in **resolution** (0.077, discrimination), not calibration.

**Limitations / honesty.**
- **Correlation, not causation** — the win-prob curve reflects the historical correlation of game-state with round outcome. Phase 4 (WPA attribution) reads jumps in this curve as "decision value"; that interpretation is correlational, not a causal claim. State this in the README.
- **Fold variance** — pooled log_loss 0.507 averages uneven folds (folds 1–2 harder, val ≈ 0.53; folds 3–5 easier, val ≈ 0.47). One fold is not a result; the pooled out-of-fold number is the honest figure.
- **Temperature fit on the same OOF pool** it is then reported on — a mild optimism, but 1 parameter over ~100k points cannot overfit; effect negligible.
- **XGBoost not re-run on 104k** — the baseline (the model snapshot approaches previously failed to beat) is the key reference and *was* re-run; a full three-model table on 104k is optional polish, not needed for the headline.