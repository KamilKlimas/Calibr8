# Decisions

This log keeps what the code cannot show: the results of the model, the statistics behind them, and the findings that changed how the problem was approached. Engineering choices (API, jobs, frontend, tooling) are not recorded here.

Every measurement names its date and dataset. Two CS2 datasets appear below and they are not comparable:

- **pre-rebuild** (before 2026-09-09): 15 matches, 826–861 rounds, ~100 000 snapshots, round clock measured from `round_start`;
- **current** (from 2026-09-09): 38 matches / 104 maps / 2 187 rounds / 208 501 snapshots, round clock measured from `round_freeze_end`.

Valorant has one dataset throughout: 186 ranked matches / 4 000 rounds / 243 532 snapshots (EU, Competitive Standard).

Superseded claims are struck through or marked, not deleted.

---

## 1. Snapshot models do not beat the baseline; sequence is where the signal is (2026-08, pre-rebuild)

**Measured** on 15 matches / 109 661 snapshots, `GroupKFold` by match, pooled out of fold:

| model | log_loss | Brier | AUC |
|---|---|---|---|
| baseline (man-advantage lookup) | **0.563** | **0.196** | 0.705 |
| XGBoost (default) | 0.633 | 0.209 | 0.748 |
| XGBoost + isotonic | 0.646 | 0.2015 | **0.752** |

XGBoost wins only on ranking. The lookup is calibrated by construction, and man advantage is the dominant signal, so snapshot features add ranking power without adding calibrated probability. **This redirected the project**: the gain had to come from how a round develops over time, not from more features of one moment.

The unidirectional LSTM confirmed it on the same split and metrics code, beating the baseline on all three metrics, including the two calibration-sensitive ones. Current figures (2026-12-04, current datasets) are in `docs/MODEL_CARD.md`: CS2 log loss 0.4677 vs 0.5223, Valorant 0.4758 vs 0.4954.

---

## 2. Training and selection without a validation set

**Decision (2026-08-24).** The persisted model is the final-epoch model at a fixed 30 epochs, not the best-validation model.

**Reasoning.** The loader that prints "validation loss" during training is built from the **test** fold. Choosing the best epoch by it would select a model on its test performance. Epoch count and learning rate were fixed before any curve was examined, so the reported number is a plain out-of-fold score of a fixed recipe.

**Measured cost** (pre-rebuild, fold 0): validation loss bottoms out around epoch 7–11 (≈0.524) and drifts to ≈0.534 by epoch 29 while train loss falls to 0.481. Mild overfitting, visible and unexploited.

**Rejected.** A third split disjoint by match: at 15 matches a fold has 12 training matches, and two of them for a set that nothing reads would cost ~17% of the training data.

**Condition under which this stops holding.** The moment anything selects on that loss: early stopping, best-epoch checkpointing, a hyperparameter search, or picking a winner between feature ablations. Then a validation set disjoint by match becomes mandatory.

**Correction.** ~~"Results are seed-fixed and reproducible"~~ was false when written for the first sequence results: the seed was set only in a script entry point, not in the code that produced the table. Seeding is now per fold (`seed + fold_idx`), and two runs of one fold are byte-identical in train and validation loss across all epochs. The first published LSTM numbers were a single unseeded draw.

---

## 3. Calibration

### Temperature per fold, cross-fitted (2026-08-24)

**Decision.** One temperature per fold, fitted on the other folds' held-out logits, stored in the artifact and applied at inference. Fold `i` never contributes a label to `T[i]`.

**Reasoning.** Before this, a temperature was fitted once on the pooled out-of-fold logits, printed and discarded, so every curve downstream was uncalibrated while a temperature was quoted as a result. Cross-fitting costs no data (the out-of-fold logits already exist) and adds no assumption beyond the one a global `T` already made.

**Rejected.** A held-out calibration slice inside each training fold: ~20% of training data to fit one scalar.

**Measured** (pre-rebuild, 826 rounds):

| | log_loss | Brier | reliability | resolution |
|---|---|---|---|---|
| before calibration | 0.51277 | 0.175538 | 0.000579 | 0.073860 |
| after | 0.51227 | 0.175392 | 0.000316 | 0.074105 |

**The effect is real and negligible in size, and that is the finding.** Reliability was already 0.33% of the Brier score before calibration. The small LSTM is well calibrated out of the box; the headroom is in **resolution**, i.e. discrimination, not confidence.

Current temperatures (current dataset): **1.04–1.12** for CS2, down from 1.10–1.23 pre-rebuild.

### Registered predictions, and what their failures showed

1. *"Temperatures will land near the earlier 1.07."* **Failed** (mean 1.21). The 1.07 came from an older, unseeded model. A number had been quoted for a model that no longer existed.
2. *"The spread between folds will be tighter than after one epoch."* **Failed** (9% → 16%). After one epoch all folds are uniformly timid; after 30 each overfits its own fold differently. **Calibration heterogeneity between folds grows with training.**
3. *"Calibration moves only reliability; resolution stays."* **Half right.** Resolution moved, in opposite directions in two runs (−0.00065, then +0.00025), together with the decomposition's reconstruction error. **It is a binning artifact of the fixed-bin estimator with no fixed sign**: cooling moves predictions across bin edges. "Temperature moves only reliability" holds for the population decomposition, not for a binned estimate.

### Per-fold temperature moves pooled AUC

Dividing by a positive constant preserves ranking only within a fold. Five different divisors on five disjoint subsets can reorder rows across folds, and pooled AUC is computed on the union (pre-rebuild: 0.807736 → 0.807317). Verified on synthetic data: one shared `T` leaves pooled AUC identical, per-fold `T` moves it, and per-fold AUC is unchanged in both cases. **The invariant to check is per-fold AUC.**

### Cooling does not shrink every Δp by the same factor

With `T > 1` most movements contract (median ~6%, maximum 14%, pre-rebuild), but shrinking a logit pulls a saturated prediction back into the responsive part of the sigmoid, so a move near p = 0 or 1 can come out **larger**. In one worked round the plant went +0.109 → +0.117 while every kill fell. "Calibration scaled WPA down by seven percent" is the wrong mental model.

### Per-fold calibration is worse than pooled, and pooled was the misleading one (2026-10-27, current datasets)

| | reliability per fold | fold 0 (serves uploads) | pooled |
|---|---|---|---|
| CS2 | 0.0004–0.0041 | 0.0014 | 0.00031 |
| Valorant | 0.0005–0.0016 | 0.0005 | 0.00012 |

The per-fold values sit 7–70× above the estimator's sampling floor (~0.00006 at ~40 000 rows), so they are real. Pooling lets errors of different folds cancel inside a bin: in Valorant the mean prediction minus the mean outcome runs from −0.033 to +0.021 across folds. **In CS2 every fold errs the same way: all five under-predict the attackers** (fold 3 by 0.040). Temperature scaling cannot fix that, because it rescales confidence and has no intercept.

**Consequence.** A served report shows the serving fold's own calibration, as `√reliability` in percentage points (the typical gap between a predicted and an observed frequency): 3.8 pp for CS2 fold 0, 2.3 pp for Valorant fold 0, 6.4 pp for the worst CS2 fold.

**Limitation.** Snapshots of one round share a label, so the effective sample is closer to the number of held-out rounds than to the number of snapshots. No confidence interval is given.

### Serving: no average of folds

A corpus game is scored only by the fold that held it out; any other game by fold 0, fixed by rule (the lowest index), not by metrics. **Rejected:** the average of five folds, because a linear pool of calibrated forecasts that disagree is under-confident and not calibrated (Ranjan & Gneiting 2010); one model refitted on the whole corpus, because no held-out data would be left to fit or verify its temperature. An uploaded corpus demo is recognised by its sha256 and routed out of fold, otherwise fold 0 would score it in-sample. Measured 2026-10-22: 38 CS2 and 186 Valorant corpus matches, zero routed to a fold that trained on them.

---

## 4. Findings in the CS2 data that changed the model's inputs

### The round clock ran out early (fixed 2026-09-09)

`r_sec` was measured from `round_start`, so it contained the ~20 s buy phase, and `pre_plant_time_left = max(0, 115 − r_sec)` hit zero about twenty seconds before the real clock did. **Measured:** 5 629 snapshots (5.61%) with an expired clock and no plant before the fix, **0** after. Every CS2 model before that date learned from a clock that expired while the round was still being played.

| | pre-rebuild | current | Valorant |
|---|---|---|---|
| max `r_sec` in rounds without a plant | 199 | **114** (round is 115 s) | 100 (round is 100 s) |
| share of 5v5 snapshots | 51.5% | 38.1% | 21.2% |
| median time to the first kill | 54.1 s | 29.5 s | 9.9 s |

**One cause explained every data-quality filter.** After moving the origin to `round_freeze_end`, all CS2 rejection causes return zero (were 18 overlong rounds and 7 rounds with a rising alive count). Those artifacts lived inside the freeze phase: a technical pause stretches the buy phase, and a reconnect happens before the round starts. Measured on two such rounds from raw ticks: the 9 → 10 rise sits at t+29–30 s on the old axis, inside a 45–57 s freeze gap, and disappears on the new one. The broken rounds came from the long tail of the freeze gap (50–109 s), not from an ordinary buy phase. The cause was removed at the source instead of being tolerated by a threshold.

**Temperatures fell** from 1.10–1.23 to 1.04–1.12 after the rebuild, which is what removing 5 629 rows with a false "clock expired" signal predicts. The rebuild also grew the corpus from 15 to 38 matches, so the effect of the clock fix alone was not isolated.

A saved artifact records feature names, not definitions, so a pre-rebuild model loads against the new dataset without error and outputs nonsense. The old artifacts are archived and never mixed.

### Rounds that do not count were teaching overconfidence (2026-08-25, pre-rebuild)

12 rounds played before the official match start (warmup, restarts) survived every quality filter. They carried ordinary buys and real kills, so symptom-based detection (zero equipment, knife round) found **nothing**; the demo states the match start directly (the last `round_announce_match_start`). The canonical rule became game-neutral: **the dataset contains only rounds that count toward the match score.**

After removing them (28 rounds in all, together with one half-map demo without a start marker), with no other change:

| | before | after |
|---|---|---|
| mean temperature | 1.213 | 1.149 |
| spread of temperatures between folds | 16.5% | 10.6% |
| reliability before calibration | 0.001029 | 0.000579 |
| attacker kills raising P(attackers win) | 98.6% | 99.2% |
| defender kills lowering it | 99.3% | 99.7% |

**A measurable part of the model's overconfidence was taught by rounds without stakes.** The baseline (a deterministic lookup) got slightly worse at the same time, so the dataset became marginally harder; the LSTM's margin over the baseline did not move.

### Smaller findings that changed the data definition

- **Dead players keep their `current_equip_value`**, so economy is the equipment of **alive** players only; summing everyone overcounts.
- **One unique round key needed two ids.** A series holds several maps, each restarting the round counter, so `(match, round)` merged unrelated rounds from different maps. Phase 2 survived it because a snapshot baseline is row-independent; a sequence model is not. Rounds are keyed by `(id_game, id_round)`, while the leakage split stays on `id_match`.
- **An undesigned feature entered the model for three days.** The step index slipped into `FEATURE_COLUMNS` in a commit about the adapter; caught by reading a batch shape (9 inputs instead of 8) before any reported run. Not leakage, but since steps are "every second plus every event", `r_step_idx − r_sec` counts the events so far, which could have propped up the thesis that temporal dynamics carry the value. Measure it as a deliberate ablation or not at all.
- **Causality is tested with a positive control.** The test checks that outputs at steps ≤ t do not change when steps > t are altered, **and** that outputs after t do change. A deliberately non-causal model (per-step output = mean over the sequence) fails it. An earlier "control" with `bidirectional=True` proved nothing: it crashed on a shape mismatch, so the assertions never ran.
- **A fail-loud guard never run on full data was false.** "Zero alive players inside a round is impossible" fired in all 42 demos: the bomb kills the last attacker exactly on the round's end tick. The guard now covers only zero survivors strictly before the end. This is where the rule "measure before filtering" came from.

---

## 5. Valorant: findings that broke CS2 assumptions

All measured 2026-08-26 to 2026-09-06 on the Valorant corpus (186 matches, 4 019 rounds before the one rejection cause below).

### Resurrection

A dead player can return mid-round (Clove herself, Sage an ally). **499 rounds (12.4%)** contain at least one; 530 resurrections. The revived agent is Clove in 98% of cases, and the rest look like Sage revives of anyone, an independent confirmation from a field unrelated to the death log.

- **"The alive count never rises" is false in Valorant.** In CS2 it was a data-quality test; ported as a filter it would delete 188 rounds (4.7%) of valid data.
- **Dropping these rounds would be selection bias on the label**: teams resurrect when behind, and the mechanic correlates with agent composition. They are kept.
- **"Team wiped implies round over" is false**, so round end for eliminations is the *last* transition to zero. Measured against a naive round end, 288 rounds seemed to have kills after the round; against the correct rule, **16**. 272 of the 288 "post-round kills" were resurrections.
- **The moment of resurrection is not observable.** The alive count rises at the revived player's next appearance in the kill log (upper edge of the window). The lower edge would erase a real man advantage. A first version argued for the lower edge using a CS2 invariant ("zero alive mid-round is impossible") that Valorant breaks; struck as invalid.
- **The model sees about 38% of resurrections.** The alive count rises in only 188 of the 499 rounds: when a revive is evidenced only by a second death, both changes land on one timestamp and the sampler never shows the player back. This caps what any model on these features can learn about the mechanic.
- A kill credited to an already-dead player (Raze grenade, Sova bolt) is not evidence of a revive; only `weapon.type == "Weapon"` is.

### The same feature means different things

- **`eq_value`** is the value bought at round start in Valorant and the value currently held in CS2. Pickups are invisible: 15.6% of player-rounds with a kill used a weapon other than the one bought.
- **Time features are in absolute seconds.** 30 s left is 26% of a CS2 round and 30% of a Valorant round. Relative features would turn this concept shift back into covariate shift.
- **Self-inflicted deaths.** Valorant credits every spike death to the victim (50 of 50) and has no actor-less death (0 of 29 900 kills); CS2 credits bomb deaths to the planter. Self-kills are ordinary kills with `actor == victim`, so the ledger charges the victim's own side.
- **Constants were bracketed from data, not assumed.** Spike timer 45 000 ms: the latest defuse is 44 854 ms after the plant, and kills just after plant + 45 s are the explosion. Round length 100 s: the maximum `r_sec` without a plant is exactly 100, reached by exactly the 19 rounds defenders won on time.

### Data source as a confounder

Riot's development and personal keys give no access to Valorant endpoints (a production key needs a weeks-long review), so the data comes from the unofficial HenrikDev API. Pro-level data there has no intra-round timeline (no kill times), so it cannot produce a curve. The Valorant corpus is **ranked**, the CS2 corpus is **professional**. Every cross-game gap mixes the game with the skill level.

---

## 6. Transfer between games

### Composition, not game, drove the first comparison

Before anyone dies, man advantage carries no signal and the baseline returns ≈ 0.5 (log loss within 0.001 of ln 2 in both games). Pre-rebuild, half of CS2 snapshots sat at 5v5 against a fifth of Valorant's, so full-dataset metrics made Valorant look far easier; restricted to informative snapshots the order **inverted**. **Rule since 2026-09-07: every cross-game metric is reported twice, on the full dataset and excluding 5v5, and labelled.**

### Zero-shot transfer is within noise of training in-domain (2026-09-09, current datasets)

Excluding 5v5:

| | log_loss | Brier | AUC |
|---|---|---|---|
| Valorant in-domain LSTM | **0.4255** | **0.1390** | **0.8835** |
| zero-shot CS2 → Valorant (mean of 5 folds) | 0.4320 | 0.1407 | 0.8821 |
| Valorant baseline | 0.4419 | 0.1444 | 0.8662 |

A model that never saw Valorant ranks its rounds 0.0014 AUC worse than one trained on Valorant. Fold spread of the transfer log loss shrank from 0.038 (pre-rebuild, wider than the gap measured) to 0.009, because each fold now holds out ~7.6 matches instead of 3.

### The residual is resolution, not calibration (registered prediction, failed)

Prediction: with AUC near 0.88, the remaining loss would be miscalibration that a Valorant temperature recovers. **Wrong.** Pre-rebuild transfer reliability was ~0.001, and a temperature cross-fitted over Valorant matches had median **1.016** (25 fits, 0.92–1.20), improving log loss by 0.0015. The model separates Valorant outcomes as well as eight game-agnostic features allow; rescaling adds no information.

Ordering of temperatures (measured): CS2 in-domain needs the most tempering, Valorant in-domain less, the transferred model least. Untested hypothesis: shifted inputs land nearer the middle of CS2 feature ranges and give less extreme logits.

### How the data budget was handled while it was a confound (pre-rebuild)

With 15 CS2 matches against 186 Valorant ones, domain and data volume were entangled. Matched on rounds (806 vs 826) transfer won by 0.015 log loss; matched on timesteps (98k vs 100k) in-domain won by 0.010. **Correction (same day):** the first write-up reported only the round-matched control and concluded that transfer wins. Choosing one of two equally valid normalisations and reporting only that one is a failure mode, not a rounding detail. After the rebuild the corpora are 208 501 vs 243 532 snapshots (ratio 1.17), and the confound largely dissolves.

Two patterns held at every budget: the transferred model **resolved** better, the in-domain model **calibrated** better (38-match budget: resolution 0.1021 vs 0.0953, reliability 0.0023 vs 0.0004); and before the first kill the transferred model ranked better.

### Learning curve on Valorant (pre-rebuild CS2 comparison; Valorant figures unaffected)

Log loss excluding 5v5, in-domain:

```
  352 rounds   0.4977
  806 rounds   0.4718     −0.026
1 624 rounds   0.4343     −0.037
4 000 rounds   0.4255     −0.009
```

The Valorant curve has flattened: 2.5× more data bought 0.009. CS2 at 826 rounds sat on the steep part, which predicted that more CS2 data would pay more than any modelling change. The corpus then grew to 2 187 rounds together with the clock fix, so that prediction was not tested in isolation.

### What the model finds before anyone dies (current datasets, 5v5 snapshots)

| | log_loss | AUC |
|---|---|---|
| CS2 in-domain | 0.6191 | **0.685** |
| transfer CS2 → Valorant | 0.6649 | 0.635 |
| Valorant in-domain | 0.6628 | 0.625 |
| CS2 baseline | 0.6932 | 0.480 |

The baseline is a coin flip there by construction. The LSTM finds signal in economy, clock and plant state alone, which matters on the 38% of CS2 rows that precede first contact.

~~"CS2 is the more predictable game once contact starts"~~ (2026-09-09). CS2 does score better excluding 5v5 (0.3743 vs 0.4255), but the corpora differ in skill level (professional vs ranked), so the gap cannot be attributed to the game. Struck 2026-12-04, see the model card.

### What the numbers mean in plain terms (Valorant, out of fold)

Every one of ten probability buckets lands inside its own range (e.g. "0–10%" → 3.6% observed, "90–100%" → 96.2%), on 17 000–35 000 snapshots each. When the model commits (> 80% or < 20%) it is right 92.4% of the time, and it commits on about 40% of the round. Overall accuracy (74.8%) is the wrong headline: a round is genuinely undecided for much of its length, and hedging there is correct.

---

## 7. Attribution (WPA)

### Method

- **A snapshot timestamped at an event describes the state after it** (verified on kills: the victim reads alive at tick −1, dead at the event tick). An event's Δp is that snapshot minus the previous one. Steps are every second **plus** every event, because kills ~0.5 s apart exist and a one-second grid alone would have no "before" for the second.
- **`delta_p` and `wpa` are different columns.** `delta_p` is always defined, in the attackers' frame, and builds the round balance. `wpa` exists only where an event has an actor and carries the actor's side.
- **Concurrent events split Δp evenly**, because it is the only rule that keeps the round balance exact. 0.73% of events share a step.
- **The explosion has no actor; the plant and the defuse keep theirs.** Not because a plant helps the whole team (that argument would forbid crediting kills too), but because the explosion is terminal and the planter was already credited at the plant, when the curve actually moved. **Bias to state:** whoever performs the last action of a round collects the residual probability, so totals favour players who close rounds.
- **The victim's contribution is −|Δp|**, derived from the sign of Δp in the attackers' frame. Known error ~1.4% where something other than the death dominated the step.
- **A teamkill penalises only the killer**, so the ledger is zero-sum only for kills with positive actor WPA.
- **Highlights are one list of events, not "best" and "worst" lists of players**: the best play and the worst moment of a round are almost always the same event seen from two sides.

### Correctness check

**Round balance:** Σ Δp(events) + drift = p_last − p_first per round. Not a tautology, because the event side comes from a merged table divided by concurrency while drift comes from consecutive curve differences. Measured: max |residual| = **0.0 exactly** over all rounds (pre-rebuild, 826 rounds), and the actor–victim pairs cancel to 0.0.

### Results (pre-rebuild, 826 rounds, calibrated)

- **Events occupy ~6% of steps but carry ~48% of the curve's absolute movement**: a step with an event moves the curve about **14×** more than a quiet one (0.087 vs 0.0062). The other half is drift.
- **Drift is not only the clock.** In a reviewed round (Falcons vs Vitality, Anubis) the decisive mistake was a rotation after a double kill. Nobody died and nothing was planted, so it appears nowhere in the ledger; the sag landed in drift.
- **Sign agrees with intuition with no rule saying "a kill helps"**: 99.2% of attacker kills raise P(attackers win), 99.7% of defender kills lower it.
- **A typical kill is worth ~9 pp** (median actor WPA +0.089; quartiles 0.028 / 0.131).
- **Worked round:** a defender's clutch retake accumulates +0.626 and emerges from the curve, not from a rule. The defuse that ends it scores −0.001, because every attacker was already dead and the curve sat at zero; a stat sheet would score it like a defuse under fire. The planter nets −0.126 (+0.110 for the plant, −0.236 for dying moments later), a signal actor-only attribution could not produce.

### Highlight threshold (2026-10-22, current datasets)

The threshold is the 95th percentile of |Δp| at steps with no event, pooled over the out-of-fold curves of each game's corpus: **CS2 0.0147, Valorant 0.0155**. Per-fold p95 ranges 0.0140–0.0157 (CS2) and 0.0145–0.0168 (Valorant); fold 0 sits within ±6% of the pooled value, so the pooled threshold fits the fold that scores uploads.

**It is a significance threshold, not a noise floor.** Quiet steps move for model noise and for real time decay (`r_sec` is a feature), so the p95 bounds both. The pre-rebuild value (0.0323) is not comparable; why the threshold halved was not checked.

**Rejected:** a threshold from the uploaded game itself. Reports could not be compared, one game has only 1 500–2 300 quiet steps, and a chaotic game would raise its own bar.

### Sanity floor from data (2026-10-27, current datasets)

The last point of the curve sits on the winner's side in 98.6% of CS2 and 99.2% of Valorant rounds, and no game falls below 87%. A report below 80% is refused: far above the ~2% a flipped attacker frame would produce. The rounds that end on the wrong side are mostly defused bombs: there is no "defused" feature, so after a defuse the model still sees a live bomb.

### Published corpora carry pseudonymous player ids (2026-12-05, current datasets)

**Decision.** The corpora published in the release bundle replace `actor_id` and `victim_id` with stable pseudonyms (`player_017`), numbered in sorted order of the real ids, one mapping for both columns. Rosters are not published.

**Reasoning.** Attribution and the serving statistics use a player id only to tell whether two events share a player. Any one-to-one renaming preserves that, so every number should stay bit-identical. That is an argument, so it was measured before relying on it.

**Measured** (2026-12-05, current datasets, `tests/probes/probe_bundle_pseudonyms.py`): with real and with pseudonymous ids, the highlight threshold, the per-fold calibration and all 10 numeric columns of the event WPA table are identical, in CS2 (16 283 events, 246 players) and in Valorant (32 463 events, 984 players). No real id is left after renaming.

**Rejected:**
- hashing the real ids: Steam ids and Riot ids are public and few enough to hash them all, so a hash can be reversed with a lookup table;
- dropping the id columns: attribution would lose which events share a player and the numbers would change.

**Limitations.** Pseudonyms are stable within one bundle, so the events of one anonymous player can still be grouped. Professional CS2 players stay recognisable by name in the CS2 showcase report, by decision: their names are public. The artifact id changes with the published events file, so a report scored by the maintainer's local, non-pseudonymous corpus carries another artifact id than one scored from the bundle (an untested assumption that nothing else depends on it beyond the "model changed" notice in the history view).

### Team frames

Brier and log loss are invariant under p → 1 − p, y → 1 − y, so a fold's calibration describes either team's frame exactly. This is algebra, not an assumption.

---

## 8. Player aggregation, and why it is not a ranking

- **Raw summed WPA does not grow with playtime; its spread does.** WPA is close to zero-sum, so a player's sum over n rounds is a random walk: the mean stays, the spread grows. Measured (pre-rebuild): correlation of `total_wpa` with rounds played 0.098, of `|total_wpa|` 0.266. Exposure pushes high-round players toward both ends.
- **The choice of measure decides the order, not the set.** Total, per round and per event pick almost the same top five in three different orders.
- **Per-round variability is the same for everyone in the top five** (std 0.137–0.167): the noise comes from the round, not from the player.
- **At this scale the order is not resolvable.** Current datasets (2026-10-27): #1 and #5 by per-round WPA are 0.34 (CS2) and 0.37 (Valorant) standard errors apart. "These players contribute above average" is supported; "this one is better than that one" is not. Separating them at two standard errors needs roughly four times more rounds per player.
- **The denominator was biased, and the bias ran the predicted way** (fixed 2026-10-27). Counting only rounds where a player left an event dropped rounds survived without a frag. Measured: 11.5% of played CS2 rounds (6.5% Valorant) carry no event for the player; the old per-round value was inflated ~12% for the typical player and up to ~40% for the most passive. Ranks among players with ≥ 50 rounds moved by a median of 1 and at most 4–5; the player entering the top five was among the most active, the one leaving among the most passive.
- **Open:** with the new denominator, `total_wpa` correlates with rounds played at 0.25 (CS2) and 0.52 (Valorant). Plausibly selection (stronger teams play more maps); not checked.

---

## 9. Limits of interpretation

These are limits of the approach, not bugs.

- **WPA measures association, not causation.** "+18% for this entry" means the game moved into a state where attackers historically won 18 pp more often, not that the entry caused it.
- **Attribution sees only the eight features**: alive counts, equipment value, the two clocks, the objective flag, `r_sec`. Not HP, positions, utility, weapons or identity. Killing a star with an AWP and killing someone with a pistol in a corner score the same.
- **Only decisions that leave an event are attributable.** Rotations, positioning and time management land in drift.
- **Δp depends on history, not only on state.** The model is recurrent, so the same kill in an apparently identical state can score differently in two rounds.
- **Averages measure situations as well as players.** A player in a 5v0 cannot gain much; one in a 1v3 swings hard both ways. Conditioning on game state is not implemented.
- **Player order is not a claim this data supports** (section 8).
- **The victim's side is inferred** from the sign of Δp (~1.4% error). The per-round roster now stores each player's side, which is what an exact fix needs.
