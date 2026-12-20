# F1 2026 ML Pipeline

Machine learning models for F1 2026 race analysis, served via a Flask API on Render.

**Live API:** https://f1-2026-ml.onrender.com

---

## Models

### Model 01 — Tire Model: Lap-Time Gap (tire_analysis.py)
Predicts the fuel-corrected lap time delta from the circuit's fastest lap based on tyre life, compound, circuit and stint number.

- **Type:** Gradient-boosted trees (`HistGradientBoostingRegressor`), constrained to be non-decreasing in TyreLife; circuit and compound are categorical
- **Data:** FastF1 lap timing for every completed 2026 race that can be loaded (race and lap counts are printed by the script and recorded in `metrics.txt`)
- **Validation:** whole races are held out (`GroupShuffleSplit` on Race), so the reported MAE is for circuits the model did not train on
- **Features:** TyreLife, CompoundNum, RaceNum, Stint

**Data filtering methodology:**
- `TrackStatus == '1'` — green flag laps only, removes Safety Car and VSC laps
- `TyreLife > 1` — removes cold out laps
- 2 standard deviation filter per race/compound — removes outliers from incidents or mechanical issues
- Finisher filter (`winner_laps - 1`) — excludes DNFs and heavily lapped drivers whose stints don't represent real tyre behaviour
- **Min-sample filter** — drops any (Race, Compound, TyreLife) combination with fewer than 3 data points

**Fuel correction:** Cars get faster as fuel burns off, so without a correction older tyres look faster than newer ones. For each race, an OLS fit of `LapTimeSeconds ~ C(Driver) + C(Compound) + LapNumber + TyreLife` estimates the per-lap fuel effect (negative, a few hundredths of a second per lap), and that effect is removed before the delta to the fastest lap is computed.

**Monotonicity check:** before exporting, the script predicts every valid (race, compound) pair across its tyre-life range and refuses to save a model whose delta falls as the tyre ages.

**Valid combinations and tyre-life limits:** The API rejects race/compound pairs with no training data (`valid_combinations.pkl`) and tyre ages above the 95th percentile seen for that compound at that circuit (`max_tyre_life.json`, written by `tire_analysis.py`).

**Key insight:** Lap times are normalized as deltas from each circuit's fastest lap rather than raw times, which removes circuit-to-circuit variation.

---

### Model 02 — Podium Prediction (race_model.py)
XGBoost binary classifier predicting whether a driver will finish in the top 3.

- **Type:** XGBoost classification
- **Data:** Jolpica F1 API — every completed round that has prior standings (round 1 is skipped)
- **Features:** `[grid, gap, team_form, champ]` — qualifying position, gap to pole (s), rolling team form, championship position before the race
- **Validation:** chronological — train on the early rounds, test on the last 5. Training rows are weighted towards recent rounds (`0.5 ** ((max_round - round) / 6)`). Holdout metrics and baselines come from `evaluate.py`.

**Team form:** each round, every team's share of the points scored is computed; `team_form` is an exponentially weighted mean of those shares (half-life 3 rounds), shifted by one round. This replaces a static constructor ID, which the model could only treat as an arbitrary number, and lets the model follow teams that improve or decline during the season.

**Data leakage prevention:** team form and championship standings only use rounds completed before the race being predicted.

**Why 2026 only:** The 2026 regulation cycle is a full reset — constructor performance hierarchies from 2023–2025 are irrelevant and would actively mislead the model.

---

## Methodology and limits

**Season-only models.** Both models are trained on 2026 data only. The 2026 regulations reset the competitive order, so earlier seasons would teach the wrong team hierarchy. The cost is a small dataset: one season gives roughly 20 rows per round for the podium model, and one race per circuit for the tire model.

**Chronological holdout for the podium model.** The model is trained on the early rounds and tested on the last 5, so every test prediction is made with information that existed before that race. A random split would let the model learn from later rounds and score itself on earlier ones. Recency weights favour recent rounds in training, because team performance drifts during a season.

**Small holdout.** Five rounds is about a hundred driver-races and only around fifteen podiums. A change of one or two predictions moves precision and recall by several points, so differences between model variants of that size are not meaningful. `evaluate.py` reports the model next to two baselines ("always no podium" and "podium if grid <= 3"); about one driver in seven finishes on the podium, so accuracy is only informative relative to the first baseline.

**Race-grouped holdout for the tire model.** Whole races are held out, so the error measures how the model does on a circuit it has not seen. Each circuit appears once per season, so this is the realistic setting for predicting a future race.

**Tire data is partial.** Since October 2026 the F1 timing data used by FastF1 requires an F1TV login. The current tire model uses the races available in the local cache (the first part of the season); a full-season retrain is pending. `metrics.txt` records how many races and laps each run used.

**Tire model behaviour.** Lap times are fuel-corrected with a per-race linear estimate, which does not capture traffic at the start of a race, so early-stint deltas can read high. The model is constrained so a tyre never gets faster with age. The tyre-life limit is set per circuit and compound, so the API does not extrapolate beyond the tyre ages observed at that circuit.

**Driver pace dominates the target.** About 63% of the variance in the lap-time gap is pace differences between drivers in the same race, which the features (tyre age, compound, circuit, stint) do not describe. A driver-baseline target was tested: removing each driver's pace in the per-race fuel regression and measuring laps against a fresh tyre of the same compound. On the 9 available races it predicted negative values for several circuit/compound pairs, because the fresh-tyre laps came from a different phase of the race than most laps on that compound, where fuel and track-evolution estimates were least reliable. It was not shipped. A full-season retrain, with steadier per-race estimates, could revisit it.

**Team form and the 2027 season.** `team_form` is built from points scored earlier in the same season, so it starts at 0 for every team in round 1 and needs a few rounds to become informative (half-life 3 rounds). For 2027, the options are to carry 2026's final form in as a prior, shrinking it towards equal shares as 2027 rounds arrive, or to start from zero. A 2026 prior will be misleading for any team that changes substantially over the winter, and team names or IDs that change between seasons have to be mapped by hand. The model itself is trained on 2026 only, so it should be retrained once enough 2027 rounds exist.

---

## API

The Flask API (`app.py`) is deployed on Render.

```
GET /predict?driver=RUS&grid=1&gap=0.0&constructor=Mercedes&champ=3
```

`constructor` accepts the Jolpica name (`Mercedes`, `Haas F1 Team`) or id (`haas`). The server computes that team's current form from Jolpica (cached for 10 minutes); an unknown constructor returns 400. The response has `driver`, `constructor`, `team_form`, `podium` (0/1) and `probability`.

---

## Tech Stack

- Python 3.13
- FastF1 — lap telemetry and session data
- pandas — data processing and merging
- scikit-learn — gradient-boosted tire model, validation splits
- statsmodels — per-race fuel-effect regression (training only)
- XGBoost — podium classification
- Flask + flask-cors — REST API
- joblib — model serialization
- Render — API hosting

---

## Project Structure

```
tire_analysis.py     # Model 01 — tire model (lap-time gap to fastest lap)
race_model.py        # Model 02 — podium prediction
team_form.py         # Rolling team-form feature (shared by training and API)
jolpica.py           # Jolpica API client (timeouts, pagination limit, rate-limit retry)
evaluate.py          # Holdout metrics and baselines -> metrics.txt, metrics.json
test_app.py          # API tests (Jolpica and Gemini faked)
test_features.py     # Team form, chronological split, Jolpica client
app.py               # Flask API
requirements.txt
```

---

*2026 season data only. Tire model auto-loads completed races; race model round range is updated per race.*