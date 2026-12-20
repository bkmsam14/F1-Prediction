# Code presentation guide — after the midterm (models and strategy simulator)

This guide splits **the work done after the midterm** between the five group members: the modelling notebook `lap_time_models.ipynb`, the shared code in `src/f1_models.py`, and the strategy simulator in `src/strategy.py`. Each part lists the code to open, the story to tell, the lines to point at, the numbers to quote and the professor's likely questions.

Names follow the order on the title slide — swap them freely. Part 1 opens; Part 5 closes.

**Tip:** "code #4" means the 4th code cell of `lap_time_models.ipynb`; "§2.2" is the section heading. Code snippets are shortened to the essential lines (in the notebook every line has its own comment above it).

| # | Part | Presenter | Where the code is | Time |
|---|---|---|---|---|
| 1 | From clean data to 8 models | Meriem Bahri | Setup + Part 1 (codes #1–#3) · `src/f1_models.py` | ~4 min |
| 2 | Validation design and tuning | Mourad Kouchkar | Part 2 (code #4) | ~4 min |
| 3 | Final results on 2025 | Rania Ben Moussa | Part 3 (codes #5–#6) + Part 4 (code #7) | ~4 min |
| 4 | Diagnostics: where and why the models miss | Mohamed Amine Zekri | Part 5 (codes #8–#11) | ~4 min |
| 5 | The strategy simulator | Mohamed Aymen ElHadhri | Part 6 (codes #12–#17) · `src/strategy.py` | ~4 min |

---

## Everyone must know this (the 30-second version)

```
midterm output: 92,474 clean laps 2020-2024 + 21,608 clean laps 2025, target lap_delta, 25 features
   │
   ├─ Part 1  src/f1_models.py builds the features and the 8 models
   ├─ Part 2  tune on 2020-2023 → validate on 2024 (time split, no leakage)
   ├─ Part 3  retrain on 2020-2024 → test ONCE on 2025 → Random Forest best, MAE 0.690 s
   ├─ Part 4  why the models miss: team pace changes, race progress dominates, uncertainty ±1 s
   └─ Part 5  src/strategy.py: predict every lap of every plan → rank ~16,000 pit-stop plans per race
```

**In one sentence:** we predict the time of every lap with machine learning (≈ 0.69 s error per lap), then add up the laps and pit-stop losses of every possible plan to find the fastest one for Ferrari.

| Number | Value |
|---|---|
| Best model | Random Forest, MAE **0.690 s**, 29.6 % better than the baseline (0.980 s) |
| Ranking | RF 0.690 · Ridge 0.710 · NGBoost 0.716 · XGBoost 0.740 · LightGBM 0.743 · KNN 0.758 · CatBoost 0.760 · Baseline 0.980 |
| Biggest error source | Team pace changing between seasons |
| Monza 2025 example | Best plan MEDIUM → SOFT, pit lap 23; Leclerc's real plan +10.2 s in the simulation |

**Handover sentences:**
1 → 2: *"We have eight models. Mourad will show how we chose their settings without cheating."*
2 → 3: *"With the settings fixed, Rania will show how each model did on a season it had never seen."*
3 → 4: *"Knowing who wins is not enough — Amine will show where and why the models make mistakes."*
4 → 5: *"A lap-time prediction alone is not a strategy. Aymen will show how we turn it into a pit-stop plan."*

---

## Part 1 — From clean data to 8 models
**Presenter: Meriem Bahri** · `lap_time_models.ipynb` Setup, Part 1 (codes #1–#3) · [src/f1_models.py](../src/f1_models.py)

### The story to tell
1. **Where the data comes from** (§1.1, code #2): the notebook reads the clean laps saved by the midterm notebook — `clean_laps_2020_2024.csv` (training) and `clean_laps_2025.csv` (test). Target: `lap_delta` (seconds faster/slower than the race's typical lap).
2. **Shared code in `src/`** (Setup, code #1): the feature recipe and the models live in `src/f1_models.py`, so every part of the project builds features the same way. `make_features` turns readable columns into the 25 features:
   ```python
   X["WarmUpLap"] = (d["StintLap"] <= 2).astype(int)            # first flying lap on a new set
   X["RaceProgress"] = d["LapNumber"] / d["TotalLaps"]
   X["Compound_SOFT"] = (d["Compound"] == "SOFT").astype(int)
   X["TyreLife_x_SOFT"] = X["TyreLife"] * X["Compound_SOFT"]
   ```
3. **The 8 models** (§1.2, `build_models`, code #3): from the simplest to the most flexible.

   | Model | Family | In one sentence |
   |---|---|---|
   | Baseline | Look-up table | Average of past laps with the same compound and tyre age (required by F1.pdf) |
   | Ridge regression | Linear | A weighted sum of the features, with a penalty against extreme weights |
   | K-nearest neighbours | Distance | Average of the 50 most similar past laps |
   | Random Forest | Bagged trees | Average of 150 decision trees, each trained on a random part of the data |
   | XGBoost, LightGBM, CatBoost | Gradient boosting | Trees built one after another, each correcting the previous errors |
   | NGBoost | Probabilistic boosting | Predicts a lap time **and** its uncertainty (a range) |

4. **The baseline is our own class** (`HistoricalAverage`): `fit` stores a table of average `lap_delta` per (compound, tyre age); `predict` looks it up (and falls back to the compound's average for unseen tyre ages).
5. **Scaling only where needed** (`scaled`): Ridge, KNN and NGBoost compare feature values directly, so a pipeline standardises them first; trees do not need it.
   ```python
   pre = ColumnTransformer([("scale", StandardScaler(), SCALE_COLS)], remainder="passthrough", ...)
   return Pipeline([("prep", pre), ("model", model)])
   ```

### Numbers to quote
- 92,474 training laps (2020–2024) × 25 features; 21,608 test laps (2025); 0 missing values.

### Likely questions
- **Why put code in `src/` instead of the notebook?** The simulator and any later use must rebuild features exactly as in training; one shared file avoids two versions drifting apart (the saved models also need the baseline class to reload).
- **Why these 8 models?** F1.pdf asks for a baseline, Random Forest and XGBoost; we added one model per major family (linear, distance, other boosting libraries, probabilistic) for a fair comparison.
- **Why no SVM?** A kernel SVM compares every pair of laps — billions of pairs for 92,474 laps — hours of training and no gain on tabular data; a linear SVM ≈ Ridge.
- **Why does scaling matter for KNN but not trees?** KNN measures distances (a feature in hundreds would dominate one in 0–1); a tree only asks "is this value above a threshold?", which scaling does not change.

---

## Part 2 — Validation design and tuning
**Presenter: Mourad Kouchkar** · `lap_time_models.ipynb` Part 2 (§2.1–2.2, code #4)

### The story to tell
1. **Why not a random split** (§2.1): laps of the same race are almost identical. A random split puts laps of the same race in training *and* validation → the score looks better than it really is (**leakage**). F1.pdf also asks to predict a **future** season.
2. **Our time split:**

   | Step | Train on | Evaluate on | Used for |
   |---|---|---|---|
   | Tuning | 2020–2023 | 2024 | choosing each model's settings |
   | Final test | 2020–2024 | **2025** | the reported results (2025 never used for any choice) |
3. **The grids** (§2.2, code #4): each model gets 2–4 settings in `GRIDS` (e.g. tree depth, number of leaves, number of neighbours, Ridge's alpha).
4. **The tuning loop** — point at it:
   ```python
   model = clone(base).set_params(**params)                   # fresh copy with these settings
   model.fit(X_fit, y_fit)                                     # train on 2020-2023
   mae = mean_absolute_error(y_val, model.predict(X_val))      # score on 2024
   ```
   then the best setting (lowest validation MAE) is stored in `BEST_PARAMS`.
5. **What tuning showed: simpler wins.** Shallow trees, few leaves, many neighbours. More flexible settings memorise details of past seasons that do not repeat (**overfitting**).

### Numbers to quote
- Tuning split: 70,976 laps (2020–2023) → 21,498 laps (2024).
- Validation MAE, best vs. most flexible setting:

  | Model | Best setting | Most flexible setting |
  |---|---|---|
  | Random Forest | depth 12: 0.695 s | depth 24: 0.703 s |
  | XGBoost | depth 4: 0.719 s | depth 8: 0.743 s |
  | LightGBM | 15 leaves: 0.713 s | 63 leaves: 0.728 s |
  | CatBoost | depth 4: 0.725 s | depth 8: 0.745 s |
  | NGBoost | depth 3: 0.691 s | depth 5: 0.723 s |
  | KNN | 50 neighbours: 0.769 s | 10 neighbours: 0.825 s |
  | Ridge | 0.709 s for every alpha | |
- Baseline on 2024: 1.019 s.

### Likely questions
- **What is a hyper-parameter?** A setting chosen before training (tree depth, number of neighbours), unlike the parameters the model learns.
- **Why such small grids?** The goal is a fair comparison, not squeezing out hundredths of a second; bigger grids would also risk overfitting the 2024 season.
- **Why doesn't Ridge's alpha matter?** With 70,000 laps and 25 features a linear model is far from overfitting, so the penalty barely changes it.
- **Why not cross-validation?** The honest question is "does it predict a *future* season?"; random folds would leak laps of the same race. Our validation season (2024) plays the role of one time-ordered fold.
- **For KNN, why are more neighbours better?** Averaging more similar laps smooths out the noise of single laps.

---

## Part 3 — Final results on 2025
**Presenter: Rania Ben Moussa** · `lap_time_models.ipynb` Part 3 (codes #5–#6) and Part 4 (code #7)

### The story to tell
1. **Final training** (§3, code #5): each model is retrained on **2020–2024** with its best settings, then tested **once** on 2025.
2. **The metrics** (from F1.pdf):
   - **MAE** — average error in seconds (*our ranking metric*).
   - **RMSE** — like MAE but big misses count more.
   - **R²** — share of the lap-to-lap variation explained (1 = perfect, 0 = predicting the average).
   - The same metrics on **Ferrari's laps only** (the case study).
3. **The leaderboard** (code #5 table, code #6 bar chart): models sorted by MAE, with the gain over the baseline.
4. **Does older data help?** (Part 4, code #7, asked by F1.pdf): every model retrained on **2022–2024 only** (the current car generation) and compared on 2025.

### Numbers to quote
| Rank | Model | MAE (s) | RMSE (s) | R² | Ferrari MAE (s) | Training time |
|---|---|---|---|---|---|---|
| 1 | **Random Forest** | **0.690** | 0.938 | 0.436 | 0.620 | ~3 s |
| 2 | Ridge regression | 0.710 | 0.957 | 0.412 | **0.614** | 0.06 s |
| 3 | NGBoost | 0.716 | 0.959 | 0.410 | 0.618 | ~70 s |
| 4 | XGBoost | 0.740 | 0.985 | 0.377 | 0.626 | ~1.4 s |
| 5 | LightGBM | 0.743 | 0.984 | 0.378 | 0.625 | ~1.3 s |
| 6 | K-nearest neighbours | 0.758 | 1.017 | 0.336 | 0.698 | 0.04 s |
| 7 | CatBoost | 0.760 | 1.007 | 0.348 | 0.641 | ~5.5 s |
| 8 | Baseline | 0.980 | 1.239 | 0.014 | 1.012 | — |
- All models beat the baseline by **22–30 %** → success criteria met (≥ 20 % better, MAE ≤ ~0.8 s).
- Rank 1 to rank 7 differ by only 0.07 s per lap.
- 2022–2024 only: Ridge improves (0.710 → 0.687 s); every tree model gets slightly worse (+0.002 to +0.009 s).

### Likely questions
- **Why is the best model not the most complex one?** On a *new* season, boosting's extra flexibility mostly fits past-season details; a well-regularised forest generalises better.
- **Why is R² only 0.44?** The data has no traffic, fuel load, driver mistakes or set-up information — those explain the rest.
- **Which model would you choose?** Random Forest overall; Ridge if simplicity and speed matter (almost as good, best on Ferrari's laps).
- **Why does Ridge like recent data but trees prefer all seasons?** A linear model benefits from data that looks like 2025 (same car rules); flexible models benefit from 40 % more laps.
- **Is 0.69 s good?** It is 30 % better than the baseline; but strategy differences can be a few seconds over a race, so small gaps between plans should be read with care.

---

## Part 4 — Diagnostics: where and why the models miss
**Presenter: Mohamed Amine Zekri** · `lap_time_models.ipynb` Part 5 (codes #8–#11)

### The story to tell
1. **Predicted vs. actual and errors by team** (§5.1, code #8): the best model's predictions on a sample of 4,000 laps against the diagonal (perfect prediction), and its average error per team.
2. **Why some teams are harder** (code #9): each team's average pace in 2024 vs. 2025 — the models learn a team's pace from past seasons, so a team that changes a lot is predicted with an outdated pace.
3. **Permutation importance** (§5.2, code #10): shuffle one feature at a time and measure how much the error grows:
   ```python
   imp = permutation_importance(FINAL[BEST], X_test.loc[idx], y_test.loc[idx],
                                scoring="neg_mean_absolute_error", n_repeats=5)
   ```
4. **Uncertainty** (§5.3, code #11): NGBoost predicts a normal distribution per lap; we check whether its 80 % range really contains 80 % of the laps:
   ```python
   low, high = mu - 1.2816 * sigma, mu + 1.2816 * sigma    # 80 % of a normal distribution
   coverage = ((y_test >= low) & (y_test <= high)).mean()
   ```

### Numbers to quote
- Error by compound is similar: MEDIUM 0.652 s, SOFT 0.704 s, HARD 0.722 s → no tyre is badly predicted.
- Error by team: Red Bull (0.88 s) and McLaren (0.85 s) are the hardest. Pace change 2024 → 2025 relative to the field: Red Bull **+0.43 s/lap slower**, Ferrari +0.27 s, Mercedes +0.25 s; Williams **0.44 s faster**, Sauber 0.31 s faster.
- Worst races: Australia and Britain (changing weather) and Monaco (traffic).
- Importance: **RaceProgress +0.40 s** of error when shuffled (fuel burn) ≫ team columns (Ferrari 0.05, McLaren 0.05, Mercedes 0.04) ≈ TyreLife 0.04.
- NGBoost: 80 % range contains **74.8 %** of real laps → slightly too narrow; typical width ±0.97 s.

### Likely questions
- **What is the main weakness of the models?** Team pace changes between seasons. Fix: update each team's pace race by race (from recent races or practice sessions).
- **Why is race progress so important?** It stands for fuel burn: cars get ~2 s faster from the start to the end of a race.
- **Why does tyre age matter less than expected?** Its effect is real but small per lap, and partly cancelled by fuel burn (as the midterm showed).
- **What does 74.8 % coverage mean?** The ranges are a bit too confident; one lap prediction carries about ±1 s of uncertainty, so small differences should not be over-interpreted.
- **Why permutation importance and not the trees' built-in importance?** It works for any model and measures the real effect on the error on new data.

---

## Part 5 — The strategy simulator
**Presenter: Mohamed Aymen ElHadhri** · `lap_time_models.ipynb` Part 6 (codes #12–#17) · [src/strategy.py](../src/strategy.py)

### The story to tell
1. **Pit-stop loss of each circuit** (§6.1, code #12): from the *raw* laps (pit laps were removed from the clean data): for each green-flag stop, **in-lap + out-lap − 2 × the race's typical lap**; median per circuit.
2. **The 2025 races** (§6.2, code #13): race length, typical lap, average weather, pit loss and **Ferrari's real stints**.
3. **How long can a stint be?** (§6.3, code #14): the 95th percentile of real stint lengths per compound. F1.pdf asks to stay in the range supported by the data; a 40-lap soft stint would be a guess.
4. **The engine** (`src/strategy.py`):
   - `lap_grid_predictions` — predict **every possible lap situation once** (lap × compound × laps since the stop × stint number), stored in an array `P`.
   - `enumerate_strategies` — cumulative sums give the time of any stint instantly, then every 1-stop and 2-stop plan is tested:
     ```python
     S[s, ci, a, 1:length + 1] = np.cumsum(P[laps, ci, ages, s])       # time of every stint
     t = base + S[1, c1, 1, l1] + S[2, c2, p + 1, l2] + race["pit_loss"] # one-stop plan
     if len({c1, c2, c3}) < 2: continue                                  # rule: two dry compounds
     ```
   - `strategy_time` — replays any plan (e.g. Leclerc's real one) with the same model.
5. **Example** (§6.4, codes #15–#16): Italian Grand Prix 2025, Ferrari, Random Forest. Everything is then saved (§6.5, code #17: models in `models/`, results in `results/`).

### Numbers to quote
- 2,394 green-flag stops measured; median pit loss 23.4 s (Belgium 19.3 s, Monza 25.7 s, Emilia Romagna 31.4 s).
- Stint limits: SOFT 30, MEDIUM 37, HARD 45 laps.
- Monza: **16,168 plans** → best **MEDIUM → SOFT, pit on lap 23** (race time 1:13:32.2); Leclerc's real plan (MEDIUM 33 laps → HARD 20) **+10.2 s** in the simulation.
- 18 of 24 races have a comparable Ferrari plan (the others: rain, retirement or incomplete data).

### Likely questions
- **So Ferrari made a mistake?** No conclusion like that: it is a simulation of clean, dry running with no traffic or Safety Car, using a model with ~0.7 s error per lap. Real teams also react to rivals and Safety Cars (a stop under Safety Car costs much less).
- **Why do one-stop plans usually win?** A stop costs 20–31 s, and the extra pace of fresher tyres rarely pays that back in clean air.
- **How do you respect the rules?** Plans must use at least two different dry compounds; stints stay within the data-supported limits.
- **How can it test 16,000 plans so fast?** Each lap situation is predicted once; a plan is just a sum of stored values (cumulative sums), so there is no model call per plan.
- **What does it assume about the tyres?** Every stint starts on a new set; the first lap after a stop is a warm-up lap.

---

## Questions anyone might get

| Question | Short answer |
|---|---|
| What is overfitting? | The model memorises the training data and predicts new data worse — why the simplest settings won |
| What is data leakage? | Using information you would not have at prediction time; avoided with the time split and features known before each lap |
| Which model would you use? | Random Forest (best overall); Ridge if speed and simplicity matter (almost as good, best on Ferrari) |
| Biggest limitation? | No fuel or traffic data, team pace learned from past seasons, dry green-flag laps only |
| Next improvement? | Update team pace during the season; add driver/circuit features; model Safety Car probability |
| Where are the results stored? | `results/` (leaderboard, predictions, summary.json) and `models/` (.joblib files) |
