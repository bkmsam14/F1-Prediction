# Formula 1 Lap Times and Tyre Strategy

Project *Predicting F1 Lap Times to Optimize Ferrari's Race Strategy* (`refrences/F1.pdf`), in two phases:

1. **Midterm** (`data_science_midterm.ipynb`): CRISP-DM from business understanding to feature engineering, following the rubric (`refrences/Data_Science_Midterm_Project_Rubric.pdf`). No model is trained there.
2. **Modelling and dashboard** (`lap_time_models.ipynb` + `run_dashboard.bat`): eight machine-learning models compared on the unseen 2025 season, live models that predict the next lap during the race, a pit-stop strategy simulator, and an interactive dashboard.

## Quick start: open the dashboard

Double-click **`run_dashboard.bat`**. Your browser opens the *F1 Strategy Lab* after a few seconds (usually at http://localhost:8501); close the black window to stop it.

| Page | What it shows |
|---|---|
| Overview | The project in one page: data, models, key findings |
| Model leaderboard | All eight models ranked by their error on 2025 (MAE, RMSE, R², Ferrari) |
| Model explorer | One model in detail: predicted vs. actual, errors by tyre, team and Grand Prix |
| Lap-time predictor | Pick a race, team, tyre and lap: every model predicts the lap time |
| Strategy simulator | Ranks thousands of pit-stop plans for a 2025 race and compares them with Ferrari's real plan |
| Live model | Replays a 2025 race lap by lap: the next lap predicted from the laps already driven |
| Method & data | How the results were produced, and their limits |

From a terminal, the same thing is: `.venv\Scripts\python -m streamlit run dashboard\app.py`

## Results (2025 test season)

| Rank | Model | MAE (s) | vs. baseline |
|---|---|---|---|
| 1 | Random Forest | 0.690 | 29.6 % better |
| 2 | Ridge regression | 0.710 | 27.6 % |
| 3 | NGBoost | 0.716 | 26.9 % |
| 4 | XGBoost | 0.740 | 24.5 % |
| 5 | LightGBM | 0.743 | 24.2 % |
| 6 | K-nearest neighbours | 0.758 | 22.7 % |
| 7 | CatBoost | 0.760 | 22.4 % |
| 8 | Baseline (historical average) | 0.980 | — |

**Live models (next lap during the race, Part 7 of the notebook).** They also use the laps the driver has already completed in the race (never later laps), and are tested on the 21,151 2025 laps that have an earlier clean lap in the same race. Their target is the lap time minus the driver's own average so far, so no whole-race information leaks in.

| Rank | Model | MAE (s) | vs. baseline |
|---|---|---|---|
| 1 | Random Forest (live) | 0.358 | **62.8 % better** |
| 2 | NGBoost (live) | 0.360 | 62.6 % |
| 3 | LightGBM (live) | 0.363 | 62.2 % |
| 4 | CatBoost (live) | 0.368 | 61.8 % |
| 5 | XGBoost (live) | 0.370 | 61.5 % |
| 6 | Ridge regression (live) | 0.388 | 59.7 % |
| 7 | K-nearest neighbours (live) | 0.410 | 57.4 % |
| — | Naive rule: next lap = previous lap | 0.411 | 57.2 % |
| — | Baseline (historical average), same laps | 0.962 | — |

## Deliverables

| File | What it is |
|---|---|
| `data_science_midterm.ipynb` | Midterm analysis (data, cleaning, EDA, hypothesis tests, features), saved with outputs |
| `report/F1_Midterm_Report.pdf` | Midterm written report (the `.docx` next to it is the editable source) |
| `presentation/F1_Midterm_Presentation.pptx` | Midterm slides (speaker notes included) |
| `presentation/oral_defense_QA.md` | Likely oral-defense questions with answers |
| `lap_time_models.ipynb` | Modelling phase: tuning, evaluation, diagnostics, strategy simulator data, live model |
| `run_dashboard.bat`, `dashboard/` | The interactive dashboard |
| `presentation/F1_Final_Presentation.pptx` | Final presentation (17 slides, speaker notes) |
| `presentation/final_presentation_speech.md` | The 10-minute video script, split between the 5 speakers |
| `presentation/dashboard_demo.mp4`, `dashboard_demo_short.mp4` | Recorded dashboard demos |

## Folder structure

```
data/raw/            one CSV per race (131 files, 2020-2025), downloaded with FastF1
data/processed/      clean laps (2020-2024 and 2025), feature tables, key_results.json
data/fastf1_cache/   FastF1's own download cache (only needed to re-download; safe to delete)
figures/             every figure produced by the notebooks (used in the report and slides)
models/              the 8 pre-race and 7 live trained models (.joblib), written by lap_time_models.ipynb
results/             leaderboard, predictions, tuning, pit losses, summary.json (read by the dashboard)
src/                 code shared by the notebook and the dashboard (features, models, live features, strategy simulator)
dashboard/           the Streamlit dashboard (app.py, one file per page in views/)
refrences/           project brief, rubric, lab notebooks and the team's slide template (unchanged)
requirements.txt     Python packages
```

## How to run everything from scratch

1. Install **Python 3.10 or newer** (developed with Python 3.12).
2. From the project folder, create a virtual environment and install the packages:
   ```bash
   python -m venv .venv
   ```
   ```bash
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
   On macOS or Linux, use `.venv/bin/python` instead of `.venv\Scripts\python`.
3. Run the two notebooks in order (in Jupyter: **Run → Run All Cells**), or from the command line:
   ```bash
   .venv\Scripts\jupyter nbconvert --to notebook --execute data_science_midterm.ipynb --inplace
   ```
   ```bash
   .venv\Scripts\jupyter nbconvert --to notebook --execute lap_time_models.ipynb --inplace
   ```
   The midterm notebook takes a few minutes and writes `data/processed/` and `figures/`. The modelling notebook takes about 10 minutes and writes `models/` and `results/`. Both read the CSV files in `data/raw/`, so no internet connection or login is needed.
4. Open the dashboard with `run_dashboard.bat`.

## Data source and re-downloading

The data comes from **FastF1** 3.9.0 (https://github.com/theOehrly/Fast-F1), which reads the official Formula 1 timing data. The project uses the main race of every Grand Prix from 2020 to 2025: 2020–2024 for training and exploration, and 2025 as the test season, kept aside.

Since October 2026, Formula 1 requires an **F1 TV Access** account to download timing data. The CSV files are already in `data/raw/`, so you only need this to download the data again:
1. Sign in once (the token lasts about four days):
   ```bash
   .venv\Scripts\python -m fastf1 auth f1tv --authenticate
   ```
2. In the midterm notebook, set `DOWNLOAD = True` in section 2.1. Races that are already saved are skipped. FastF1 allows 500 requests per hour (about 45 races), so a full download takes about three hours.

The timing data belongs to Formula One World Championship Limited and is used here for academic purposes only.
