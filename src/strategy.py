"""Race-strategy simulator (F1.pdf, section 5).

For one race, a trained model predicts the lap_delta of every possible lap situation
(lap number, compound, laps since the pit stop, stint number). A strategy is a list of
stints [(compound, number of laps), ...]; its predicted race time is

    sum of predicted lap times  +  number of stops x pit-stop loss of the circuit

Assumptions (stated in the dashboard): every stint starts on a new set of tyres, the race
is dry and green-flag, and stints are limited to the tyre ages seen in the training data.
"""
from itertools import product

import numpy as np
import pandas as pd

from src.f1_models import COMPOUNDS, make_features

MAX_STINTS = 5          # the grid supports up to 4 stops (enough to replay real strategies)
# default longest stint per compound = 95th percentile of real stint lengths, 2020-2024 (lap_time_models.ipynb)
STINT_LIMITS = {"SOFT": 30, "MEDIUM": 37, "HARD": 45}


def lap_grid_predictions(model, race, team, max_age=60):
    """Predicted lap_delta for every (lap, compound, stint lap, stint) of one race.

    Returns an array P[lap, compound, stint_lap, stint] (1-based indices; index 0 unused).
    """
    n = race["total_laps"]
    rows = [(lap, c, a, s)
            for lap in range(1, n + 1)
            for c in COMPOUNDS
            for a in range(1, min(max_age, lap) + 1)
            for s in range(1, MAX_STINTS + 1)]
    grid = pd.DataFrame(rows, columns=["LapNumber", "Compound", "StintLap", "Stint"])
    grid["TyreLife"] = grid["StintLap"]          # new tyres at the start of every stint
    grid["FreshTyre"] = 1
    grid["TotalLaps"] = n
    grid["Year"] = race["year"]
    grid["Team"] = team
    for col in ["TrackTemp", "AirTemp", "Humidity", "Pressure", "WindSpeed"]:
        grid[col] = race["weather"][col]
    pred = model.predict(make_features(grid))

    P = np.full((n + 1, len(COMPOUNDS), max_age + 1, MAX_STINTS + 1), np.nan)
    ci = grid["Compound"].map({c: i for i, c in enumerate(COMPOUNDS)}).to_numpy()
    P[grid["LapNumber"].to_numpy(), ci, grid["StintLap"].to_numpy(), grid["Stint"].to_numpy()] = pred
    return P


def stint_time(P, start_lap, compound_idx, length, stint):
    """Sum of predicted lap_delta over one stint (laps start_lap .. start_lap + length - 1)."""
    laps = np.arange(start_lap, start_lap + length)
    ages = np.arange(1, length + 1)
    return float(np.nansum(P[laps, compound_idx, ages, stint]))


def strategy_time(P, race, stints):
    """Predicted race time (s) of a strategy [(compound, laps), ...]."""
    lap, delta = 1, 0.0
    for s, (compound, length) in enumerate(stints, start=1):
        delta += stint_time(P, lap, COMPOUNDS.index(compound), length, min(s, MAX_STINTS))
        lap += length
    stops = len(stints) - 1
    return race["race_median"] * race["total_laps"] + delta + stops * race["pit_loss"]


def lap_trace(P, race, stints):
    """Predicted lap time of every lap of a strategy (for plotting)."""
    out, lap = [], 1
    for s, (compound, length) in enumerate(stints, start=1):
        ci = COMPOUNDS.index(compound)
        for a in range(1, length + 1):
            out.append({"Lap": lap, "Compound": compound, "Stint": s,
                        "LapTime": race["race_median"] + P[lap, ci, a, min(s, MAX_STINTS)]})
            lap += 1
    return pd.DataFrame(out)


def enumerate_strategies(P, race, stint_limits=None, min_stint=5, max_stops=2):
    """All 1-stop and 2-stop strategies that use at least two dry compounds, ranked by predicted time.

    stint_limits: longest stint allowed per compound (laps), so the search stays where the data has examples.
    """
    limits = [(stint_limits or STINT_LIMITS)[c] for c in COMPOUNDS]
    max_age = min(max(limits), P.shape[2] - 1)
    n = race["total_laps"]
    # S[s, c, a, L]: predicted sum of a stint number s on compound c starting at lap a with L laps
    S = np.full((max_stops + 2, len(COMPOUNDS), n + 2, max_age + 1), np.nan)
    for s in range(1, max_stops + 2):
        for ci in range(len(COMPOUNDS)):
            for a in range(1, n + 1):
                length = min(max_age, n - a + 1)
                laps = np.arange(a, a + length)          # lap numbers of the stint
                ages = np.arange(1, length + 1)          # laps since the pit stop, step by step with the laps
                S[s, ci, a, 1:length + 1] = np.cumsum(P[laps, ci, ages, s])

    base = race["race_median"] * n
    results = []
    # one stop: stint 1 = laps 1..p, stint 2 = laps p+1..n
    for c1, c2 in product(range(3), repeat=2):
        if c1 == c2:
            continue
        for p in range(min_stint, n - min_stint + 1):
            l1, l2 = p, n - p
            if l1 > limits[c1] or l2 > limits[c2]:
                continue
            t = base + S[1, c1, 1, l1] + S[2, c2, p + 1, l2] + race["pit_loss"]
            results.append((t, 1, f"{COMPOUNDS[c1]} → {COMPOUNDS[c2]}", (p,), ((COMPOUNDS[c1], l1), (COMPOUNDS[c2], l2))))
    # two stops: stints 1..p1, p1+1..p2, p2+1..n
    if max_stops >= 2:
        for c1, c2, c3 in product(range(3), repeat=3):
            if len({c1, c2, c3}) < 2:
                continue
            for p1 in range(min_stint, n - 2 * min_stint + 1):
                for p2 in range(p1 + min_stint, n - min_stint + 1):
                    l1, l2, l3 = p1, p2 - p1, n - p2
                    if l1 > limits[c1] or l2 > limits[c2] or l3 > limits[c3]:
                        continue
                    t = (base + S[1, c1, 1, l1] + S[2, c2, p1 + 1, l2] + S[3, c3, p2 + 1, l3]
                         + 2 * race["pit_loss"])
                    results.append((t, 2, f"{COMPOUNDS[c1]} → {COMPOUNDS[c2]} → {COMPOUNDS[c3]}", (p1, p2),
                                    ((COMPOUNDS[c1], l1), (COMPOUNDS[c2], l2), (COMPOUNDS[c3], l3))))
    df = pd.DataFrame(results, columns=["RaceTime", "Stops", "Compounds", "PitLaps", "Stints"])
    df = df.dropna(subset=["RaceTime"]).sort_values("RaceTime").reset_index(drop=True)
    df["GapToBest"] = df["RaceTime"] - df["RaceTime"].iloc[0]
    return df
