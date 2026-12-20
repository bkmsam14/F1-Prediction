"""Loads the results of lap_time_models.ipynb (cached, so pages stay fast)."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:                      # make src/ importable (needed to load the models)
    sys.path.insert(0, str(ROOT))

RES_DIR, MODEL_DIR, PROC_DIR = ROOT / "results", ROOT / "models", ROOT / "data" / "processed"


def results_ready():
    return (RES_DIR / "summary.json").exists() and (RES_DIR / "leaderboard.csv").exists()


@st.cache_data
def summary():
    return json.loads((RES_DIR / "summary.json").read_text(encoding="utf-8"))


@st.cache_data
def midterm_results():
    path = PROC_DIR / "key_results.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@st.cache_data
def leaderboard():
    return pd.read_csv(RES_DIR / "leaderboard.csv")


@st.cache_data
def training_period():
    return pd.read_csv(RES_DIR / "training_period.csv")


@st.cache_data
def tuning():
    return pd.read_csv(RES_DIR / "tuning.csv")


@st.cache_data
def feature_importance():
    return pd.read_csv(RES_DIR / "feature_importance.csv", index_col=0)["importance"]


@st.cache_data
def test_predictions():
    return pd.read_csv(RES_DIR / "test_predictions.csv")


@st.cache_resource(show_spinner="Loading the trained models…")
def models():
    files = summary()["model_files"]
    return {name: joblib.load(MODEL_DIR / f) for name, f in files.items()}


@st.cache_data
def live_leaderboard():
    return pd.read_csv(RES_DIR / "live_leaderboard.csv")


@st.cache_data
def live_predictions():
    """2025 laps with every live model's predicted lap time (seconds)."""
    return pd.read_csv(RES_DIR / "live_test_predictions.csv")


@st.cache_data
def pre_race_lap_times(rnd, driver):
    """The best pre-race model's predictions for one driver in one 2025 race, as lap times (race median + delta)."""
    tp = test_predictions()
    best = summary()["best_model"]
    median = next(r["race_median"] for r in summary()["races"] if r["round"] == rnd)
    d = tp[(tp["Round"] == rnd) & (tp["Driver"] == driver)][["LapNumber", best]]
    return d.assign(pre_race=median + d[best])[["LapNumber", "pre_race"]]


def races():
    return {f"{r['round']:02d} · {r['name']}": r for r in summary()["races"]}
