"""Shared code for the modelling notebook and the dashboard.

- the feature recipe (same features as the midterm notebook, Part 5)
- the historical-average baseline model required by F1.pdf
- the list of models that are compared
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]
TEAMS = ["Alpine", "Aston Martin", "Ferrari", "Haas", "McLaren", "Mercedes", "RB",
         "Red Bull Racing", "Sauber", "Williams"]

# The 25 features of the midterm (same names and order as data/processed/features_*.csv)
FEATURES = ["TyreLife", "WarmUpLap", "Stint", "FreshTyre", "RaceProgress", "TotalLaps", "PostRegs2022",
            "TrackTemp", "AirTemp", "Humidity", "Pressure", "WindSpeed",
            "Compound_MEDIUM", "Compound_SOFT"] + [f"Team_{t}" for t in TEAMS[1:]] + \
           ["TyreLife_x_MEDIUM", "TyreLife_x_SOFT"]

# Continuous columns that are standardised (0/1 columns are left as they are)
SCALE_COLS = ["TyreLife", "Stint", "RaceProgress", "TotalLaps", "TrackTemp", "AirTemp", "Humidity",
              "Pressure", "WindSpeed", "TyreLife_x_MEDIUM", "TyreLife_x_SOFT"]


def make_features(d):
    """Build the 25-feature table from readable columns.

    Needs: TyreLife, StintLap, Stint, FreshTyre, LapNumber, TotalLaps, Year,
           TrackTemp, AirTemp, Humidity, Pressure, WindSpeed, Compound, Team
    """
    X = pd.DataFrame(index=d.index)
    X["TyreLife"] = d["TyreLife"].astype(float)
    X["WarmUpLap"] = (d["StintLap"] <= 2).astype(int)            # first flying lap on a new set
    X["Stint"] = d["Stint"].astype(float)
    X["FreshTyre"] = d["FreshTyre"].astype(int)
    X["RaceProgress"] = d["LapNumber"] / d["TotalLaps"]
    X["TotalLaps"] = d["TotalLaps"].astype(float)
    X["PostRegs2022"] = (d["Year"] >= 2022).astype(int)
    for col in ["TrackTemp", "AirTemp", "Humidity", "Pressure", "WindSpeed"]:
        X[col] = d[col].astype(float)
    X["Compound_MEDIUM"] = (d["Compound"] == "MEDIUM").astype(int)
    X["Compound_SOFT"] = (d["Compound"] == "SOFT").astype(int)
    for t in TEAMS[1:]:                                          # Alpine is the reference team
        X[f"Team_{t}"] = (d["Team"] == t).astype(int)
    X["TyreLife_x_MEDIUM"] = X["TyreLife"] * X["Compound_MEDIUM"]
    X["TyreLife_x_SOFT"] = X["TyreLife"] * X["Compound_SOFT"]
    return X[FEATURES]


class HistoricalAverage(BaseEstimator, RegressorMixin):
    """Baseline from F1.pdf: average lap_delta of past laps with the same compound and tyre age."""

    def __init__(self, max_age=40):
        self.max_age = max_age

    def _keys(self, X):
        compound = np.where(X["Compound_SOFT"] == 1, "SOFT", np.where(X["Compound_MEDIUM"] == 1, "MEDIUM", "HARD"))
        age = np.clip(np.round(X["TyreLife"]).astype(int), 1, self.max_age)
        return pd.Series(compound, index=X.index), pd.Series(age, index=X.index)

    def fit(self, X, y):
        compound, age = self._keys(X)
        frame = pd.DataFrame({"c": compound, "a": age, "y": np.asarray(y)})
        self.table_ = frame.groupby(["c", "a"])["y"].mean()
        self.compound_mean_ = frame.groupby("c")["y"].mean()
        self.global_mean_ = float(frame["y"].mean())
        return self

    def predict(self, X):
        compound, age = self._keys(X)
        keys = pd.MultiIndex.from_arrays([compound, age])
        pred = self.table_.reindex(keys).to_numpy()
        fallback = compound.map(self.compound_mean_).fillna(self.global_mean_).to_numpy()
        return np.where(np.isnan(pred), fallback, pred)


def scaled(model, cols=None):
    """Standardise the continuous columns, then fit the model (needed by Ridge, KNN and NGBoost)."""
    pre = ColumnTransformer([("scale", StandardScaler(), cols or SCALE_COLS)], remainder="passthrough",
                            verbose_feature_names_out=False)
    return Pipeline([("prep", pre), ("model", model)])


def build_models(seed=42, scale_cols=None):
    """The models compared in the modelling notebook (name -> unfitted estimator).

    scale_cols: continuous columns to standardise (default SCALE_COLS; the live models add their own).
    """
    scaled_ = lambda m: scaled(m, scale_cols)                     # noqa: E731
    from xgboost import XGBRegressor
    from lightgbm import LGBMRegressor
    from catboost import CatBoostRegressor
    from ngboost import NGBRegressor

    return {
        "Baseline (historical average)": HistoricalAverage(),
        "Ridge regression": scaled_(Ridge(alpha=1.0)),
        "K-nearest neighbours": scaled_(KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=-1)),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_leaf=10,
                                               max_features=0.6, n_jobs=-1, random_state=seed),
        "XGBoost": XGBRegressor(n_estimators=700, learning_rate=0.05, max_depth=7, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=-1, random_state=seed),
        "LightGBM": LGBMRegressor(n_estimators=900, learning_rate=0.04, num_leaves=63, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1),
        "CatBoost": CatBoostRegressor(iterations=1200, learning_rate=0.08, depth=7, loss_function="RMSE",
                                      random_seed=seed, verbose=0, allow_writing_files=False),
        "NGBoost": scaled_(NGBRegressor(Base=DecisionTreeRegressor(max_depth=5), n_estimators=400,
                                       learning_rate=0.05, minibatch_frac=0.5, random_state=seed, verbose=False)),
    }
