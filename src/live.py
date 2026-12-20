"""Live (in-race) lap-time model: predicts the NEXT lap from the laps already driven in the race.

The pre-race models (f1_models.py) only know the tyres, the race, the team and the weather. During a race the
team also knows every lap the driver has already completed. This module turns those earlier laps into features.

Everything here uses only information available before the lap starts:
- the driver's earlier clean laps of this race (never the current or later laps),
- the field's laps already completed,
- the team's and driver's average pace in their 5 previous races.
The whole-race median (used by lap_delta) is NOT used: the target is measured against the driver's own
average so far, so no information from later laps leaks in.
"""
import pandas as pd

from src.f1_models import FEATURES, SCALE_COLS, make_features

RACE = ["Year", "Round", "Driver"]

# Extra features of the live model (all in seconds, computed from earlier laps only)
LIVE_EXTRA = ["PrevGap", "Last3Gap", "StintGap", "StintLapsSoFar", "LapsSoFar", "LapsSincePrev",
              "FieldTrend", "TeamForm5", "DriverForm5"]
LIVE_FEATURES = FEATURES + LIVE_EXTRA
LIVE_SCALE_COLS = SCALE_COLS + LIVE_EXTRA


def add_live_columns(laps):
    """Add the live features and target to clean laps of several races (all seasons together).

    Needs the clean-lap columns: Year, Round, Driver, Team, LapNumber, Stint, LapTimeSec, lap_delta
    (+ the columns make_features needs). Returns only the laps that have at least one earlier clean lap
    in the same race, with:
      Ref          the driver's average clean lap time so far in this race (s)
      live_target  LapTimeSec - Ref (what the live models predict)
    """
    d = laps.sort_values(RACE + ["LapNumber"]).reset_index(drop=True)
    g = d.groupby(RACE)["LapTimeSec"]

    # the driver's earlier laps in this race (shift(1): the current lap is never included)
    d["Ref"] = g.transform(lambda s: s.shift(1).expanding().mean())
    d["LapsSoFar"] = d.groupby(RACE).cumcount()
    d["PrevGap"] = g.shift(1) - d["Ref"]                                              # last lap vs. average so far
    d["Last3Gap"] = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()) - d["Ref"]
    stint = d.groupby(RACE + ["Stint"])["LapTimeSec"]
    d["StintGap"] = stint.transform(lambda s: s.shift(1).expanding().mean()) - d["Ref"]  # this tyre set so far
    d["StintLapsSoFar"] = d.groupby(RACE + ["Stint"]).cumcount()
    d["LapsSincePrev"] = d["LapNumber"] - d.groupby(RACE)["LapNumber"].shift(1)

    # the field: is the whole field speeding up (fuel burn, rubber on the track)? previous lap vs. earlier laps
    f = (d.groupby(["Year", "Round", "LapNumber"])["LapTimeSec"].mean().rename("fm").reset_index()
         .sort_values(["Year", "Round", "LapNumber"]))
    f["trend"] = f["fm"] - f.groupby(["Year", "Round"])["fm"].transform(lambda s: s.expanding().mean())
    f["FieldTrend"] = f.groupby(["Year", "Round"])["trend"].shift(1)                  # completed laps only
    d = d.merge(f[["Year", "Round", "LapNumber", "FieldTrend"]], on=["Year", "Round", "LapNumber"], how="left")

    # recent form: average lap_delta of the team / driver over their 5 previous races
    for key, name in [("Team", "TeamForm5"), ("Driver", "DriverForm5")]:
        r = (d.groupby(["Year", "Round", key])["lap_delta"].mean().rename("m").reset_index()
             .sort_values(["Year", "Round"]))
        r[name] = r.groupby(key)["m"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
        d = d.merge(r[["Year", "Round", key, name]], on=["Year", "Round", key], how="left")

    d = d[d["LapsSoFar"] >= 1].sort_values(RACE + ["LapNumber"]).reset_index(drop=True)
    d[LIVE_EXTRA] = d[LIVE_EXTRA].fillna(0.0)                                         # e.g. first lap of a stint
    d["live_target"] = d["LapTimeSec"] - d["Ref"]
    return d


def make_live_features(d):
    """The 34 live features: the 25 pre-race features + the 9 features from earlier laps."""
    X = make_features(d)
    for c in LIVE_EXTRA:
        X[c] = d[c].to_numpy(dtype=float)
    return X[LIVE_FEATURES]
