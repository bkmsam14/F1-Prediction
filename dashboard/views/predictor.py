import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import ui
from src.f1_models import COMPOUNDS, TEAMS, make_features

MAX_AGE = 40


def _rows(race, team, compound, stint, start_lap, ages, fresh, weather):
    """One input row per tyre age (lap number moves forward with the tyre age)."""
    laps = start_lap + np.asarray(ages) - 1
    d = pd.DataFrame({"TyreLife": ages, "StintLap": ages, "Stint": stint, "FreshTyre": int(fresh), "LapNumber": laps,
                      "TotalLaps": race["total_laps"], "Year": race["year"], "Compound": compound, "Team": team})
    for k, v in weather.items():
        d[k] = v
    return d


def _ngb_interval(model, X):
    dist = model.named_steps["model"].pred_dist(model.named_steps["prep"].transform(X))
    mu, sd = dist.params["loc"], dist.params["scale"]
    return mu - 1.2816 * sd, mu + 1.2816 * sd


def render():
    models, lb, races = data.models(), data.leaderboard(), data.races()
    order = list(lb["model"])

    ui.header("Lap-time predictor", "What lap time would each model predict?",
              "Choose a 2025 Grand Prix, a team and a tyre situation. Every model predicts the lap time; they are listed "
              "in leaderboard order, so the most accurate model on 2025 comes first.")

    left, right = st.columns([1, 2.1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("**Race and car**")
            race_key = st.selectbox("Grand Prix (2025)", list(races), index=list(races).index(
                next(k for k in races if "Italian" in k)) if any("Italian" in k for k in races) else 0)
            race = races[race_key]
            team = st.selectbox("Team", TEAMS, index=TEAMS.index("Ferrari"))
            st.markdown("**Tyres**")
            compound = st.segmented_control("Compound", COMPOUNDS, default="MEDIUM", key="pred_compound") or "MEDIUM"
            n = race["total_laps"]
            stint = st.slider("Stint number", 1, 4, 2, help="1 = first set of tyres, 2 = after the first pit stop, …")
            start_lap = st.slider("Stint starts on lap", 1, n - 1, min(20, n - 1) if stint > 1 else 1)
            max_age = int(min(MAX_AGE, n - start_lap + 1))
            age = st.slider("Laps on these tyres (tyre age)", 1, max_age, min(10, max_age))
            fresh = st.toggle("New set of tyres", value=True)
            with st.expander("Weather (2025 race averages)"):
                w = race["weather"]
                weather = {
                    "TrackTemp": st.slider("Track temperature (°C)", 10.0, 60.0, round(w["TrackTemp"], 1), 0.5),
                    "AirTemp": st.slider("Air temperature (°C)", 5.0, 40.0, round(w["AirTemp"], 1), 0.5),
                    "Humidity": st.slider("Humidity (%)", 5.0, 95.0, round(w["Humidity"], 1), 1.0),
                    "Pressure": w["Pressure"], "WindSpeed": w["WindSpeed"],
                }

    lap = start_lap + age - 1
    X = make_features(_rows(race, team, compound, stint, start_lap, [age], fresh, weather))
    preds = {m: float(models[m].predict(X)[0]) for m in order}
    lo, hi = _ngb_interval(models["NGBoost"], X)

    with right:
        top3 = [preds[m] for m in order[:3]]
        consensus = race["race_median"] + float(np.median(top3))
        k = st.columns(3)
        ui.kpi(k[0], "Predicted lap time", ui.lap_time(consensus),
               f"median of the top-3 models · lap {lap}/{race['total_laps']}, {compound}, {age} laps old", accent=True)
        ui.kpi(k[1], "Typical lap of this race", ui.lap_time(race["race_median"]), "race median (lap_delta = 0)")
        ui.kpi(k[2], "Likely range (NGBoost)", f"±{(hi[0] - lo[0]) / 2:.2f} s",
               f"80 % range {ui.lap_time(race['race_median'] + lo[0])} – {ui.lap_time(race['race_median'] + hi[0])}")

        st.write("")
        rows = []
        for m in order:
            r = lb.set_index("model").loc[m]
            rows.append({"Rank": int(r["rank"]), "Model": m, "Predicted lap": ui.lap_time(race["race_median"] + preds[m]),
                         "vs. typical lap (s)": preds[m], "Test MAE (s)": r["MAE (s)"]})
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True, use_container_width=True,
                     column_config={
                         "Rank": st.column_config.NumberColumn("Rank", format="%d", width="small", help="Accuracy rank on the 2025 season"),
                         "vs. typical lap (s)": st.column_config.NumberColumn(format="%+.3f"),
                         "Test MAE (s)": st.column_config.NumberColumn("Error on 2025 (MAE, s)", format="%.3f"),
                     })

        # --- lap time over the whole stint --------------------------------------------------------------------
        ages = np.arange(1, max_age + 1)
        Xs = make_features(_rows(race, team, compound, stint, start_lap, ages, fresh, weather))
        shown = st.multiselect("Models on the chart", order, default=order[:3], format_func=ui.short)
        fig = go.Figure()
        if "NGBoost" in shown:
            l, h = _ngb_interval(models["NGBoost"], Xs)
            fig.add_scatter(x=np.r_[ages, ages[::-1]], y=race["race_median"] + np.r_[h, l[::-1]], fill="toself",
                            fillcolor="rgba(98,80,214,0.12)", line=dict(width=0), name="NGBoost 80 % range", hoverinfo="skip")
        for m in shown:
            y = race["race_median"] + models[m].predict(Xs)
            fig.add_scatter(x=ages, y=y, mode="lines", name=ui.short(m), line=dict(color=ui.MODEL_COLORS[m], width=2),
                            hovertemplate=ui.short(m) + "<br>tyre age %{x} laps<br>%{y:.3f} s<extra></extra>")
        fig.add_vline(x=age, line_color=ui.INK_2, line_dash="dot", line_width=1)
        ui.style(fig, height=400, x_title=f"laps on the tyres (stint starts on lap {start_lap})", y_title="predicted lap time (s)")
        fig.update_layout(title=f"How the lap time evolves over this {compound} stint")
        ui.show(fig)
        st.caption("As the tyres age the race also moves on, so the car burns fuel: the curve shows the net effect "
                   "of tyre wear and fuel burn, as in the midterm analysis.")
