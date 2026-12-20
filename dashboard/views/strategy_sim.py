import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data
import ui
from src.f1_models import TEAMS
from src.strategy import enumerate_strategies, lap_grid_predictions, lap_trace, strategy_time

GRID_AGE = 60          # also predicts real stints longer than the limits used in the search


@st.cache_data(show_spinner="Predicting every lap of the race…")
def _grid(model_name, race_key, team):
    race = data.races()[race_key]
    return lap_grid_predictions(data.models()[model_name], race, team, max_age=GRID_AGE)


@st.cache_data(show_spinner="Ranking every pit-stop strategy…")
def _ranked(model_name, race_key, team, max_stops):
    race = data.races()[race_key]
    limits = data.summary().get("stint_limits")
    return enumerate_strategies(_grid(model_name, race_key, team), race, stint_limits=limits, max_stops=max_stops)


def _plan_text(stints):
    return " → ".join(f"{c} ({n})" for c, n in stints)


def render():
    lb, races = data.leaderboard(), data.races()
    order = list(lb["model"])

    ui.header("Strategy simulator", "Which pit-stop plan is fastest?",
              "For the chosen race, a model predicts every lap of every 1-stop and 2-stop plan that uses two dry compounds. "
              "Adding the circuit's pit-stop loss gives a predicted race time for each plan, so they can be ranked — and "
              "compared with the plan Ferrari actually used.")

    c1, c2, c3, c4, c5 = st.columns([2.1, 1.3, 1.8, 1.2, 1.2])
    keys = list(races)
    race_key = c1.selectbox("Grand Prix (2025)", keys, index=keys.index(next(k for k in keys if "Italian" in k)))
    team = c2.selectbox("Team", TEAMS, index=TEAMS.index("Ferrari"))
    model = c3.selectbox("Model", [m for m in order if not m.startswith("Baseline")], index=0,
                         format_func=lambda m: f"#{order.index(m) + 1}  {m}")
    max_stops = c4.segmented_control("Stops", [1, 2], default=2, format_func=lambda s: f"up to {s}", key="sim_stops") or 2
    race = races[race_key]

    # Ferrari's real plans (only dry, finished races can be compared); Leclerc first
    real_options = {}
    for drv in sorted(race["ferrari"], key=lambda d: d != "LEC"):
        info = race["ferrari"][drv]
        if info["dry"] and info["laps_completed"] >= race["total_laps"] and sum(n for _, n in info["stints"]) == race["total_laps"]:
            real_options[drv] = [tuple(s) for s in info["stints"]]
    drv = c5.selectbox("Ferrari's real plan", list(real_options) or ["—"], disabled=not real_options,
                       help="Replays the plan a Ferrari driver really used in this race through the same model.")

    P = _grid(model, race_key, team)
    ranked = _ranked(model, race_key, team, max_stops)
    best = ranked.iloc[0]
    best_stints = [tuple(s) for s in best["Stints"]]

    k = st.columns(4)
    ui.kpi(k[0], "Recommended plan", best["Compounds"], "pit on lap " + " & ".join(str(p) for p in best["PitLaps"]),
           accent=True, small=True)
    ui.kpi(k[1], "Predicted race time", ui.race_time(best["RaceTime"]), f"{race['total_laps']} laps · clean, dry running")
    ui.kpi(k[2], "Pit-stop loss used", f"{race['pit_loss']:.1f} s", "median green-flag stop here, 2020–2024")
    if real_options:
        gap = strategy_time(P, race, real_options[drv]) - best["RaceTime"]
        ui.kpi(k[3], f"Ferrari's real plan ({drv})", f"{gap:+.1f} s", _plan_text(real_options[drv]))
    else:
        ui.kpi(k[3], "Ferrari's real plan", "n/a", "wet race, retirement or incomplete data")

    st.write("")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown(f"**Top 10 plans** · {len(ranked):,} plans simulated with {ui.short(model)}")
        top = ranked.head(10).copy()
        top.insert(0, "Rank", range(1, len(top) + 1))
        top["Pit laps"] = top["PitLaps"].apply(lambda p: ", ".join(str(x) for x in p))
        top["Plan (laps per stint)"] = top["Stints"].apply(lambda s: _plan_text(s))
        top["Race time"] = top["RaceTime"].apply(ui.race_time)
        st.dataframe(top[["Rank", "Plan (laps per stint)", "Pit laps", "Race time", "GapToBest"]], hide_index=True,
                     use_container_width=True,
                     column_config={"GapToBest": st.column_config.NumberColumn("Gap to best (s)", format="+%.1f"),
                                    "Rank": st.column_config.NumberColumn(width="small")})
    with right:
        per_plan = ranked.groupby("Compounds", as_index=False).first().sort_values("GapToBest").head(10)
        fig = go.Figure(go.Bar(
            x=per_plan["GapToBest"], y=per_plan["Compounds"], orientation="h",
            marker_color=[ui.RED if i == 0 else "#2a78d6" for i in range(len(per_plan))],
            text=[f"+{v:.1f} s" if v > 0 else "best" for v in per_plan["GapToBest"]], textposition="outside", cliponaxis=False,
            customdata=per_plan["PitLaps"].apply(lambda p: ", ".join(str(x) for x in p)),
            hovertemplate="<b>%{y}</b><br>best pit lap(s): %{customdata}<br>+%{x:.1f} s vs. best<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        ui.style(fig, height=390, legend=False, x_title="seconds slower than the best plan")
        fig.update_xaxes(range=[0, per_plan["GapToBest"].max() * 1.22 + 0.5])
        fig.update_layout(title="Best version of each compound plan")
        ui.show(fig)

    # --- 1-stop curve: race time vs pit lap ------------------------------------------------------------------
    a, b = st.columns(2, gap="large")
    with a:
        one = enumerate_strategies(P, race, stint_limits=data.summary().get("stint_limits"), max_stops=1)
        pairs = one.groupby("Compounds")["RaceTime"].min().sort_values().index[:3]
        fig = go.Figure()
        for color, pair in zip(ui.SERIES, pairs):
            d = one[one["Compounds"] == pair].assign(pit=lambda x: x["PitLaps"].str[0]).sort_values("pit")
            fig.add_scatter(x=d["pit"], y=d["RaceTime"] - ranked["RaceTime"].iloc[0], mode="lines", name=pair,
                            line=dict(color=color, width=2),
                            hovertemplate=pair + "<br>pit on lap %{x}<br>+%{y:.1f} s vs. best plan<extra></extra>")
        ui.style(fig, height=380, x_title="pit-stop lap", y_title="seconds slower than the best plan")
        fig.update_layout(title="One-stop plans: best lap to pit", margin=dict(t=44, b=10),
                          legend=dict(orientation="h", y=-0.22, yanchor="top", x=0, xanchor="left"))
        ui.show(fig)
    with b:
        fig = go.Figure()
        traces = [("Recommended", best_stints, ui.RED)]
        if real_options:
            traces.append((f"{drv} (real plan, simulated)", real_options[drv], "#2a78d6"))
        for name, stints, color in traces:
            tr = lap_trace(P, race, stints)
            fig.add_scatter(x=tr["Lap"], y=tr["LapTime"], mode="lines", name=name, line=dict(color=color, width=2),
                            customdata=tr[["Compound", "Stint"]],
                            hovertemplate=name + "<br>lap %{x}: %{y:.3f} s<br>%{customdata[0]}, stint %{customdata[1]}<extra></extra>")
            for p in tr.loc[tr["Stint"].diff() > 0, "Lap"]:
                fig.add_vline(x=p - 0.5, line_color=color, line_dash="dot", line_width=1)
        ui.style(fig, height=380, x_title="lap", y_title="predicted lap time (s)")
        fig.update_layout(title="Lap by lap: recommended vs. real plan")
        ui.show(fig)
        st.caption("Dotted lines mark the pit stops. The lap after a stop is slower: cold tyres need a lap to warm up.")

    lim = data.summary().get("stint_limits", {"SOFT": 30, "MEDIUM": 37, "HARD": 45})
    st.markdown(
        '<div class="note"><b>Assumptions.</b> Every stint starts on new tyres; the race is dry and run at green-flag pace '
        '(no traffic, Safety Car or weather change); a stint may not be longer than 95 % of the real stints of 2020–2024 '
        f'(SOFT {lim["SOFT"]}, MEDIUM {lim["MEDIUM"]}, HARD {lim["HARD"]} laps); each stop '
        'costs the circuit\'s median green-flag pit loss. Real plans are replayed through the same model, so the gap compares '
        'plans, not the real race result. A real stop under a Safety Car costs much less, which this simulation does not '
        'capture.</div>', unsafe_allow_html=True)
