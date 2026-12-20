import numpy as np
import plotly.graph_objects as go
import streamlit as st

import data
import ui

REFS = ("Baseline", "Naive")


def render():
    s = data.summary().get("live")
    if not s:
        st.info("Run Part 7 of lap_time_models.ipynb to train the live models.")
        return
    lb = data.live_leaderboard()
    best = s["best_model"]
    target = s["baseline_mae"] / 2

    ui.header("Live model", "Predicting the next lap during the race",
              "The pre-race models only know the tyres, the race, the team and the weather. During a race the pit wall "
              "also knows <b>every lap the driver has already completed</b>. The live models use those earlier laps "
              "(and nothing later) to predict the <b>next</b> lap.")

    k = st.columns(4)
    ui.kpi(k[0], "Best live model", f"{s['best_mae']:.3f} s", f"{best} · MAE on 2025", accent=True)
    ui.kpi(k[1], "Better than the baseline", f"{1 - s['best_mae'] / s['baseline_mae']:.0%}",
           f"baseline {s['baseline_mae']:.3f} s on the same laps · goal ≥ 50 %")
    ui.kpi(k[2], "Better than 'same as last lap'", f"{1 - s['best_mae'] / s['naive_mae']:.0%}",
           f"naive rule {s['naive_mae']:.3f} s")
    ui.kpi(k[3], "2025 laps predicted", f"{s['test_laps']:,}", "every clean lap after the driver's first one")

    st.write("")
    left, right = st.columns([3, 2], gap="large")
    with left:
        d = lb.sort_values("MAE (s)")
        colors = [ui.RED if m == best else (ui.MUTED if m.startswith(REFS) else "#2a78d6") for m in d["model"]]
        fig = go.Figure(go.Bar(
            x=d["MAE (s)"], y=[ui.short(m) for m in d["model"]], orientation="h", marker_color=colors,
            text=[f"{v:.3f}" for v in d["MAE (s)"]], textposition="inside", insidetextanchor="end",
            textfont=dict(color="#FFFFFF"),
            hovertemplate="<b>%{y}</b><br>MAE %{x:.3f} s<extra></extra>"))
        fig.add_vline(x=target, line_color="#E8871E", line_dash="dash", line_width=2)
        fig.add_annotation(x=target, y=1.0, yref="paper", yanchor="bottom", text=f"goal: 50 % better than the baseline ({target:.3f} s)",
                           showarrow=False, xanchor="left", xshift=4, font=dict(size=12, color="#B45F06"))
        fig.update_yaxes(autorange="reversed")
        ui.style(fig, height=400, legend=False, x_title="MAE on 2025 (s) — lower is better")
        fig.update_layout(title="Live models vs. the two references (grey)")
        fig.update_xaxes(range=[0, d["MAE (s)"].max() * 1.05])
        fig.update_layout(margin=dict(t=80))
        ui.show(fig)
    with right:
        st.markdown("**What the live models know before each lap**")
        st.markdown(
            "- the driver's **previous lap** and the average of the **last 3 laps**\n"
            "- the average so far **on this set of tyres** and **in this race**\n"
            "- whether the **whole field** is speeding up (fuel burn, rubber on the track)\n"
            "- the team's and driver's **form in their 5 previous races**\n"
            "- plus the 25 pre-race features (tyres, race progress, team, weather)")
        st.markdown(
            f'<div class="note"><b>Honest reading.</b> Simply saying <i>"the next lap will be as fast as the previous '
            f'one"</i> already gives {s["naive_mae"]:.3f} s. The best live model improves on that rule by '
            f'{1 - s["best_mae"] / s["naive_mae"]:.0%}, and on the F1.pdf baseline by '
            f'{1 - s["best_mae"] / s["baseline_mae"]:.0%}. The target is measured against the driver\'s own average so '
            f'far, so no later lap is ever used.</div>', unsafe_allow_html=True)

    # --- replay one race lap by lap -------------------------------------------------------------------------
    st.subheader("Replay a 2025 race lap by lap")
    lp = data.live_predictions()
    events = lp[["Round", "EventName"]].drop_duplicates().sort_values("Round")
    keys = [f"{r:02d} · {e}" for r, e in zip(events["Round"], events["EventName"])]
    c1, c2, c3 = st.columns([2, 1, 1.6])
    ev = c1.selectbox("Grand Prix (2025)", keys, index=next((i for i, k in enumerate(keys) if "Italian" in k), 0),
                      key="live_race")
    rnd = int(ev.split(" · ")[0])
    race = lp[lp["Round"] == rnd]
    drivers = sorted(race["Driver"].unique(), key=lambda x: (x != "LEC", x != "HAM", x))
    drv = c2.selectbox("Driver", drivers, key="live_driver")
    models = [m for m in lb["model"] if not m.startswith(REFS)]
    model = c3.selectbox("Live model", models, index=models.index(best), key="live_model")

    r = race[race["Driver"] == drv].sort_values("LapNumber")
    pre = data.pre_race_lap_times(rnd, drv)          # best pre-race model, in seconds of lap time
    r = r.merge(pre, on="LapNumber", how="left")
    fig = go.Figure()
    fig.add_scatter(x=r["LapNumber"], y=r["LapTimeSec"], mode="lines+markers", name="real lap time",
                    line=dict(color="#16161D", width=2), marker=dict(size=5))
    fig.add_scatter(x=r["LapNumber"], y=r[model], mode="lines", name=f"live: {ui.short(model)}",
                    line=dict(color=ui.RED, width=2))
    if r["pre_race"].notna().any():
        fig.add_scatter(x=r["LapNumber"], y=r["pre_race"], mode="lines", name=f"pre-race: {data.summary()['best_model']}",
                        line=dict(color="#2a78d6", width=2, dash="dot"))
    lo, hi = np.nanpercentile(r[["LapTimeSec", model]].to_numpy(), [2, 98])
    ui.style(fig, height=400, x_title="lap", y_title="lap time (s)")
    fig.update_yaxes(range=[lo - 0.8, hi + 0.8])
    fig.update_layout(title=f"{drv} · {ev.split(' · ')[1]}: real vs. predicted lap times",
                      legend=dict(orientation="h", y=-0.2, yanchor="top", x=0, xanchor="left"))
    ui.show(fig)
    live_err = (r[model] - r["LapTimeSec"]).abs().mean()
    pre_err = (r["pre_race"] - r["LapTimeSec"]).abs().mean()
    st.caption(f"On this race: live model MAE {live_err:.3f} s · pre-race model MAE {pre_err:.3f} s · "
               f"{len(r)} clean laps. Gaps in the lines are laps that were removed in cleaning (pit stops, Safety Car).")

    with st.expander("Full live leaderboard (2025 test season)"):
        st.dataframe(lb, hide_index=True, use_container_width=True,
                     column_config={c: st.column_config.NumberColumn(format="%.3f")
                                    for c in ["MAE (s)", "RMSE (s)", "Ferrari MAE (s)"]}
                     | {"fit time (s)": st.column_config.NumberColumn("Training (s)", format="%.1f")})
