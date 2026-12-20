import numpy as np
import plotly.graph_objects as go
import streamlit as st

import data
import ui


def render():
    lb = data.leaderboard()
    pred = data.test_predictions()
    names = list(lb["model"])

    ui.header("Model explorer", "How does one model behave on 2025?",
              "Pick a model to see where it is accurate and where it misses: predicted vs. real lap times, the spread of its "
              "errors, and its error by tyre compound, team and Grand Prix.")

    c_sel, c_cmp = st.columns([2, 2])
    model = c_sel.selectbox("Model", names, index=0, format_func=lambda m: f"#{names.index(m) + 1}  {m}")
    compare = c_cmp.selectbox("Compare with (optional)", ["—"] + [m for m in names if m != model], index=0)

    r = lb.set_index("model").loc[model]
    k = st.columns(5)
    ui.kpi(k[0], "Rank", f"#{int(r['rank'])} of {len(lb)}", "by MAE on 2025", accent=r["rank"] == 1)
    ui.kpi(k[1], "MAE", f"{r['MAE (s)']:.3f} s", "average error per lap")
    ui.kpi(k[2], "RMSE", f"{r['RMSE (s)']:.3f} s", "punishes big misses")
    ui.kpi(k[3], "R²", f"{r['R²']:.3f}", "variation explained")
    ui.kpi(k[4], "Ferrari MAE", f"{r['Ferrari MAE (s)']:.3f} s", "Ferrari's 2025 laps")
    st.write("")

    err = pred[model] - pred["lap_delta"]
    pred = pred.assign(error=err, abs_error=err.abs())
    if compare != "—":
        pred["cmp_abs_error"] = (pred[compare] - pred["lap_delta"]).abs()

    t1, t2, t3, t4, t5 = st.tabs(["Predicted vs. actual", "Error distribution", "By tyre & team", "By Grand Prix", "Feature importance"])

    with t1:
        s = pred.sample(min(3500, len(pred)), random_state=1)
        fig = go.Figure()
        fig.add_scatter(x=s["lap_delta"], y=s[model], mode="markers", name=ui.short(model),
                        marker=dict(size=5, color=ui.MODEL_COLORS.get(model, "#2a78d6"), opacity=0.35),
                        customdata=np.stack([s["EventName"], s["Driver"], s["LapNumber"], s["Compound"]], axis=-1),
                        hovertemplate="%{customdata[0]} · %{customdata[1]} lap %{customdata[2]} (%{customdata[3]})"
                                      "<br>actual %{x:+.2f} s · predicted %{y:+.2f} s<extra></extra>")
        lim = [-4, 6]
        fig.add_scatter(x=lim, y=lim, mode="lines", name="perfect prediction", line=dict(color=ui.INK_2, width=1.5, dash="dash"),
                        hoverinfo="skip")
        ui.style(fig, height=460, x_title="actual lap_delta (s vs. race median)", y_title="predicted lap_delta (s)")
        fig.update_layout(title=f"{ui.short(model)}: predicted vs. actual — random sample of {len(s):,} laps")
        ui.show(fig)
        st.caption("Points on the dashed line are perfect predictions. Points above it: the model expected a slower lap than reality.")

    with t2:
        fig = go.Figure()
        fig.add_histogram(x=pred["error"].clip(-5, 5), nbinsx=80, name=ui.short(model),
                          marker_color=ui.MODEL_COLORS.get(model, "#2a78d6"), opacity=0.9,
                          hovertemplate="error %{x:.2f} s<br>%{y:,} laps<extra></extra>")
        if compare != "—":
            fig.add_histogram(x=(pred[compare] - pred["lap_delta"]).clip(-5, 5), nbinsx=80, name=ui.short(compare),
                              marker_color=ui.MODEL_COLORS.get(compare, "#eb6834"), opacity=0.55,
                              hovertemplate="error %{x:.2f} s<br>%{y:,} laps<extra></extra>")
            fig.update_layout(barmode="overlay")
        fig.add_vline(x=0, line_color=ui.INK_2, line_width=1)
        ui.style(fig, height=420, x_title="prediction error (s): predicted − actual", y_title="laps")
        fig.update_layout(title="How big are the errors?")
        ui.show(fig)
        within = (pred["abs_error"] <= 0.5).mean()
        st.markdown(f"**{within:.0%}** of 2025 laps are predicted within ±0.5 s, "
                    f"**{(pred['abs_error'] <= 1).mean():.0%}** within ±1 s.")

    with t3:
        a, b = st.columns(2, gap="large")
        with a:
            by_c = pred.groupby("Compound")["abs_error"].mean().reindex(["SOFT", "MEDIUM", "HARD"])
            fig = go.Figure(go.Bar(x=by_c.index, y=by_c.values, marker_color=[ui.COMPOUND_COLORS[c] for c in by_c.index],
                                   text=[f"{v:.3f}" for v in by_c.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{x}: MAE %{y:.3f} s<extra></extra>"))
            ui.style(fig, height=360, legend=False, y_title="MAE (s)")
            fig.update_layout(title="Error by tyre compound")
            ui.show(fig)
        with b:
            by_t = pred.groupby("Team")["abs_error"].mean().sort_values()
            fig = go.Figure(go.Bar(x=by_t.values, y=by_t.index, orientation="h",
                                   marker_color=[ui.RED if t == "Ferrari" else "#2a78d6" for t in by_t.index],
                                   text=[f"{v:.3f}" for v in by_t.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: MAE %{x:.3f} s<extra></extra>"))
            fig.update_yaxes(autorange="reversed")
            ui.style(fig, height=360, legend=False, x_title="MAE (s)")
            fig.update_layout(title="Error by team (Ferrari in red)")
            ui.show(fig)
        st.caption("Teams whose pace changed a lot between 2024 and 2025 are harder to predict: the models learn each team's "
                   "pace from past seasons.")

    with t4:
        by_r = pred.groupby(["Round", "EventName"])["abs_error"].mean().reset_index()
        fig = go.Figure()
        fig.add_scatter(x=by_r["EventName"].str.replace(" Grand Prix", ""), y=by_r["abs_error"], mode="lines+markers",
                        name=ui.short(model), line=dict(color=ui.MODEL_COLORS.get(model, "#2a78d6"), width=2), marker=dict(size=8),
                        hovertemplate="%{x}: MAE %{y:.3f} s<extra></extra>")
        if compare != "—":
            cmp = pred.groupby(["Round", "EventName"])["cmp_abs_error"].mean().reset_index()
            fig.add_scatter(x=cmp["EventName"].str.replace(" Grand Prix", ""), y=cmp["cmp_abs_error"], mode="lines+markers",
                            name=ui.short(compare), line=dict(color=ui.MODEL_COLORS.get(compare, "#eb6834"), width=2),
                            marker=dict(size=8), hovertemplate="%{x}: MAE %{y:.3f} s<extra></extra>")
        ui.style(fig, height=420, y_title="MAE (s)")
        fig.update_xaxes(tickangle=-40)
        fig.update_layout(title="Error at each 2025 Grand Prix (in calendar order)")
        ui.show(fig)

    with t5:
        best = data.summary()["best_model"]
        if model != best:
            st.info(f"Feature importance was computed for the best model, **{best}**. Select it above to see it.")
        else:
            imp = data.feature_importance().head(12).iloc[::-1]
            fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#2a78d6",
                                   text=[f"{v:.3f}" for v in imp.values], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: +%{x:.3f} s MAE when shuffled<extra></extra>"))
            ui.style(fig, height=440, legend=False, x_title="increase in MAE when the feature is shuffled (s)")
            fig.update_layout(title=f"{best}: the 12 most important features (permutation importance on 2025)")
            ui.show(fig)
            st.caption("Each feature is shuffled at random; the more the error grows, the more the model relies on it.")
