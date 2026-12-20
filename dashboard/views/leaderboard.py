import plotly.graph_objects as go
import streamlit as st

import data
import ui

METRICS = {
    "MAE (s)": ("Average error per lap", True),
    "RMSE (s)": ("Error that punishes big misses", True),
    "R²": ("Share of lap-time variation explained", False),
    "Ferrari MAE (s)": ("Average error on Ferrari's laps", True),
}


def render():
    lb = data.leaderboard()
    base_mae = lb.loc[lb["model"].str.startswith("Baseline"), "MAE (s)"].iloc[0]

    ui.header("Model leaderboard", "Which model predicts lap times best?",
              "Every model was tuned on 2024, retrained on 2020–2024 and then tested <b>once</b> on the 2025 season it had "
              "never seen. Models are ranked by MAE: the average gap, in seconds, between the predicted and the real lap time.")

    # --- podium -------------------------------------------------------------------------------------------
    cols = st.columns(3)
    for col, (_, r) in zip(cols, lb.head(3).iterrows()):
        first = " first" if r["rank"] == 1 else ""
        col.markdown(
            f'<div class="podium{first}"><span class="rank">{int(r["rank"])}</span><span class="name">{r["model"]}</span>'
            f'<div class="metric">{r["MAE (s)"]:.3f} s <span>MAE</span></div>'
            f'<div class="detail">RMSE {r["RMSE (s)"]:.3f} s · R² {r["R²"]:.3f} · Ferrari MAE {r["Ferrari MAE (s)"]:.3f} s</div>'
            f'<div class="detail">{1 - r["MAE (s)"] / base_mae:.0%} better than the baseline</div></div>',
            unsafe_allow_html=True)

    st.write("")
    # --- ranking chart with a metric switcher ------------------------------------------------------------------
    left, right = st.columns([3, 2], gap="large")
    with left:
        metric = st.segmented_control("Rank by", list(METRICS), default="MAE (s)", key="lb_metric") or "MAE (s)"
        desc, lower_better = METRICS[metric]
        d = lb.sort_values(metric, ascending=lower_better)          # best model first
        best_name = d.iloc[0]["model"]
        colors = [ui.RED if m == best_name else (ui.MUTED if m.startswith("Baseline") else "#2a78d6") for m in d["model"]]
        fig = go.Figure(go.Bar(
            x=d[metric], y=[ui.short(m) for m in d["model"]], orientation="h", marker_color=colors,
            text=[f"{v:.3f}" for v in d[metric]], textposition="outside", cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>" + metric + ": %{x:.3f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        ui.style(fig, height=380, legend=False, x_title=f"{metric} — {desc.lower()} ({'lower' if lower_better else 'higher'} is better)")
        fig.update_layout(title=f"Ranking by {metric}")
        ui.show(fig)
    with right:
        st.markdown("**How to read the metrics**")
        st.markdown(
            "- **MAE**: on average the prediction is this many seconds away from the real lap. *Ranking metric.*\n"
            "- **RMSE**: like MAE, but one big miss costs more than several small ones.\n"
            "- **R²**: 1 = perfect, 0 = no better than always predicting a typical lap.\n"
            "- **Ferrari MAE**: the same error, on Ferrari's 2025 laps only (the case study).")
        st.markdown(
            f'<div class="note">The baseline (average lap of past laps with the same tyre and tyre age) has an MAE of '
            f'<b>{base_mae:.3f} s</b>. F1.pdf asked the models to beat it by at least 20 %: the winner beats it by '
            f'<b>{1 - lb.iloc[0]["MAE (s)"] / base_mae:.0%}</b>.</div>', unsafe_allow_html=True)

    # --- full table ------------------------------------------------------------------------------------------
    st.subheader("Full results (2025 test season)")
    table = lb[["rank", "model", "MAE (s)", "RMSE (s)", "R²", "Ferrari MAE (s)", "Ferrari RMSE (s)", "fit time (s)"]].copy()
    table["gain vs baseline"] = 1 - table["MAE (s)"] / base_mae
    st.dataframe(
        table, hide_index=True, use_container_width=True,
        column_config={
            "rank": st.column_config.NumberColumn("Rank", format="%d", width="small"),
            "model": st.column_config.TextColumn("Model", width="medium"),
            "MAE (s)": st.column_config.NumberColumn("MAE (s)", format="%.3f"),
            "RMSE (s)": st.column_config.NumberColumn("RMSE (s)", format="%.3f"),
            "R²": st.column_config.NumberColumn("R²", format="%.3f"),
            "Ferrari MAE (s)": st.column_config.NumberColumn("Ferrari MAE (s)", format="%.3f"),
            "Ferrari RMSE (s)": st.column_config.NumberColumn("Ferrari RMSE (s)", format="%.3f"),
            "fit time (s)": st.column_config.NumberColumn("Training (s)", format="%.1f"),
            "gain vs baseline": st.column_config.ProgressColumn("vs. baseline", format="percent", min_value=0, max_value=0.5),
        })

    # --- accuracy vs speed, and training period -------------------------------------------------------------
    a, b = st.columns(2, gap="large")
    with a:
        # label positions chosen so that neighbouring models do not overlap
        by_x = lb.sort_values("fit time (s)").reset_index(drop=True)
        place = {"Baseline (historical average)": "middle right", "Ridge regression": "bottom center",
                 "K-nearest neighbours": "top center", "LightGBM": "top left", "XGBoost": "bottom right",
                 "CatBoost": "top center", "Random Forest": "bottom center", "NGBoost": "top center"}
        fig = go.Figure(go.Scatter(
            x=by_x["fit time (s)"], y=by_x["MAE (s)"], mode="markers+text",
            marker=dict(size=13, color=[ui.MODEL_COLORS.get(m, "#2a78d6") for m in by_x["model"]], line=dict(color="#FFFFFF", width=2)),
            text=[ui.short(m) for m in by_x["model"]], textposition=[place.get(m, "top center") for m in by_x["model"]],
            textfont=dict(size=11, color=ui.INK_2),
            hovertemplate="<b>%{text}</b><br>MAE %{y:.3f} s<br>training %{x:.1f} s<extra></extra>"))
        fig.update_xaxes(type="log")
        ui.style(fig, height=380, legend=False, x_title="training time (s, log scale)", y_title="MAE on 2025 (s)")
        fig.update_layout(title="Accuracy vs. training time")
        ui.show(fig)
    with b:
        per = data.training_period()
        per = per.set_index("model").loc[lb["model"]].reset_index()
        per = per[~per["model"].str.startswith("Baseline")]          # the baseline would squash the differences
        fig = go.Figure()
        for col, name, color in [("MAE trained 2020-2024 (s)", "trained on 2020–2024", ui.SERIES[0]),
                                 ("MAE trained 2022-2024 (s)", "trained on 2022–2024", ui.SERIES[1])]:
            fig.add_bar(x=[ui.short(m) for m in per["model"]], y=per[col], name=name, marker_color=color,
                        hovertemplate="<b>%{x}</b><br>" + name + ": %{y:.3f} s<extra></extra>")
        fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, title="Does older data help? (F1.pdf)")
        vals = per[["MAE trained 2020-2024 (s)", "MAE trained 2022-2024 (s)"]].to_numpy()
        ui.style(fig, height=380, y_title="MAE on 2025 (s)")
        fig.update_yaxes(range=[vals.min() - 0.03, vals.max() + 0.02])
        ui.show(fig)
    better = (per["MAE trained 2022-2024 (s)"] < per["MAE trained 2020-2024 (s)"]).sum()
    st.caption(f"Training on 2022–2024 only gives a lower 2025 error for {better} of the {len(per)} models (baseline not shown). "
               "The y-axis is zoomed in to make the small differences visible.")

    with st.expander("Tuning details: settings tried on the 2024 validation season"):
        tun = data.tuning()
        st.dataframe(tun, hide_index=True, use_container_width=True,
                     column_config={"validation MAE (s)": st.column_config.NumberColumn(format="%.3f"),
                                    "fit time (s)": st.column_config.NumberColumn(format="%.1f")})
