import streamlit as st

import data
import ui


def render():
    s, lb, mid = data.summary(), data.leaderboard(), data.midterm_results()
    best = lb.iloc[0]
    base = lb[lb["model"].str.startswith("Baseline")].iloc[0]
    n_races = sum(mid.get("races_loaded", {}).values()) if mid else len(s["races"])

    ui.header("Overview", "Which pit-stop plan gives Ferrari the fastest race?",
              "Eight machine-learning models learn how each lap's time depends on tyres, fuel, team and weather. "
              "The best ones then power a strategy simulator that compares pit-stop plans for every 2025 Grand Prix.")

    c1, c2, c3, c4 = st.columns(4)
    ui.kpi(c1, "Races analysed", f"{n_races}", "every Grand Prix 2020–2025")
    ui.kpi(c2, "Clean laps", f"{s['train_laps']:,}", f"training 2020–24 · {s['test_laps']:,} test laps 2025")
    ui.kpi(c3, "Models compared", f"{len(lb)}", "baseline, linear, KNN, trees, boosting")
    gain = 1 - best["MAE (s)"] / base["MAE (s)"]
    ui.kpi(c4, "Best model", ui.short(best["model"]), f"MAE {best['MAE (s)']:.3f} s · {gain:.0%} better than baseline", accent=True)

    st.write("")
    st.subheader("What you can do here")
    cols = st.columns(5)
    cards = [
        ("leaderboard", "Model leaderboard", "See every model ranked by its error on the unseen 2025 season.", ":material/leaderboard:"),
        ("explorer", "Model explorer", "Inspect one model: predicted vs. actual, errors by tyre, team and race.", ":material/query_stats:"),
        ("predictor", "Lap-time predictor", "Pick a race, tyre and lap — every model predicts the lap time.", ":material/tune:"),
        ("strategy", "Strategy simulator", "Rank thousands of pit-stop plans and compare them with Ferrari's choice.", ":material/flag:"),
        ("live", "Live model", "Predict the next lap from the laps already driven in the race.", ":material/speed:"),
    ]
    for col, (key, title, text, icon) in zip(cols, cards):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(text)
            st.page_link(st.session_state["pages"][key], label="Open", icon=icon)

    st.write("")
    st.subheader("How the project works")
    steps = [
        ("1", "Collect", f"{n_races} races downloaded with FastF1 (official timing data)."),
        ("2", "Clean", "Keep dry, green-flag racing laps; remove pit, Safety Car and wet laps."),
        ("3", "Features", "25 features known before each lap: tyre, race progress, team, weather."),
        ("4", "Train", "8 models tuned on 2024, retrained on 2020–2024."),
        ("5", "Evaluate", "Tested once on 2025 with MAE / RMSE, overall and for Ferrari."),
        ("6", "Simulate", "Sum predicted laps + pit losses to rank pit-stop strategies."),
    ]
    cols = st.columns(6)
    for col, (n, t, d) in zip(cols, steps):
        col.markdown(f'<div class="step"><div class="n">STEP {n}</div><div class="t">{t}</div><div class="d">{d}</div></div>',
                     unsafe_allow_html=True)

    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Key findings")
        deg = {r["Compound"]: r for r in mid.get("degradation", [])}
        t = mid.get("ttest", {})
        items = [
            f"**{ui.short(best['model'])}** predicts a clean lap within **{best['MAE (s)']:.2f} s** on average in 2025, "
            f"against {base['MAE (s)']:.2f} s for the historical-average baseline.",
        ]
        live_s = s.get("live")
        if live_s:
            items.append(f"During the race, the **live {live_s['best_model']}** predicts the next lap within "
                         f"**{live_s['best_mae']:.2f} s**: **{1 - live_s['best_mae'] / live_s['baseline_mae']:.0%} better than the "
                         "baseline**, because it sees the laps already driven.")
        if deg:
            items.append(f"Inside a stint, **SOFT** tyres get slower (+{deg['SOFT']['mean']:.4f} s/lap net of fuel) while MEDIUM and HARD "
                         "stay roughly flat — fuel burn cancels their wear.")
        if t:
            items.append(f"Ferrari's clean laps were **{abs(t['mean_ferrari'] - t['mean_rest']):.2f} s/lap faster** than the field "
                         "average in 2020–2024, but team pace changes from season to season.")
        items.append("The first lap after a pit stop is up to 0.26 s slower: the tyres need a lap to warm up.")
        for it in items:
            st.markdown(f"- {it}")
    with right:
        st.subheader("Read this first")
        st.markdown(
            '<div class="note">Lap times are expressed as <b>lap_delta</b>: seconds faster (−) or slower (+) than the typical '
            'clean lap of the same race, so circuits can be compared. All results come from the notebooks '
            '<code>data_science_midterm.ipynb</code> and <code>lap_time_models.ipynb</code>. The strategy simulator is a '
            '<b>simulation</b> of clean, dry racing — it ignores traffic, Safety Cars and weather changes.</div>',
            unsafe_allow_html=True)
