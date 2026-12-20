import streamlit as st

import data
import ui


def render():
    s, lb = data.summary(), data.leaderboard()
    ui.header("Method & data", "How the results were produced",
              "A short summary of the data, the validation design and the limits of the models. The full details are in the "
              "two notebooks and in the midterm report.")

    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("Data")
        st.markdown(
            "- **Source:** official Formula 1 timing data through the open-source FastF1 library (an F1 TV Access login is "
            "required since October 2026). Each race is saved as a CSV in `data/raw/`.\n"
            "- **Unit:** one row = one lap of one driver in one race.\n"
            f"- **Cleaning:** first laps, pit laps, Safety Car / VSC / red-flag laps, wet laps and outliers (±7 % of the race "
            f"median) removed → {s['train_laps']:,} clean laps for 2020–2024 and {s['test_laps']:,} for 2025.\n"
            "- **Target:** `lap_delta` = lap time − the race's median clean lap (comparable across circuits).\n"
            "- **Features (25):** tyre age, compound, stint, new-tyre flag, warm-up lap, race progress, race length, "
            "2022 regulations, weather, team.")
        st.subheader("Validation")
        st.markdown(
            "| Step | Train on | Evaluate on |\n|---|---|---|\n"
            "| Tuning | 2020–2023 | 2024 |\n| Final test | 2020–2024 | **2025** (never used for any choice) |\n\n"
            "A time split avoids the leakage of a random split (laps of the same race are very similar) and mimics the real "
            "use: predicting a season the model has not seen.")
        live_s = s.get("live")
        if live_s:
            st.subheader("Live model (next lap)")
            st.markdown(
                "- **Extra features (9):** the driver's previous lap, last 3 laps, average so far in the race and on the "
                "current tyres, laps done, the whole field's trend, and team/driver form in the 5 previous races. All come "
                "from laps completed **before** the predicted lap.\n"
                "- **Target:** lap time − the driver's own average so far in this race (no whole-race median, so no later "
                "lap is used).\n"
                f"- **Same validation** (tune on 2024, test once on 2025), on the {live_s['test_laps']:,} 2025 laps that have an "
                "earlier clean lap in the same race. The baseline and the naive rule *'same as the previous lap'* are "
                "evaluated on exactly these laps.")
    with b:
        st.subheader("Models and settings")
        params = s["best_params"]
        for m in lb["model"]:
            p = params.get(m, {})
            st.markdown(f"- **{m}** — " + (", ".join(f"`{k.split('__')[-1]}={v}`" for k, v in p.items()) if p else "default settings"))
        st.subheader("Limits to keep in mind")
        st.markdown(
            "- No fuel-load data: tyre wear and fuel burn can only be separated through race progress.\n"
            "- Team pace changes between seasons, and the models learn it from the past — a team that suddenly improves "
            "(or falls back) in 2025 is harder to predict.\n"
            "- Only dry, green-flag laps: no traffic, overtaking, Safety Car or rain.\n"
            "- Compound names are relative: SOFT is a different Pirelli compound (C1–C5) at each race.\n"
            "- The strategy simulator ranks plans under these assumptions; it is not a guarantee of the real race result.\n"
            "- The live models need laps already driven, so they cannot plan a race in advance: the strategy simulator "
            "uses the pre-race models.")
    st.caption("Notebooks: data_science_midterm.ipynb (data, cleaning, EDA, features) · lap_time_models.ipynb (models, "
               "evaluation, strategy data). Code shared with this dashboard: src/f1_models.py, src/live.py, src/strategy.py.")
