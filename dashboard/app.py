"""F1 Strategy Lab — dashboard of the lap-time models.

Run from the project folder:   streamlit run dashboard/app.py   (or double-click run_dashboard.bat)
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))      # dashboard/ modules
import data
import ui
from views import home, leaderboard, explorer, predictor, strategy_sim, live, about

st.set_page_config(page_title="F1 Strategy Lab", page_icon="🏁", layout="wide", initial_sidebar_state="expanded")
ui.apply_css()

st.logo(str(Path(__file__).resolve().parent / "assets" / "logo.svg"), size="large")

if not data.results_ready():
    ui.header("Setup needed", "The models have not been trained yet",
              "Run <b>lap_time_models.ipynb</b> once (Run All). It trains the eight models and writes the "
              "<code>models/</code> and <code>results/</code> folders that this dashboard reads.")
    st.stop()

pages = [
    st.Page(home.render, title="Overview", icon=":material/home:", url_path="overview", default=True),
    st.Page(leaderboard.render, title="Model leaderboard", icon=":material/leaderboard:", url_path="leaderboard"),
    st.Page(explorer.render, title="Model explorer", icon=":material/query_stats:", url_path="explorer"),
    st.Page(predictor.render, title="Lap-time predictor", icon=":material/tune:", url_path="predictor"),
    st.Page(strategy_sim.render, title="Strategy simulator", icon=":material/flag:", url_path="strategy"),
    st.Page(live.render, title="Live model", icon=":material/speed:", url_path="live"),
    st.Page(about.render, title="Method & data", icon=":material/menu_book:", url_path="method"),
]
st.session_state["pages"] = {p.url_path: p for p in pages}      # lets pages link to each other
nav = st.navigation(pages)

with st.sidebar:
    st.divider()
    best = data.summary()["best_model"]
    lb = data.leaderboard().set_index("model")
    st.caption("BEST MODEL ON 2025")
    st.markdown(f"**{best}** · MAE {lb.loc[best, 'MAE (s)']:.3f} s")
    live_s = data.summary().get("live")
    if live_s:
        st.caption("BEST LIVE MODEL (NEXT LAP)")
        st.markdown(f"**{live_s['best_model']}** · MAE {live_s['best_mae']:.3f} s · "
                    f"{1 - live_s['best_mae'] / live_s['baseline_mae']:.0%} better than the baseline")
    st.caption("Models trained on 2020–2024 and tested once on the unseen 2025 season.")

nav.run()
