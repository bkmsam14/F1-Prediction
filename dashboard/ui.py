"""Shared look and feel: page CSS, header, KPI cards, chart styling, formatting."""
import plotly.graph_objects as go
import streamlit as st

RED = "#C8102E"
INK, INK_2, MUTED = "#16161D", "#52514E", "#898781"
GRID, AXIS, SURFACE = "#E6E5DF", "#C3C2B7", "#FFFFFF"

# One fixed colour per model (colour follows the model, never its rank)
MODEL_COLORS = {
    "Baseline (historical average)": "#898781",
    "Ridge regression": "#2a78d6",
    "K-nearest neighbours": "#eb6834",
    "Random Forest": "#1baf7a",
    "XGBoost": "#eda100",
    "LightGBM": "#e87ba4",
    "CatBoost": "#008300",
    "NGBoost": "#6250d6",
}
COMPOUND_COLORS = {"SOFT": "#E10600", "MEDIUM": "#E8B400", "HARD": "#8C93A0"}
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]          # first three validated categorical slots

CSS = """
<style>
html, body, [class*="css"] { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.eyebrow { color: #C8102E; font-weight: 700; font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 0.15rem; }
.page-title { font-size: 2.05rem; font-weight: 750; color: #16161D; line-height: 1.15; margin: 0 0 0.35rem 0; }
.page-sub { color: #52514E; font-size: 1.02rem; max-width: 900px; margin-bottom: 1.4rem; }
.kpi { background: #FFFFFF; border: 1px solid rgba(22,22,29,0.10); border-radius: 14px; padding: 16px 18px 14px 18px; height: 100%; }
.kpi .label { color: #52514E; font-size: 0.82rem; font-weight: 600; margin-bottom: 6px; }
.kpi .value { color: #16161D; font-size: 1.75rem; font-weight: 750; line-height: 1.1; }
.kpi .value.accent { color: #C8102E; }
.kpi .value.small { font-size: 1.25rem; padding-top: 0.25rem; }
.kpi .sub { color: #898781; font-size: 0.82rem; margin-top: 6px; }
.podium { background: #FFFFFF; border: 1px solid rgba(22,22,29,0.10); border-radius: 14px; padding: 16px 18px; }
.podium.first { border: 2px solid #C8102E; }
.podium .rank { display: inline-block; min-width: 30px; height: 30px; line-height: 30px; text-align: center; border-radius: 15px;
                background: #16161D; color: #fff; font-weight: 700; font-size: 0.9rem; margin-right: 8px; }
.podium.first .rank { background: #C8102E; }
.podium .name { font-weight: 700; font-size: 1.05rem; color: #16161D; }
.podium .metric { font-size: 1.6rem; font-weight: 750; color: #16161D; margin-top: 8px; }
.podium .metric span { font-size: 0.85rem; font-weight: 600; color: #898781; }
.podium .detail { color: #52514E; font-size: 0.85rem; margin-top: 4px; }
.step { background: #F4F4F2; border-radius: 12px; padding: 12px 14px; height: 100%; }
.step .n { color: #C8102E; font-weight: 750; font-size: 0.8rem; }
.step .t { font-weight: 700; color: #16161D; margin: 2px 0 4px 0; }
.step .d { color: #52514E; font-size: 0.85rem; }
.note { background: #F4F4F2; border-left: 0; border-radius: 12px; padding: 12px 16px; color: #52514E; font-size: 0.9rem; }
.pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; color: #fff; margin-right: 4px; }
section[data-testid="stSidebar"] { background: #F4F4F2; }
div[data-testid="stMetricValue"] { font-weight: 750; }
</style>
"""


def apply_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow, title, sub):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div><div class="page-title">{title}</div>'
                f'<div class="page-sub">{sub}</div>', unsafe_allow_html=True)


def kpi(col, label, value, sub="", accent=False, small=False):
    cls = "value" + (" accent" if accent else "") + (" small" if small else "")
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="{cls}">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def compound_pill(compound):
    color = COMPOUND_COLORS.get(compound, MUTED)
    text = "#16161D" if compound == "MEDIUM" else "#FFFFFF"
    return f'<span class="pill" style="background:{color};color:{text}">{compound}</span>'


def style(fig, height=380, legend=True, y_title=None, x_title=None):
    """Quiet, consistent chart chrome for every Plotly figure."""
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=20, t=78 if legend else 44, b=10),
        title=dict(y=0.985, yanchor="top", x=0, xanchor="left"),
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13, color=INK_2),
        title_font=dict(size=15, color=INK), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        hoverlabel=dict(bgcolor="#FFFFFF", font_size=13, font_color=INK, bordercolor=AXIS),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, title_text=x_title, title_font=dict(size=12, color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, title_text=y_title, title_font=dict(size=12, color=MUTED))
    return fig


def show(fig):
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def lap_time(seconds):
    """89.345 -> '1:29.345'"""
    m, s = divmod(float(seconds), 60)
    return f"{int(m)}:{s:06.3f}"


def race_time(seconds):
    """5123.4 -> '1:25:23.4'"""
    h, rem = divmod(float(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:04.1f}"


def short(name):
    return name.replace(" (historical average)", "")
