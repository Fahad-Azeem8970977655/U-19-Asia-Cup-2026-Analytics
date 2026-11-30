"""Shared UI helpers used by every page."""
import os
import glob
import numpy as np
import pandas as pd
import streamlit as st

from utils.data import build, filter_matches, TEAM_COLORS, SHORT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEBUG = os.environ.get("U19_DEBUG") == "1"

PALETTE = ["#1b8a3c", "#1f6fd1", "#d6336c", "#f0a500", "#6f42c1", "#e03131", "#0b7a5b", "#868e96"]
PHASE_COLORS = {"Powerplay": "#1f6fd1", "Middle": "#f0a500", "Death": "#e03131"}
GROUP_COLORS = {"Pace": "#e8590c", "Spin": "#1c7ed6"}

CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1400px;}
/* ---------- sidebar (navy, matches the supplied colour #0B1F3A) ---------- */
[data-testid="stSidebar"] {background: #0B1F3A;}
[data-testid="stSidebar"] label p, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color: #E8EEFC !important;}
/* ---------- sidebar page list: emoji + name, active page highlighted ---------- */
[data-testid="stSidebarNav"] a, [data-testid="stSidebarNavLink"] {border-radius: 10px; padding: 0.42rem 0.8rem; margin-bottom: 2px;}
[data-testid="stSidebarNav"] a span, [data-testid="stSidebarNavLink"] span {color: #FFFFFF !important; font-size: 1rem;}
[data-testid="stSidebarNav"] a:hover, [data-testid="stSidebarNavLink"]:hover {background: rgba(255,255,255,0.08) !important;}
[data-testid="stSidebarNav"] a[aria-current="page"], [data-testid="stSidebarNavLink"][aria-current="page"] {background: #1F5566 !important;}
[data-testid="stSidebarNav"] a[aria-current="page"] span, [data-testid="stSidebarNavLink"][aria-current="page"] span {font-weight: 700;}
/* ---------- hero ---------- */
.hero {background: linear-gradient(135deg,#0B1F3A 0%,#12336B 60%,#0F5E78 100%); padding: 22px 28px; border-radius: 16px;
       color: #fff; margin-bottom: 16px; border-bottom: 4px solid #0F766E;}
.hero h1 {margin: 0; font-size: 1.9rem; color:#fff;}
.hero p {margin: 4px 0 0 0; color: #c9d8f0; font-size: 0.98rem;}
.hero-home {display:flex; align-items:center; gap:28px; background: linear-gradient(135deg,#041A49 0%,#0D3084 100%);
            padding: 18px 28px; border-radius: 18px; margin-bottom: 16px; border-bottom: 4px solid #0F766E;}
.hero-home img {height: 190px; border-radius: 12px;}
.hero-home h1 {margin:0; font-size: 2.2rem; color:#fff; line-height:1.15;}
.hero-home p {margin: 8px 0 0 0; color:#c9d8f0; font-size:1.02rem;}
/* ---------- KPI cards (white-mint gradient, teal left accent) ---------- */
.kpi-grid {display:grid; gap:14px; margin: 4px 0 18px 0;}
.kpi {background: linear-gradient(135deg,#F3FBF9 0%,#FFFFFF 100%); border:1px solid #DDE8E6; border-left: 5px solid #0F766E;
      border-radius: 16px; padding: 18px 20px; box-shadow: 0 1px 4px rgba(11,31,58,0.06); min-height: 96px;}
.kpi-l {font-size: 0.92rem; color:#334155; margin-bottom: 6px;}
.kpi-v {font-size: 1.75rem; font-weight: 800; color:#0B1F3A; line-height: 1.15;}
.kpi-v.sm {font-size: 1.1rem; font-weight: 700;}
.kpi-help {display:inline-block; margin-left:6px; width:16px; height:16px; line-height:15px; text-align:center; border:1px solid #94a3b8;
           border-radius:50%; font-size:0.7rem; color:#64748b; cursor:help;}
/* ---------- insight + takeaway boxes ---------- */
.insight {background: #EAF6F4; border-left: 4px solid #0F766E; padding: 9px 14px; border-radius: 8px;
          font-size: 0.9rem; color: #0B1F3A; margin: -4px 0 18px 0;}
.takeaway {background:#FFF8E6; border-left:5px solid #f0a500; padding:12px 16px; border-radius:10px;
           color:#3d3000; margin-bottom: 14px;}
.takeaway ul {margin: 6px 0 0 0; padding-left: 20px;}
</style>
"""


# --------------------------------------------------------------------------- data
@st.cache_resource(show_spinner="Crunching the ball-by-ball data...")
def _load(path, mtime):
    return build(path)


@st.cache_data(show_spinner=False)
def _read_sheet(path, mtime, name):
    return pd.read_excel(path, sheet_name=name)


def raw_sheet(name):
    """Read one raw sheet of the workbook (for pages that audit the source data)."""
    path = _find_workbook() or os.path.join(ROOT, "data", "uploaded.xlsx")
    return _read_sheet(path, os.path.getmtime(path), name)


def _find_workbook():
    cands = glob.glob(os.path.join(ROOT, "data", "*.xlsx")) + glob.glob(os.path.join(ROOT, "*.xlsx"))
    return cands[0] if cands else None


def load_data():
    path = _find_workbook()
    if path is None:
        up = st.sidebar.file_uploader("Upload the tournament workbook (.xlsx)", type=["xlsx"])
        if up is None:
            st.warning("Put the Excel file in the `data/` folder, or upload it in the sidebar.")
            st.stop()
        os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
        path = os.path.join(ROOT, "data", "uploaded.xlsx")
        with open(path, "wb") as f:
            f.write(up.getbuffer())
    return _load(path, os.path.getmtime(path))


# ------------------------------------------------------------------------ layout
def page_setup(title, icon, subtitle, home=False):
    """Call first on every page (st.set_page_config is done once in app.py). Returns the (stage-filtered) data dict."""
    st.markdown(CSS, unsafe_allow_html=True)
    D = load_data()
    all_stages = ["Group A", "Group B", "Semi Final", "Final"]
    st.sidebar.markdown("### Filters")
    stages = st.sidebar.multiselect("Stages included", all_stages, default=all_stages, key="stages")
    if not stages:
        st.sidebar.warning("Pick at least one stage.")
        stages = all_stages
    D = filter_matches(D, stages)
    st.sidebar.caption(f"{len(D['matches'])} matches | {len(D['balls']):,} deliveries")
    logo = _logo_b64() if home else None
    if logo:
        st.markdown(f'<div class="hero-home"><img src="data:image/jpeg;base64,{logo}" alt="ACC Men\'s U19 Asia Cup"/>'
                    f'<div><h1>{icon} {title}</h1><p>{subtitle}</p></div></div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="hero"><h1>{icon} {title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)
    return D


def _logo_b64():
    import base64
    path = os.path.join(ROOT, "assets", "acc_u19_asia_cup.jpeg")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def kpi_row(items):
    """items: list of (icon, label, value[, help]). Renders cards like the reference design."""
    cards = []
    for it in items:
        icon, label, value = it[0], it[1], str(it[2])
        helptxt = f'<span class="kpi-help" title="{it[3]}">?</span>' if len(it) > 3 and it[3] else ""
        cls = "kpi-v sm" if len(value) > 15 else "kpi-v"
        cards.append(f'<div class="kpi"><div class="kpi-l">{icon} {label}{helptxt}</div><div class="{cls}">{value}</div></div>')
    cols = max(1, min(len(cards), 6))
    st.markdown(f'<div class="kpi-grid" style="grid-template-columns:repeat({cols},minmax(0,1fr))">{"".join(cards)}</div>',
                unsafe_allow_html=True)


def takeaways(items, title="What the numbers say on this page"):
    items = [i for i in items if i]
    if not items:
        return
    html = "".join(f"<li>{i}</li>" for i in items)
    st.markdown(f'<div class="takeaway"><b>{title}</b><ul>{html}</ul></div>',
                unsafe_allow_html=True)


def insight(text):
    st.markdown(f'<div class="insight">💡 {text}</div>', unsafe_allow_html=True)


def show(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(title_text=""))
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:                      # older Streamlit
        st.plotly_chart(fig, use_container_width=True)


def table(df, height=None):
    # only pass height when given: newer Streamlit rejects height=None
    extra = {} if height is None else {"height": height}
    try:
        st.dataframe(df, width="stretch", hide_index=True, **extra)
    except TypeError:                      # older Streamlit
        st.dataframe(df, use_container_width=True, hide_index=True, **extra)


def block(title, builder, height=380):
    """Render a titled chart plus its data-driven insight. builder() -> (fig, insight_text)."""
    st.markdown(f"##### {title}")
    try:
        fig, text = builder()
        show(fig, height)
        if text:
            insight(text)
    except Exception as e:                  # noqa: BLE001
        if DEBUG:
            raise
        st.info("Not enough data for this view with the current filters.")
        st.caption(f"({type(e).__name__})")


def safe(fn, default=None):
    try:
        return fn()
    except Exception:                       # noqa: BLE001
        if DEBUG:
            raise
        return default


def short(team):
    return SHORT.get(team, team)


def team_color_map():
    return TEAM_COLORS


def pct(x, d=0):
    return f"{x:.{d}f}%"