import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, GROUP_COLORS, PHASE_COLORS, TEAM_COLORS
from utils.labels import declutter_labels
from utils.field import parse

D = page_setup("Field Placement", "🛰️", "Where the ball actually went, in the feed's own fielding-position names (about 50 positions instead of 8 zones)")
B = D["balls"]
S = parse(B)
all_scoring = int(((B.ball_faced == 1) & (B.batter_runs > 0)).sum())

# ---------------------------------------------------------------- sidebar focus
st.sidebar.markdown("### Focus")
team_sel = st.sidebar.selectbox("Team (batting)", ["All teams"] + sorted(S.team.unique()))
Sf = S if team_sel == "All teams" else S[S.team == team_sel]
bat_opts = Sf.groupby("batter").batter_runs.sum().sort_values(ascending=False).index.tolist()
bat_sel = st.sidebar.selectbox("Batter", ["All batters"] + bat_opts)
if bat_sel != "All batters":
    Sf = Sf[Sf.batter == bat_sel]
bowl_opts = S.groupby("bowler").size().loc[lambda s: s >= 30].sort_values(ascending=False).index.tolist()
bowl_sel = st.sidebar.selectbox("Bowler (for the leak chart)", bowl_opts) if bowl_opts else None
focus = bat_sel if bat_sel != "All batters" else team_sel

st.caption("Positions come from the commentary text ('...gets a single towards Mid-Wicket'), named relative to the batter, so no left/right mirroring is needed. "
           "The 360-degree layout is approximate. 'Country' (114 shots) and a few rare positions have no fixed place and are left off the circle but kept elsewhere. "
           "All 640 fours and sixes land in boundary-area positions, which confirms the depth classes.")

# ---------------------------------------------------------------- KPIs
boundaries = S[S.batter_runs >= 4]
singles = S[S.batter_runs == 1]
kpi_row([("🛰️", "Scoring shots with a position", f"{len(S):,}", f"{len(S) / all_scoring * 100:.0f}% of {all_scoring:,} scoring shots"),
         ("📍", "Distinct positions", S.pos.nunique()),
         ("🔥", "Most productive position", S.groupby("pos").batter_runs.sum().idxmax()),
         ("🎯", "Boundaries to the off side", f"{(boundaries.side == 'Off side').mean() * 100:.0f}%"),
         ("🏃", "Singles to the inner ring", f"{(singles.depth == 'Inner ring').mean() * 100:.0f}%", "Rest go to deep or close positions"),
         ("🏟️", "Runs from boundary-area positions", f"{S[S.depth == 'Deep (boundary area)'].batter_runs.sum() / S.batter_runs.sum() * 100:.0f}%")])
top_pos = S.groupby("pos").batter_runs.sum().sort_values(ascending=False)
takeaways([f"<b>{top_pos.index[0]}</b> is the most productive position ({int(top_pos.iloc[0])} runs, {top_pos.iloc[0] / top_pos.sum() * 100:.0f}% of the total), "
           f"then {top_pos.index[1]} ({top_pos.iloc[1] / top_pos.sum() * 100:.0f}%) and {top_pos.index[2]} ({top_pos.iloc[2] / top_pos.sum() * 100:.0f}%).",
           f"Every boundary went to a boundary-area position, while {(singles.depth == 'Inner ring').mean() * 100:.0f}% of singles went into the inner ring: "
           "the ring decides how many singles are available, the rope decides the boundaries."])

# ------------------------------------------------------------------ row 1
l, r = st.columns([1.1, 0.9])
with l:
    def c1():
        d = Sf.dropna(subset=["angle"])
        t = d.groupby(["angle", "base", "depth"]).batter_runs.sum().reset_index()
        cols = {"Deep (boundary area)": "#e03131", "Inner ring": "#1f6fd1", "Close (short)": "#f0a500", "Behind the keeper": "#868e96"}
        fig = go.Figure()
        for dep, c in cols.items():
            s = t[t.depth == dep]
            if len(s):
                fig.add_trace(go.Barpolar(r=s.batter_runs, theta=s.angle, width=[9] * len(s), name=dep, marker_color=c, hovertext=s.base, hoverinfo="text+r"))
        fig.update_layout(polar=dict(barmode="stack", angularaxis=dict(direction="clockwise", rotation=90, tickvals=[-135, -90, -45, 0, 45, 90, 135, 180],
                                                                      ticktext=["Third man", "Point", "Covers", "Straight (bowler)", "Mid-wicket", "Square leg", "Fine leg", "Keeper"])),
                          title=f"{focus}: runs by position around the ground (bar length = runs)")
        z = d.groupby("base").batter_runs.sum().sort_values(ascending=False)
        txt = f"{int(d.batter_runs.sum())} runs from {len(d)} shots placed on the circle. Biggest wedge: {z.index[0]} ({int(z.iloc[0])} runs). Approximate layout; positions are the feed's names."
        return fig, txt
    block("1. The 360-degree run map (sidebar focus)", c1, height=520)

with r:
    def c2():
        t = Sf.groupby(["pos", "shot"]).size().reset_index(name="n")
        runs = Sf.groupby("pos").batter_runs.sum().sort_values(ascending=False).head(16).index
        t = t[t.pos.isin(runs)]
        order = Sf.groupby("pos").batter_runs.sum().loc[runs].sort_values().index.tolist()
        fig = px.bar(t, x="n", y="pos", color="shot", orientation="h", category_orders={"pos": order, "shot": ["Single", "Two", "Three", "Four", "Six"]},
                     color_discrete_map={"Single": "#adb5bd", "Two": "#74c0fc", "Three": "#51cf66", "Four": "#f0a500", "Six": "#e03131"},
                     labels={"n": "Scoring shots", "pos": ""}, title=f"{focus}: top 16 positions by runs (what kind of shot went there)")
        z = Sf.groupby("pos").agg(n=("batter_runs", "size"), b=("batter_runs", lambda s: (s >= 4).mean()))
        z = z[z.n >= 15].sort_values("b", ascending=False)
        txt = (f"Most boundary-heavy position (15+ shots): {z.index[0]} ({z.b.iloc[0] * 100:.0f}% of shots there were fours or sixes); "
               f"most single-heavy: {z.index[-1]} ({(1 - z.b.iloc[-1]) * 100:.0f}% singles, twos or threes)." if len(z) >= 2 else "Too few shots for a position-by-position comparison.")
        return fig, txt
    block("2. What kind of shot goes where", c2, height=520)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        t = Sf.groupby(["phase", "depth"], observed=True).batter_runs.sum().reset_index()
        t["share"] = t.batter_runs / t.groupby("phase", observed=True).batter_runs.transform("sum") * 100
        fig = px.bar(t, x="phase", y="share", color="depth", barmode="stack", category_orders={"phase": ["Powerplay", "Middle", "Death"]},
                     color_discrete_map={"Deep (boundary area)": "#e03131", "Inner ring": "#1f6fd1", "Close (short)": "#f0a500", "Behind the keeper": "#868e96"},
                     text=t.share.round(0).astype(int).astype(str) + "%", labels={"phase": "", "share": "% of runs"}, title=f"{focus}: ring vs rope by phase")
        p = t[t.depth == "Deep (boundary area)"].set_index("phase").share
        first, last = p.iloc[0], p.iloc[-1]
        txt = ("Share of runs from boundary-area positions: " + ", ".join(f"{k} {v:.0f}%" for k, v in p.items()) + ". "
               f"It {'falls' if last < first else 'rises'} from {first:.0f}% to {last:.0f}% across the innings; the rest comes from the ring and close positions as singles and twos.")
        return fig, txt
    block("3. Ring or rope: where the runs come from, by phase", c3)

with r:
    def c4():
        s1 = S[S.batter_runs == 1].groupby("pos").size()
        s2 = S[S.batter_runs >= 4].groupby("pos").size()
        t = pd.DataFrame({"singles": s1, "boundaries": s2}).fillna(0)
        t["% of singles"] = t.singles / t.singles.sum() * 100
        t["% of boundaries"] = t.boundaries / t.boundaries.sum() * 100
        t["n"] = t.singles + t.boundaries
        t = t[t.n >= 15].reset_index().rename(columns={"index": "pos"})
        t = t.reset_index(drop=True)
        t["lab"] = t.pos.where(t.n >= 60, "")
        fig = px.scatter(t, x="% of singles", y="% of boundaries", size="n", hover_name="pos", color_discrete_sequence=["#0F766E"],
                         title="Singles zones vs boundary zones (each dot = a position)", size_max=18)
        fig.update_traces(marker=dict(opacity=0.8, line=dict(color="white", width=0.5)))
        mx = max(t["% of singles"].max(), t["% of boundaries"].max())
        lim = (-0.03 * mx, mx * 1.08)
        declutter_labels(fig, t, "% of singles", "% of boundaries", "lab", size="n", plot_w=500, plot_h=300, size_max=18,
                         x_range=lim, y_range=lim)
        fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dot", color="#868e96"), showlegend=False, hoverinfo="skip"))
        a = t.assign(d=t["% of boundaries"] - t["% of singles"]).sort_values("d")
        txt = f"Boundary-heavy positions: {', '.join(a.pos.tail(3))}. Single-heavy positions: {', '.join(a.pos.head(3))}. Dots above the dotted line give more of the boundaries than of the singles. Only labels that fit are printed; hover any dot for its position."
        return fig, txt
    block("4. Where singles go vs where fours and sixes go", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        d = S.dropna(subset=["bowler_group"])
        t = d.groupby(["bowler_group", "pos"]).batter_runs.sum().reset_index()
        t["share"] = t.batter_runs / t.groupby("bowler_group").batter_runs.transform("sum") * 100
        top = d.groupby("pos").batter_runs.sum().sort_values(ascending=False).head(10).index
        t = t[t.pos.isin(top)]
        fig = px.bar(t, x="pos", y="share", color="bowler_group", barmode="group", color_discrete_map=GROUP_COLORS, text=t.share.round(0).astype(int).astype(str) + "%",
                     labels={"pos": "", "share": "% of that bowler type's runs"}, title="Where pace and spin leak runs (top 10 positions)")
        fig.update_xaxes(tickangle=40)
        p = t.pivot(index="pos", columns="bowler_group", values="share").fillna(0)
        diff = (p["Spin"] - p["Pace"]).sort_values()
        txt = f"Spin concedes relatively more at {diff.index[-1]} ({diff.iloc[-1]:+.1f} points of its runs) and pace at {diff.index[0]} ({diff.iloc[0]:+.1f})."
        return fig, txt
    block("5. Pace vs spin: where each type leaks", c5)

with r:
    def c6():
        d = S[S.bowler == bowl_sel]
        t = d.groupby("pos").agg(runs=("batter_runs", "sum"), n=("batter_runs", "size")).sort_values("runs", ascending=False).head(12).sort_values("runs").reset_index()
        t["share"] = t.runs / d.batter_runs.sum() * 100
        fig = px.bar(t, x="runs", y="pos", orientation="h", color="share", color_continuous_scale="YlOrRd", text=t.share.round(0).astype(int).astype(str) + "%",
                     labels={"runs": "Runs conceded in scoring shots", "pos": "", "share": "% of his runs"}, title=f"{bowl_sel}: where his runs went")
        fig.update_layout(coloraxis_showscale=False)
        side = d.groupby("side").batter_runs.sum() / d.batter_runs.sum() * 100
        txt = (f"{int(d.batter_runs.sum())} runs from {len(d)} scoring shots. Sides: " + ", ".join(f"{k} {v:.0f}%" for k, v in side.sort_values(ascending=False).items()) +
               f". Biggest leak: {t.iloc[-1].pos} ({t.iloc[-1].share:.0f}%).")
        return fig, txt
    block("6. One bowler's leak map (sidebar)", c6)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        d = boundaries.copy()
        t = d.groupby(["team", "side"]).size().reset_index(name="n")
        t["share"] = t.n / t.groupby("team").n.transform("sum") * 100
        t["tm"] = t.team.map(short)
        fig = px.bar(t, x="tm", y="share", color="side", barmode="stack", labels={"tm": "", "share": "% of the team's boundaries"},
                     color_discrete_map={"Off side": "#1f6fd1", "Leg side": "#e8590c", "Straight": "#0F766E", "Behind": "#868e96", "Other": "#dee2e6"},
                     title="Where each team hits its fours and sixes")
        off = t[t.side == "Off side"].sort_values("share")
        txt = f"{off.iloc[-1].team} hit {off.share.iloc[-1]:.0f}% of their boundaries on the off side; {off.iloc[0].team} only {off.share.iloc[0]:.0f}%."
        return fig, txt
    block("7. Team boundary sides", c7)

with r:
    def c8():
        d = S[S.shot.isin(["Single", "Two", "Three"])].dropna(subset=["bowler_group"])
        t = d.groupby(["pos", "bowler_group"]).size().reset_index(name="n")
        top = d.groupby("pos").size().sort_values(ascending=False).head(10).index
        t = t[t.pos.isin(top)]
        t["share"] = t.n / t.groupby("bowler_group").n.transform("sum") * 100
        fig = px.bar(t, x="share", y="pos", color="bowler_group", barmode="group", orientation="h", color_discrete_map=GROUP_COLORS,
                     labels={"share": "% of that type's non-boundary runs (1s, 2s, 3s)", "pos": ""}, title="Rotating the strike: where singles and twos are taken")
        tp = d.groupby("pos").size().sort_values(ascending=False)
        txt = f"The three most common positions for singles, twos and threes are {tp.index[0]}, {tp.index[1]} and {tp.index[2]}: the places a captain most needs a fielder to stop easy runs."
        return fig, txt
    block("8. The singles map", c8, height=430)