import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, PHASE_COLORS, GROUP_COLORS, TEAM_COLORS, short
from utils.data import ZONE_ORDER

D = page_setup("Shot Map", "🧭", "Wagon wheel, scoring zones and where deliveries land")
W, B = D["wagon"].copy(), D["balls"]

# Left-handers are mirrored so the off side is always on the LEFT of the wheel.
W["xm"] = np.where(W.bat_type == "L", -W.x, W.x)
W["zone"] = pd.Categorical(W.zone, ZONE_ORDER, ordered=True)

# ---------------------------------------------------------------- sidebar filters
st.sidebar.markdown("### Wagon wheel filters")
team_sel = st.sidebar.selectbox("Team", ["All teams"] + sorted(W.team.unique()))
Wf = W if team_sel == "All teams" else W[W.team == team_sel]
bat_opts = Wf.groupby("batter").runs.sum().sort_values(ascending=False).index.tolist()
bat_sel = st.sidebar.selectbox("Batter", ["All batters"] + bat_opts)
if bat_sel != "All batters":
    Wf = Wf[Wf.batter == bat_sel]
phase_sel = st.sidebar.multiselect("Phase", ["Powerplay", "Middle", "Death"], default=["Powerplay", "Middle", "Death"])
Wf = Wf[Wf.phase.isin(phase_sel)]
grp_sel = st.sidebar.radio("Bowler type", ["Both", "Pace", "Spin"], horizontal=True)
if grp_sel != "Both":
    Wf = Wf[Wf.bowler_group == grp_sel]

kpi_row([("🧭", "Directed shots", f"{len(W):,}"), ("4️⃣", "Fours", int(W.is_four.sum())), ("6️⃣", "Sixes", int(W.is_six.sum())),
         ("↔️", "Off-side share of runs", f"{W[W.side == 'Off'].runs.sum() / W.runs.sum() * 100:.0f}%"),
         ("🔥", "Best scoring zone", str(W.groupby("zone", observed=True).runs.sum().idxmax())),
         ("📍", "Tracked deliveries", f"{B.x_pitch.notna().sum():,}", "Deliveries with pitch coordinates")])

# --------------------------------------------------------------- takeaways
tk = []
zt = W.groupby("zone", observed=True).runs.sum().sort_values(ascending=False)
tk.append(f"Most productive zone: <b>{zt.index[0]}</b> ({zt.iloc[0] / zt.sum() * 100:.0f}% of directed runs). "
          f"Least: <b>{zt.index[-1]}</b> ({zt.iloc[-1] / zt.sum() * 100:.0f}%).")
six = W[W.is_six == 1].groupby("zone", observed=True).size().sort_values(ascending=False)
if len(six):
    tk.append(f"<b>{six.index[0]}</b> is the six-hitting zone: {int(six.iloc[0])} of {int(six.sum())} sixes ({six.iloc[0] / six.sum() * 100:.0f}%).")
off = W[W.side == "Off"].runs.sum() / W.runs.sum() * 100
tk.append(f"{off:.0f}% of runs went to the off side and {100 - off:.0f}% to the leg side.")
takeaways(tk)

# ------------------------------------------------------------------ row 1
l, r = st.columns([1.1, 0.9])
with l:
    def c1():
        d = Wf.copy()
        d["Runs"] = d.runs.astype(str)
        fig = go.Figure()
        th = np.linspace(0, 2 * np.pi, 120)
        fig.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#868e96", dash="dot"),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=0.3 * np.cos(th), y=0.3 * np.sin(th), mode="lines", line=dict(color="#ced4da", dash="dot"),
                                 hoverinfo="skip", showlegend=False))
        cols = {1: "#adb5bd", 2: "#74c0fc", 3: "#51cf66", 4: "#f0a500", 6: "#e03131"}
        for rn in [1, 2, 3, 4, 6]:
            s = d[d.runs == rn]
            if len(s):
                fig.add_trace(go.Scatter(x=s.xm, y=s.y, mode="markers", name=f"{rn} run{'s' if rn > 1 else ''}",
                                         marker=dict(size=7 if rn < 4 else 10, color=cols[rn], opacity=0.85,
                                                     line=dict(width=0.5, color="#333")),
                                         hovertext=s.batter + " v " + s.bowler, hoverinfo="text"))
        fig.update_xaxes(range=[-1.5, 1.5], visible=False, scaleanchor="y", scaleratio=1)
        fig.update_yaxes(range=[-1.5, 1.6], visible=False)
        fig.add_annotation(x=-1.3, y=0, text="OFF", showarrow=False, font=dict(size=13, color="#868e96"))
        fig.add_annotation(x=1.3, y=0, text="LEG", showarrow=False, font=dict(size=13, color="#868e96"))
        fig.add_annotation(x=0, y=-1.45, text="Bowler's end", showarrow=False, font=dict(size=12, color="#868e96"))
        who = bat_sel if bat_sel != "All batters" else team_sel
        fig.update_layout(title=f"Wagon wheel: {who} ({len(d)} scoring shots)")
        if len(d):
            top = d.groupby("zone", observed=True).runs.sum().sort_values(ascending=False)
            txt = (f"{int(d.runs.sum())} runs from {len(d)} directed shots ({d.runs.sum() / len(d):.2f} per shot). "
                   f"Best zone: {top.index[0]} ({int(top.iloc[0])} runs). Left-handers are mirrored, so off is always on the left.")
        else:
            txt = "No shots match the current filters."
        return fig, txt
    block("1. Wagon wheel (use the sidebar filters)", c1, height=520)

with r:
    def c2():
        t = Wf.groupby("zone", observed=True).agg(runs=("runs", "sum"), shots=("runs", "size")).reset_index()
        t["share"] = t.runs / t.runs.sum() * 100
        fig = px.bar_polar(t, r="share", theta="zone", color="share", color_continuous_scale="YlOrRd",
                           category_orders={"zone": ZONE_ORDER}, title="Share of runs by zone (%)")
        fig.update_layout(coloraxis_showscale=False)
        best = t.sort_values("share").iloc[-1]
        worst = t.sort_values("share").iloc[0]
        txt = (f"{best.zone} supplies {best.share:.0f}% of runs; {worst.zone} only {worst.share:.0f}%. "
               "A lopsided shape marks a batter or team that fields can be set against.")
        return fig, txt
    block("2. Zone radar", c2, height=520)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        t = W.groupby(["team", "side"]).runs.sum().reset_index()
        t["share"] = t.runs / t.groupby("team").runs.transform("sum") * 100
        order = t[t.side == "Off"].sort_values("share").team.tolist()
        t["tm"] = t.team.map(short)
        fig = px.bar(t, x="share", y="tm", color="side", orientation="h", barmode="stack", text=t.share.round(0).astype(int).astype(str) + "%",
                     category_orders={"tm": [short(x) for x in order]}, color_discrete_map={"Off": "#1f6fd1", "Leg": "#e8590c"},
                     labels={"share": "% of runs", "tm": ""}, title="Off side vs leg side: team scoring bias")
        most_leg = t[t.side == "Leg"].sort_values("share").iloc[-1]
        most_off = t[t.side == "Off"].sort_values("share").iloc[-1]
        txt = (f"{most_leg.team} scored {most_leg.share:.0f}% of runs on the leg side (the most); "
               f"{most_off.team} leaned off side ({most_off.share:.0f}%).")
        return fig, txt
    block("3. Team scoring bias: off vs leg", c3)

with r:
    def c4():
        t = W.dropna(subset=["bowler_group"]).groupby(["zone", "bowler_group"], observed=True).agg(runs=("runs", "sum"), shots=("runs", "size")).reset_index()
        t["rps"] = t.runs / t.shots
        piv = t.pivot(index="zone", columns="bowler_group", values="rps").reindex(ZONE_ORDER)
        fig = px.imshow(piv.round(2), text_auto=True, aspect="auto", color_continuous_scale="YlGnBu",
                        labels=dict(color="Runs/shot", x="", y=""), title="Value of a shot: runs per scoring shot, by zone and bowler type")
        diff = (piv["Spin"] - piv["Pace"]).sort_values()
        txt = (f"Spin concedes more per scoring shot than pace in {diff.index[-1]} ({diff.iloc[-1]:+.2f} runs); pace is hit harder in "
               f"{diff.index[0]} ({diff.iloc[0]:+.2f}). Some zones have only a few dozen shots, so read the gaps as hints, not rules.")
        return fig, txt
    block("4. Zone value: pace vs spin", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        t = W[W.boundary == 1].groupby(["zone", "runs"], observed=True).size().reset_index(name="n")
        t["Boundary"] = t.runs.map({4: "Fours", 6: "Sixes"})
        fig = px.bar(t, x="zone", y="n", color="Boundary", barmode="stack", category_orders={"zone": ZONE_ORDER},
                     color_discrete_map={"Fours": "#f0a500", "Sixes": "#e03131"}, labels={"zone": "", "n": "Boundaries"},
                     title="Where fours and sixes are hit")
        z = t.groupby("zone", observed=True).n.sum().sort_values(ascending=False)
        sx = t[t.runs == 6].groupby("zone", observed=True).n.sum()
        grd = int(sx.reindex(['Long On', 'Long Off', 'Mid Wicket']).fillna(0).sum())
        txt = (f"{z.index[0]} is the boundary hotspot ({int(z.iloc[0])}). {grd} of {int(sx.sum())} sixes "
               f"({grd / max(sx.sum(), 1) * 100:.0f}%) went to Long On, Long Off or Mid Wicket.")
        return fig, txt
    block("5. Boundary hotspots", c5)

with r:
    def c6():
        d = B.dropna(subset=["x_pitch", "y_pitch"])
        fig = go.Figure()
        fig.add_trace(go.Histogram2d(x=d.x_pitch, y=d.y_pitch, colorscale="Blues", nbinsx=24, nbinsy=24,
                                     colorbar=dict(title="Balls"), hovertemplate="%{z} balls<extra></extra>"))
        wk = d[d.is_wicket == 1]
        sx = d[d.is_six == 1]
        fig.add_trace(go.Scatter(x=wk.x_pitch, y=wk.y_pitch, mode="markers", name="Wickets",
                                 marker=dict(color="#e03131", size=7, line=dict(width=1, color="white"))))
        fig.add_trace(go.Scatter(x=sx.x_pitch, y=sx.y_pitch, mode="markers", name="Sixes",
                                 marker=dict(color="#f0a500", size=7, symbol="diamond", line=dict(width=1, color="white"))))
        fig.update_layout(title="Delivery landing map: where balls pitch (wickets and sixes marked)",
                          xaxis_title="Pitch x (raw feed units)", yaxis_title="Pitch y (raw feed units)")
        txt = (f"{len(wk)} wickets and {len(sx)} sixes plotted from {len(d):,} tracked deliveries. "
               f"Average landing y: sixes {sx.y_pitch.mean():.0f}, wickets {wk.y_pitch.mean():.0f}, all balls {d.y_pitch.mean():.0f} "
               "(raw feed units), so sixes are hit off balls pitched at a noticeably different spot from the wicket balls.")
        return fig, txt
    block("6. Pitch map: landing spots", c6)

# ------------------------------------------------------------------ row 4 (full width, two charts)
l, r = st.columns(2)
with l:
    def c7():
        top = W.groupby("batter").runs.sum().sort_values(ascending=False).head(12).index
        t = W[W.batter.isin(top)].groupby(["batter", "zone"], observed=True).runs.sum().unstack(fill_value=0).reindex(columns=ZONE_ORDER, fill_value=0)
        pc = t.div(t.sum(axis=1), axis=0) * 100
        pc = pc.loc[top]
        fig = px.imshow(pc.round(0), text_auto=True, aspect="auto", color_continuous_scale="YlOrRd",
                        labels=dict(color="% of runs", x="", y=""), title="Hot-zone fingerprint of the top 12 run scorers")
        spread = (pc.max(axis=1) - pc.min(axis=1)).sort_values()
        txt = (f"{spread.index[0]} scored the most evenly around the ground (hardest to set a field for); "
               f"{spread.index[-1]} was most one-dimensional (max zone {pc.loc[spread.index[-1]].max():.0f}% of runs in {pc.loc[spread.index[-1]].idxmax()}).")
        return fig, txt
    block("7. Batter hot-zone fingerprints", c7, height=430)

with r:
    def c8():
        d = B.dropna(subset=["y_pitch"]).copy()
        d = d[d.legal_ball == 1]
        d["band"] = pd.qcut(d.y_pitch, 5, labels=["Band 1 (lowest y)", "Band 2", "Band 3", "Band 4", "Band 5 (highest y)"])
        t = d.groupby(["band", "bowler_group"], observed=True).agg(rpb=("batter_runs", "mean"), n=("batter_runs", "size")).reset_index()
        t["Runs per 6 balls"] = t.rpb * 6
        fig = px.bar(t, x="band", y="Runs per 6 balls", color="bowler_group", barmode="group", color_discrete_map=GROUP_COLORS,
                     labels={"band": "Landing band along the pitch (equal-sized groups)"}, title="Cost of length: runs per over by landing band")
        hi = t.sort_values("Runs per 6 balls").iloc[-1]
        lo = t.sort_values("Runs per 6 balls").iloc[0]
        txt = (f"The most expensive band is {hi.band} for {hi.bowler_group} ({hi['Runs per 6 balls']:.1f} runs/over); "
               f"cheapest is {lo.band} for {lo.bowler_group} ({lo['Runs per 6 balls']:.1f}). "
               "Direction of the y-axis is not documented in the feed; I treat it as a relative scale only.")
        return fig, txt
    block("8. The price of length", c8, height=430)
