import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, GROUP_COLORS, TEAM_COLORS, short
from utils.labels import declutter_labels

D = page_setup("Matchups & Players", "⚔️", "Batter vs bowler duels, hand and style effects, and player comparison")
B, P, W, SQ, PL = D["balls"], D["bat_tot"], D["bowl_tot"], D["squads"], D["players"]

role_map = dict(zip(PL.player_id, PL.role))

# ------------------------------------------------------------- duel table
duel = B.groupby(["batter", "bowler"]).agg(runs=("batter_runs", "sum"), balls=("ball_faced", "sum"),
                                          wk=("bowler_wicket", "sum"), fours=("is_four", "sum"), sixes=("is_six", "sum")).reset_index()
duel["sr"] = duel.runs / duel.balls.replace(0, np.nan) * 100

_f = B[B.ball_faced == 1]
_sr = lambda d: f"{d.batter_runs.mean() * 100:.0f}"
_pair = duel.sort_values(["wk", "balls"], ascending=[False, True]).iloc[0]
kpi_row([("⚔️", "Batter-bowler pairs", f"{len(duel):,}"),
         ("🅻", "Left-hand SR", _sr(_f[_f.hand == "L"])), ("🆁", "Right-hand SR", _sr(_f[_f.hand == "R"])),
         ("💨", "SR vs pace", _sr(_f[_f.bowler_group == "Pace"])), ("🌀", "SR vs spin", _sr(_f[_f.bowler_group == "Spin"])),
         ("🎯", "Repeat-dismissal record", f"{int(_pair.wk)}x: {_pair.bowler} to {_pair.batter}")])

# ------------------------------------------------------------- takeaways
tk = []
dd = duel[duel.balls >= 12].sort_values("sr")
if len(dd):
    tk.append(f"Biggest bully (min 12 balls): <b>{dd.iloc[-1].batter}</b> scored at {dd.iloc[-1].sr:.0f} against <b>{dd.iloc[-1].bowler}</b>. "
              f"Toughest to score against: {dd.iloc[0].bowler} vs {dd.iloc[0].batter} (SR {dd.iloc[0].sr:.0f}).")
bunny = duel.sort_values(["wk", "balls"], ascending=[False, True]).iloc[0]
tk.append(f"Most repeated dismissal: <b>{bunny.bowler}</b> got <b>{bunny.batter}</b> out {int(bunny.wk)} time(s) in {int(bunny.balls)} balls.")
hands = B[B.ball_faced == 1].groupby("hand").agg(r=("batter_runs", "sum"), n=("batter_runs", "size"))
if len(hands) == 2:
    sr = (hands.r / hands.n * 100).round(0)
    tk.append(f"Left-handers scored at {sr.get('L', 0):.0f} vs {sr.get('R', 0):.0f} for right-handers.")
takeaways(tk)

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        bb = B[B.ball_faced == 1].groupby("batter").size().sort_values(ascending=False).head(10).index
        bo = B[B.legal_ball == 1].groupby("bowler").size().sort_values(ascending=False).head(10).index
        sub = duel[duel.batter.isin(bb) & duel.bowler.isin(bo)]
        piv = sub.pivot(index="batter", columns="bowler", values="sr")
        cnt = sub.pivot(index="batter", columns="bowler", values="balls")
        piv = piv.where(cnt >= 6)
        fig = px.imshow(piv.round(0), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn",
                        labels=dict(color="Strike rate", x="Bowler", y="Batter"),
                        title="Batter vs bowler strike rate (6+ balls, top 10 each side)")
        s = sub[sub.balls >= 6].sort_values("sr")
        txt = (f"Lowest strike rate in the grid: {s.iloc[0].batter} v {s.iloc[0].bowler} ({s.iloc[0].sr:.0f}). "
               f"Highest: {s.iloc[-1].batter} v {s.iloc[-1].bowler} ({s.iloc[-1].sr:.0f}). Blank cells = too few balls to say anything.") if len(s) else ""
        return fig, txt
    block("1. Duel heatmap", c1, height=430)

with r:
    def c2():
        d = duel[duel.wk >= 1].sort_values(["wk", "balls"], ascending=[False, True]).head(10).copy()
        d["pair"] = d.bowler + " to " + d.batter
        d = d.sort_values("wk")
        fig = px.bar(d, x="wk", y="pair", orientation="h", color="sr", color_continuous_scale="RdYlGn",
                     text=d.apply(lambda x: f"{int(x.runs)} off {int(x.balls)}", axis=1),
                     labels={"wk": "Times dismissed", "pair": "", "sr": "SR"}, title="Repeat offenders: most dismissals of the same batter")
        t = d.iloc[-1]
        txt = (f"{t.pair} is the standout ({int(t.wk)} dismissal(s), {int(t.runs)} off {int(t.balls)}). "
               "Colour is the batter's strike rate in that duel: green = he scored fast before falling, red = the bowler was on top throughout.")
        return fig, txt
    block("2. Repeat offenders", c2, height=430)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        d = B[(B.ball_faced == 1)].dropna(subset=["hand", "bowler_group"])
        t = d.groupby(["bowler_group", "hand"]).agg(runs=("batter_runs", "sum"), balls=("ball_faced", "sum"),
                                                    bd=("boundary", "sum"), wk=("bowler_wicket", "sum")).reset_index()
        t["Strike rate"] = t.runs / t.balls * 100
        t["Boundary %"] = t.bd / t.balls * 100
        t["Wickets per 100 balls"] = t.wk / t.balls * 100
        t["Hand"] = t.hand.map({"L": "Left-hand", "R": "Right-hand"})
        long = t.melt(id_vars=["bowler_group", "Hand"], value_vars=["Strike rate", "Boundary %", "Wickets per 100 balls"],
                      var_name="Metric", value_name="Value")
        fig = px.bar(long, x="bowler_group", y="Value", color="Hand", barmode="group", facet_col="Metric",
                     color_discrete_map={"Left-hand": "#e8590c", "Right-hand": "#1f6fd1"},
                     labels={"bowler_group": ""}, title="Left-hand vs right-hand batters against pace and spin")
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        sp = t[t.bowler_group == "Spin"].set_index("hand")
        txt = (f"Against spin, left-handers strike at {sp.loc['L', 'Strike rate']:.0f} vs {sp.loc['R', 'Strike rate']:.0f} for right-handers. "
               f"Wicket rate vs spin: L {sp.loc['L', 'Wickets per 100 balls']:.1f} / R {sp.loc['R', 'Wickets per 100 balls']:.1f} per 100 balls.")
        return fig, txt
    block("3. Handedness vs bowler type", c3)

with r:
    def c4():
        d = B[B.ball_faced == 1].dropna(subset=["bowler_group"])
        top = d.groupby("batter").size().sort_values(ascending=False).head(14).index
        t = d[d.batter.isin(top)].groupby(["batter", "bowler_group"]).agg(runs=("batter_runs", "sum"), balls=("ball_faced", "sum")).reset_index()
        t["sr"] = t.runs / t.balls * 100
        piv = t.pivot(index="batter", columns="bowler_group", values="sr").dropna()
        piv["gap"] = piv["Spin"] - piv["Pace"]
        piv = piv.sort_values("gap")
        fig = go.Figure()
        for nm, row in piv.iterrows():
            fig.add_trace(go.Scatter(x=[row.Pace, row.Spin], y=[nm, nm], mode="lines", line=dict(color="#ced4da", width=3),
                                     showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=piv.Pace, y=piv.index, mode="markers", name="vs Pace", marker=dict(color=GROUP_COLORS["Pace"], size=12)))
        fig.add_trace(go.Scatter(x=piv.Spin, y=piv.index, mode="markers", name="vs Spin", marker=dict(color=GROUP_COLORS["Spin"], size=12)))
        fig.update_layout(title="Pace vs spin strike rate: the 14 most-used batters", xaxis_title="Strike rate")
        txt = (f"Biggest spin-hitter: {piv.index[-1]} (strike rate {piv.gap.iloc[-1]:+.0f} vs spin compared with pace). "
               f"Most pace-reliant: {piv.index[0]} ({piv.gap.iloc[0]:+.0f}). Gaps built on a few dozen balls are noisy, so treat the widest ones with care.")
        return fig, txt
    block("4. Pace vs spin: the preference gap", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        st_ = SQ.dropna(subset=["bowling_style"]).groupby("player_id").bowling_style.agg(lambda s: s.mode().iat[0])
        d = W.copy()
        d["style"] = d.player_id.map(st_).fillna("Unknown")
        d["style"] = d["style"].str.replace("Knuckleball", "(style not specified)", regex=False)
        t = d.groupby("style").agg(balls=("balls", "sum"), runs=("runs", "sum"), wkts=("wkts", "sum"), dots=("dots", "sum"), n=("name", "nunique")).reset_index()
        t = t[t.balls >= 60]
        t["econ"] = t.runs / (t.balls / 6)
        t["dot_pct"] = t.dots / t.balls * 100
        t = t.reset_index(drop=True)
        t["lab"] = (t["style"].str.replace("Right Arm", "RA", regex=False).str.replace("Left Arm", "LA", regex=False)
                    .str.replace("Spinner", "Spin", regex=False).str.replace("Orthodox", "Orth", regex=False)
                    .str.replace("(style not specified)", "Unspecified", regex=False))
        fig = px.scatter(t, x="econ", y="dot_pct", size="balls", color="wkts", color_continuous_scale="Reds",
                         hover_name="style", labels={"econ": "Economy", "dot_pct": "Dot-ball %", "wkts": "Wickets"},
                         title="Bowling styles: economy, dot balls and wickets (bubble = balls bowled)", size_max=18)
        fig.update_traces(marker=dict(line=dict(color="#495057", width=0.6)))
        declutter_labels(fig, t, "econ", "dot_pct", "lab", size="balls", plot_w=340, plot_h=280, size_max=18)
        best = t.sort_values("econ").iloc[0]
        wk = t.sort_values("wkts").iloc[-1]
        txt = (f"{best['style']} was cheapest ({best.econ:.2f} an over); {wk['style']} took the most wickets ({int(wk.wkts)}). "
               "'(style not specified)' groups bowlers the feed lists with a placeholder style. RA = right arm, LA = left arm; hover a bubble for the full name.")
        return fig, txt
    block("5. Which bowling style works?", c5)

with r:
    def c6():
        pr = P.copy()
        pr["role"] = pr.player_id.map(role_map)
        wr = W.copy()
        wr["role"] = wr.player_id.map(role_map)
        a = pr.groupby("role").runs.sum()
        b = wr.groupby("role").wkts.sum()
        t = pd.DataFrame({"Share of runs %": a / a.sum() * 100, "Share of wickets %": b / b.sum() * 100}).fillna(0).reset_index()
        long = t.melt(id_vars="role", var_name="Contribution", value_name="Share")
        fig = px.bar(long, x="role", y="Share", color="Contribution", barmode="group", text=long.Share.round(0).astype(int).astype(str) + "%",
                     color_discrete_sequence=["#1b8a3c", "#e03131"], labels={"role": ""}, title="Who delivers? Contribution by player role")
        ar = t[t.role == "All Rounder"]
        txt = (f"All-rounders produced {ar['Share of runs %'].iloc[0]:.0f}% of the runs and {ar['Share of wickets %'].iloc[0]:.0f}% of the wickets. "
               "Role labels come from the squad list; some 'bowlers' scored runs and some 'batters' bowled." if len(ar) else "")
        return fig, txt
    block("6. Role contribution", c6)

# ------------------------------------------------------------------ row 4 (full width)
st.markdown("##### 7. Player comparison")
pool = P[P.balls >= 30].sort_values("runs", ascending=False)
names = pool["name"].tolist()
if len(names) >= 2:
    c1_, c2_ = st.columns(2)
    p1 = c1_.selectbox("Player A", names, index=0)
    p2 = c2_.selectbox("Player B", names, index=1)

    def c7():
        m = pool.copy()
        m["avg_adj"] = m.runs / m.outs.clip(lower=1)
        cols = {"runs": "Runs", "sr": "Strike rate", "avg_adj": "Runs per dismissal", "bdry_pct": "Boundary %",
                "rotation_pct": "Strike rotation %", "dot_pct": "Dot-ball control"}
        pct = pd.DataFrame(index=m.index)
        for k in cols:
            pct[k] = m[k].rank(pct=True) * 100
        pct["dot_pct"] = 100 - pct["dot_pct"] + 100 / len(m)          # fewer dots = better
        m_idx = m.set_index("name")
        pct.index = m["name"]
        fig = go.Figure()
        for nm, col in [(p1, "#1f6fd1"), (p2, "#e8590c")]:
            vals = pct.loc[nm, list(cols)].astype(float).tolist()
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=list(cols.values()) + [list(cols.values())[0]], fill="toself",
                                          name=nm, line=dict(color=col), opacity=0.55))
        fig.update_layout(title=f"{p1} vs {p2}: percentile among {len(m)} batters (100 = best)",
                          polar=dict(radialaxis=dict(range=[0, 100], visible=True)))
        a, b2 = m_idx.loc[p1], m_idx.loc[p2]
        txt = (f"{p1}: {int(a.runs)} runs, SR {a.sr:.0f}, {a.bdry_pct:.0f}% boundaries. {p2}: {int(b2.runs)} runs, SR {b2.sr:.0f}, "
               f"{b2.bdry_pct:.0f}% boundaries. Percentiles are relative to batters who faced 30+ balls.")
        return fig, txt
    block("Radar comparison", c7, height=480)
else:
    st.info("Need at least two batters with 30+ balls for the comparison.")