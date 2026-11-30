import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.common import kpi_row, page_setup, block, takeaways, TEAM_COLORS, PHASE_COLORS, GROUP_COLORS, short

D = page_setup("Match Centre", "📋", "Pick any match and see how it was won, over by over")
M, B, I, BT, BW, PT, W = D["matches"], D["balls"], D["innings"], D["batting"], D["bowling"], D["partnerships"], D["wagon"]

M = M.sort_values("match_no")
labels = (M.match_no.astype(str) + ". " + M.label).tolist()
sel = st.selectbox("Choose a match", labels, index=len(labels) - 1)
row = M.iloc[labels.index(sel)]
mid = row.match_id

b = B[B.match_id == mid]
inn = I[I.match_id == mid].sort_values("innings")
bt = BT[BT.match_id == mid]
bw = BW[BW.match_id == mid]
pt = PT[PT.match_id == mid]
w = W[W.match_id == mid].copy()
teams = inn.team.tolist()
colors = {t: TEAM_COLORS.get(t, "#555") for t in teams}

# ----------------------------------------------------------------- header
kpi_row([("🏆", "Result", row.result.replace("  ", " ")), ("🪙", "Toss", f"{short(row.toss_winner)} chose to {row.toss_decision.lower()}"),
         ("⭐", "Player of the match", row.pom), ("🏟️", "Ground", f"{row.ground.split(',')[0]} | {row.date:%d %b}")])

tk = []
for r_ in inn.itertuples():
    tk.append(f"{r_.team}: <b>{int(r_.runs)}/{int(r_.wkts)}</b> in {r_.overs} overs ({r_.rr:.2f}), "
              f"{r_.dot_pct:.0f}% dots, {int(r_.fours)} fours and {int(r_.sixes)} sixes.")
tk.append(f"Winning cushion: <b>{row.cushion:.0f}%</b> ({'chase' if row.chase_win else 'defence'}); "
          f"{'a genuinely close finish.' if row.close else 'not a close finish.'}")
takeaways(tk)

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        fig = go.Figure()
        notes = []
        for r_ in inn.itertuples():
            g = b[b.innings == r_.innings]
            o = g.groupby("over").agg(runs=("total_runs", "sum"), wk=("is_wicket", "sum")).reset_index()
            o["cum"] = o.runs.cumsum()
            o = pd.concat([pd.DataFrame({"over": [0], "runs": [0], "wk": [0], "cum": [0]}), o])
            fig.add_trace(go.Scatter(x=o.over, y=o.cum, mode="lines", name=r_.team, line=dict(color=colors[r_.team], width=3)))
            wk = o[o.wk > 0]
            fig.add_trace(go.Scatter(x=wk.over, y=wk.cum, mode="markers", name=f"{short(r_.team)} wickets",
                                     marker=dict(color=colors[r_.team], size=9, symbol="x", line=dict(width=2, color="#000")),
                                     showlegend=False, hovertext=wk.wk.astype(int).astype(str) + " wkt(s)"))
            notes.append(f"{short(r_.team)} {int(o.cum.iloc[-1])}")
        fig.update_layout(title="Worm chart: cumulative runs (x = wickets)", xaxis_title="Over", yaxis_title="Runs")
        a, b2 = inn.iloc[0], inn.iloc[1]
        at20 = [b[(b.innings == k) & (b.over <= 20)].total_runs.sum() for k in (1, 2)]
        txt = (f"After 20 overs: {short(a.team)} {at20[0]} vs {short(b2.team)} {at20[1]} "
               f"(both innings: {', '.join(notes)} at the end).")
        return fig, txt
    block("1. Worm chart", c1)

with r:
    def c2():
        fig = make_subplots(rows=1, cols=len(inn), subplot_titles=[t for t in inn.team], shared_yaxes=True)
        for i, r_ in enumerate(inn.itertuples(), start=1):
            g = b[b.innings == r_.innings]
            o = g.groupby("over").agg(runs=("total_runs", "sum"), wk=("is_wicket", "sum")).reset_index()
            fig.add_trace(go.Bar(x=o.over, y=o.runs, marker_color=colors[r_.team], showlegend=False), row=1, col=i)
            wk = o[o.wk > 0]
            fig.add_trace(go.Scatter(x=wk.over, y=wk.runs + 0.6, mode="markers+text", text=["W"] * len(wk), textposition="top center",
                                     marker=dict(color="#e03131", size=1), showlegend=False), row=1, col=i)
        fig.update_layout(title="Manhattan: runs per over (W = wicket in that over)")
        best = b.groupby(["innings", "over"]).total_runs.sum().sort_values(ascending=False)
        (k, ov), rv = best.index[0], best.iloc[0]
        txt = f"Biggest over of the match: over {ov} of innings {k} ({int(rv)} runs)."
        return fig, txt
    block("2. Manhattan chart", c2)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        g = b[b.innings == 2].sort_values("legal_idx") if "legal_idx" in b else b[b.innings == 2]
        g = g[g.legal_ball == 1]
        target = row.target
        d = pd.DataFrame({"idx": g.legal_idx.values, "cum": g.total_runs.cumsum().values})
        d = d[d.idx % 6 == 0]
        d["over"] = d.idx // 6
        d["Current run rate"] = d.cum / d.idx * 6
        d["Required run rate"] = (target - d.cum) / (300 - d.idx).replace(0, np.nan) * 6
        d = d[(d.cum < target) & (d.idx < 300)].dropna(subset=["Required run rate"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.over, y=d["Current run rate"], name="Current run rate", line=dict(color="#1b8a3c", width=3)))
        fig.add_trace(go.Scatter(x=d.over, y=d["Required run rate"], name="Required run rate", line=dict(color="#e03131", width=3, dash="dash")))
        fig.update_layout(title=f"Chase: current vs required run rate (target {int(target)})", xaxis_title="Over", yaxis_title="Runs per over")
        peak = d.sort_values("Required run rate").iloc[-1]
        txt = (f"The asking rate peaked at {peak['Required run rate']:.1f} in over {int(peak.over)}; "
               f"the chasing side finished {'successfully' if row.chase_win else 'short'}.")
        return fig, txt
    block("3. Chase pressure", c3)

with r:
    def c4():
        d = bt.sort_values(["innings", "batting_pos"]).copy()
        d["txt"] = d.runs.astype(str) + " (" + d.balls.astype(str) + ")"
        d["Dismissal"] = d.kind
        fig = px.bar(d, x="runs", y="name", color="team", orientation="h", text="txt", color_discrete_map=TEAM_COLORS,
                     hover_data=["sr", "fours", "sixes", "Dismissal"], labels={"runs": "Runs", "name": ""},
                     title="Batting scorecard (runs and balls)")
        fig.update_yaxes(autorange="reversed")
        top = d.sort_values("runs").iloc[-1]
        txt = f"Top score: {top['name']} {int(top.runs)} off {int(top.balls)} (SR {top.sr:.0f})."
        return fig, txt
    block("4. Batting scorecard", c4, height=520)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        d = bw.copy()
        d["econ"] = d.runs / (d.legal_balls / 6).replace(0, np.nan)
        d["fig"] = d.wickets.astype(int).astype(str) + "/" + d.runs.astype(str)
        d = d.sort_values(["innings", "econ"])
        fig = px.bar(d, x="name", y="econ", color="group", text="fig", color_discrete_map=GROUP_COLORS,
                     hover_data=["overs", "maidens", "dots"], labels={"econ": "Economy", "name": ""},
                     title="Bowling figures: economy (label = wickets/runs)")
        best = d.sort_values("wickets").iloc[-1]
        cheap = d[d.legal_balls >= 24].sort_values("econ").iloc[0]
        txt = (f"Best figures: {best['name']} {best.fig} ({best.overs} overs). Tightest spell (4+ overs): {cheap['name']} at {cheap.econ:.2f}.")
        return fig, txt
    block("5. Bowling figures", c5, height=420)

with r:
    def c6():
        d = pt.sort_values(["innings", "pair"]).copy()
        d["Status"] = np.where(d.broken, "Ended by wicket", "Unbroken")
        d["Stand"] = d.team.map(short) + " W" + d.pair.astype(str)
        fig = px.bar(d, x="Stand", y="total", color="team", pattern_shape="Status", color_discrete_map=TEAM_COLORS,
                     hover_data=["pair_name", "balls"], text="total", labels={"total": "Runs", "Stand": ""},
                     title="Partnerships in order of wicket")
        big = d.sort_values("total").iloc[-1]
        txt = f"Biggest stand: {big.pair_name} ({int(big.total)} off {int(big.balls)}). Hatched bars were not broken before the innings ended."
        return fig, txt
    block("6. Partnership ladder", c6, height=420)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        t = b.groupby(["team", "phase"], observed=True).agg(runs=("total_runs", "sum"), wk=("is_wicket", "sum"), balls=("legal_ball", "sum")).reset_index()
        t["rr"] = t.runs / t.balls.replace(0, np.nan) * 6
        t = t[t.balls > 0]
        fig = px.bar(t, x="phase", y="rr", color="team", barmode="group", color_discrete_map=TEAM_COLORS,
                     text=t.apply(lambda x: f"{x.rr:.1f} | {int(x.wk)}w", axis=1), category_orders={"phase": ["Powerplay", "Middle", "Death"]},
                     labels={"rr": "Run rate", "phase": ""}, title="Phase battle: run rate | wickets lost")
        txt = "Compare bar heights within each phase: the side with the taller bar and shorter 'w' label won that phase."
        return fig, txt
    block("7. Phase battle", c7, height=420)

with r:
    def c8():
        w["xm"] = np.where(w.bat_type == "L", -w.x, w.x)
        fig = go.Figure()
        th = np.linspace(0, 2 * np.pi, 100)
        fig.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#adb5bd", dash="dot"), hoverinfo="skip", showlegend=False))
        for tm in teams:
            s = w[w.team == tm]
            fig.add_trace(go.Scatter(x=s.xm, y=s.y, mode="markers", name=tm, marker=dict(color=colors[tm], size=np.where(s.runs >= 4, 11, 6), opacity=0.8),
                                     hovertext=s.batter + " (" + s.runs.astype(str) + ")", hoverinfo="text"))
        fig.update_xaxes(visible=False, range=[-1.5, 1.5], scaleanchor="y", scaleratio=1)
        fig.update_yaxes(visible=False, range=[-1.5, 1.6])
        fig.update_layout(title="Match wagon wheel (large dots = boundaries)")
        z = w.groupby("zone").runs.sum().sort_values(ascending=False)
        txt = f"{z.index[0]} was the busiest scoring zone ({int(z.iloc[0])} runs)." if len(z) else "No direction data for this match."
        return fig, txt
    block("8. Match wagon wheel", c8, height=420)
