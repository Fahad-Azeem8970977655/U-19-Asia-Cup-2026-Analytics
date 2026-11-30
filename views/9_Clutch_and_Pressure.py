import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS

D = page_setup("Clutch & Pressure", "🧊", "Who holds their nerve when the asking rate is high or wickets have fallen")
M, B, BT = D["matches"], D["balls"], D["batting"]

min_state = st.sidebar.slider("Min balls in EACH situation (player charts)", 10, 60, 25, step=5)

# ------------------------------------------------------------------ pressure flags
tgt = dict(zip(M.match_id, M.target))
f = B[B.ball_faced == 1].copy()
f["runs_before"] = f.team_score - f.total_runs
f["wk_before"] = f.team_wickets - f.is_wicket
f["legal_before"] = f.legal_idx - f.legal_ball
f["target"] = f.match_id.map(tgt)
f["req"] = np.where(f.innings == 2, (f.target - f.runs_before) / (300 - f.legal_before).clip(lower=1) * 6, np.nan)
f["p_chase"] = (f.innings == 2) & (f.req >= 7)
f["p_wk"] = (f.wk_before >= 4) & (f.over_no < 35)
f["pressure"] = f.p_chase | f.p_wk
f["ptype"] = np.select([f.p_chase, f.p_wk], ["Chasing 7+ an over", "Rebuilding: 4+ down before over 35"], default="Normal")
f["state"] = np.where(f.pressure, "Pressure", "Normal")

st.caption("Pressure = the ball is faced either while CHASING with a required rate of 7+ an over, or with 4+ wickets down before over 35 "
           "(a rebuild). Everything else is 'Normal'. Required rate uses the state before the ball.")

# ---------------------------------------------------------------- tournament level
sr = f.groupby("state").agg(n=("batter_runs", "size"), sr=("batter_runs", lambda s: s.mean() * 100),
                            wk=("is_wicket", lambda s: s.mean() * 100), dot=("bat_dot", lambda s: s.mean() * 100),
                            bd=("boundary", lambda s: s.mean() * 100))
tk = []
if {"Pressure", "Normal"} <= set(sr.index):
    tk.append(f"Strike rate falls from <b>{sr.loc['Normal', 'sr']:.0f}</b> to <b>{sr.loc['Pressure', 'sr']:.0f}</b> under pressure, "
              f"and the dismissal rate rises from {sr.loc['Normal', 'wk']:.1f} to {sr.loc['Pressure', 'wk']:.1f} per 100 balls.")
    tk.append(f"{f.pressure.mean() * 100:.0f}% of all balls faced came under pressure ({int(f.pressure.sum()):,} balls).")
takeaways(tk)

# per-batter state table
pb = f.groupby(["batter", "state"]).agg(n=("batter_runs", "size"), runs=("batter_runs", "sum"), out=("is_wicket", "sum")).reset_index()
pb["sr"] = pb.runs / pb.n * 100
w = pb.pivot(index="batter", columns="state", values=["n", "sr", "runs", "out"])
w.columns = [f"{a}_{b}" for a, b in w.columns]
W = w.dropna(subset=["n_Pressure", "n_Normal"])
W = W[(W.n_Pressure >= min_state) & (W.n_Normal >= min_state)].copy()
W["diff"] = W.sr_Pressure - W.sr_Normal
W = W.reset_index()

kpi_row([("🧊", "Balls under pressure", f"{f.pressure.mean() * 100:.0f}%", "Chasing 7+ an over, or 4+ wickets down before over 35"),
         ("🟦", "Strike rate: normal", f"{sr.loc['Normal', 'sr']:.0f}" if "Normal" in sr.index else "n/a"),
         ("🟥", "Strike rate: pressure", f"{sr.loc['Pressure', 'sr']:.0f}" if "Pressure" in sr.index else "n/a"),
         ("☝️", "Dismissals per 100: normal", f"{sr.loc['Normal', 'wk']:.1f}" if "Normal" in sr.index else "n/a"),
         ("☝️", "Dismissals per 100: pressure", f"{sr.loc['Pressure', 'wk']:.1f}" if "Pressure" in sr.index else "n/a"),
         ("🏏", "Batters compared", len(W), f"Batters with {min_state}+ balls in both situations")])

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        d = W.sort_values("diff")
        fig = go.Figure()
        for t in d.itertuples():
            fig.add_trace(go.Scatter(x=[t.sr_Normal, t.sr_Pressure], y=[t.batter, t.batter], mode="lines",
                                     line=dict(color="#ced4da", width=3), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=d.sr_Normal, y=d.batter, mode="markers", name="Normal", marker=dict(size=12, color="#1f6fd1"),
                                 hovertext=d.n_Normal.astype(int).astype(str) + " balls", hoverinfo="x+text"))
        fig.add_trace(go.Scatter(x=d.sr_Pressure, y=d.batter, mode="markers", name="Pressure", marker=dict(size=12, color="#e03131"),
                                 hovertext=d.n_Pressure.astype(int).astype(str) + " balls", hoverinfo="x+text"))
        fig.update_layout(title=f"Strike rate: normal vs pressure (min {min_state} balls in each)", xaxis_title="Strike rate")
        up = d.iloc[-1]
        dn = d.iloc[0]
        txt = (f"{len(d)} batters have enough balls in both situations. Biggest riser under pressure: {up.batter} "
               f"({up['diff']:+.0f} SR); biggest faller: {dn.batter} ({dn['diff']:+.0f}). "
               f"{int((d['diff'] > 0).sum())} of {len(d)} actually scored faster under pressure. Samples are small (25+ balls per state), so treat single names as hints.")
        return fig, txt
    block("1. Pressure vs normal: the dumbbell", c1, height=480)

with r:
    def c2():
        d = f[f.pressure].groupby(["batter", "ptype"]).batter_runs.sum().reset_index(name="runs")
        top = d.groupby("batter").runs.sum().sort_values(ascending=False).head(10).index
        order = d[d.batter.isin(top)].groupby("batter").runs.sum().sort_values().index.tolist()
        fig = px.bar(d[d.batter.isin(top)], x="runs", y="batter", color="ptype", orientation="h", barmode="stack",
                     category_orders={"batter": order},
                     color_discrete_map={"Chasing 7+ an over": "#e8590c", "Rebuilding: 4+ down before over 35": "#6f42c1"},
                     labels={"runs": "Runs scored under pressure", "batter": ""}, title="Most runs scored under pressure")
        t = order[-1]
        tot = int(d[d.batter == t].runs.sum())
        txt = f"{t} scored {tot} runs while his team was under pressure, the most of any batter."
        return fig, txt
    block("2. Runs under pressure", c2, height=480)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        t = f.groupby(["team", "state"]).agg(sr=("batter_runs", lambda s: s.mean() * 100), n=("batter_runs", "size")).reset_index()
        t["tm"] = t.team.map(short)
        fig = px.bar(t, x="tm", y="sr", color="state", barmode="group", color_discrete_map={"Normal": "#1f6fd1", "Pressure": "#e03131"},
                     hover_data=["n"], labels={"sr": "Team strike rate", "tm": ""}, title="Team strike rate: normal vs pressure")
        p = t.pivot(index="team", columns="state", values="sr").dropna()
        p["d"] = p.Pressure - p.Normal
        p = p.sort_values("d")
        txt = (f"{p.index[-1]} scored faster under pressure than otherwise ({p.d.iloc[-1]:+.0f} SR); "
               f"{p.index[0]} dropped the most ({p.d.iloc[0]:+.0f}).")
        return fig, txt
    block("3. Which team plays better under pressure?", c3)

with r:
    def c4():
        d = f[f.innings == 2].copy()
        d["bucket"] = pd.cut(d.req, [0, 4, 5, 6, 7, 8, 10, 100], labels=["<4", "4-5", "5-6", "6-7", "7-8", "8-10", "10+"])
        t = d.groupby("bucket", observed=True).agg(n=("batter_runs", "size"), rpb=("batter_runs", "mean"), wk=("is_wicket", lambda s: s.mean() * 100)).reset_index()
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=t.bucket.astype(str), y=t.wk, name="Wicket % per ball", marker_color="#e03131"), secondary_y=False)
        fig.add_trace(go.Scatter(x=t.bucket.astype(str), y=t.rpb, name="Runs per ball", mode="lines+markers", line=dict(color="#1f6fd1")), secondary_y=True)
        fig.update_layout(title="Chasing: what happens as the required rate climbs", xaxis_title="Required run rate")
        fig.update_yaxes(title_text="Wicket % per ball", secondary_y=False)
        fig.update_yaxes(title_text="Runs per ball", secondary_y=True)
        slow = t.sort_values("rpb").iloc[0]
        hi = t.iloc[-1]
        txt = (f"Scoring is slowest in the {slow.bucket} asking-rate band ({slow.rpb:.2f} runs/ball) and is {hi.rpb:.2f} in the {hi.bucket} band, "
               f"where the wicket rate is {hi.wk:.1f}% per ball vs {slow.wk:.1f}% in the slowest band.")
        return fig, txt
    block("4. The asking-rate curve", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        first = f.groupby(["match_id", "innings", "batter"]).first().reset_index()[["match_id", "innings", "batter", "wk_before", "over_no"]]
        e = first.merge(BT[["match_id", "innings", "name", "runs", "balls", "out", "team"]].rename(columns={"name": "batter"}),
                        on=["match_id", "innings", "batter"])
        e = e[e.wk_before >= 3]
        g = e.groupby("batter").agg(runs=("runs", "sum"), balls=("balls", "sum"), inns=("runs", "size")).reset_index()
        g["sr"] = g.runs / g.balls * 100
        g = g.sort_values("runs", ascending=False).head(10).sort_values("runs")
        fig = px.bar(g, x="runs", y="batter", orientation="h", color="sr", color_continuous_scale="YlOrRd", text="inns",
                     labels={"runs": "Runs in innings started with 3+ wickets down", "batter": "", "sr": "SR"},
                     title="Rescue acts: runs after walking in at 3+ down (label = innings)")
        t = g.iloc[-1]
        txt = (f"{t.batter} scored {int(t.runs)} runs from entries at 3+ wickets down (SR {t.sr:.0f}). "
               f"{len(e)} batter-innings in the tournament began in that situation.")
        return fig, txt
    block("5. Rescue acts", c5)

with r:
    def c6():
        f2 = f.copy()
        f2["nth_ball"] = f2.groupby(["match_id", "innings", "batter"]).cumcount() + 1
        fb = f2[f2.boundary == 1].groupby(["match_id", "innings", "batter"]).nth_ball.min().reset_index(name="first_bdry")
        top = BT.groupby("name").runs.sum().sort_values(ascending=False).head(16).index
        s = fb[fb.batter.isin(top)].groupby("batter").agg(med=("first_bdry", "median"), n=("first_bdry", "size")).reset_index()
        s = s[s.n >= 3].sort_values("med")
        fig = px.bar(s, x="med", y="batter", orientation="h", text="n", color="med", color_continuous_scale="Blues_r",
                     labels={"med": "Median balls faced before first boundary", "batter": ""},
                     title="Settling time: balls to the first boundary (label = innings)")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_yaxes(autorange="reversed")
        txt = (f"Quickest to find the rope: {s.iloc[0].batter} (median {s.iloc[0].med:.0f} balls); slowest: {s.iloc[-1].batter} ({s.iloc[-1].med:.0f}). "
               "Only innings that contained at least one boundary are counted.")
        return fig, txt
    block("6. Settling time", c6)

# ------------------------------------------------------------------ row 4 (full width)


def c7():
    def longest(a):
        best = cur = 0
        for v in a:
            cur = cur + 1 if v == 1 else 0
            best = max(best, cur)
        return best
    s = f.groupby(["match_id", "innings", "batter"]).bat_dot.apply(lambda a: longest(a.values)).reset_index(name="streak")
    s = s.merge(BT[["match_id", "innings", "name", "runs", "balls", "label", "team"]].rename(columns={"name": "batter"}),
                on=["match_id", "innings", "batter"])
    s = s.sort_values("streak", ascending=False).head(12).copy()
    s["lbl"] = s.batter + " (" + s.label + ")"
    s = s.sort_values("streak")
    fig = px.bar(s, x="streak", y="lbl", orientation="h", color="team", color_discrete_map=TEAM_COLORS,
                 text=s.apply(lambda x: f"{int(x.runs)} off {int(x.balls)}", axis=1),
                 labels={"streak": "Longest run of dot balls faced in one innings", "lbl": ""},
                 title="Strangled innings: longest dot-ball streaks (label = final score)")
    t = s.iloc[-1]
    txt = (f"Longest drought: {t.batter} faced {int(t.streak)} dots in a row in {t.label}. "
           f"Across the top 12, batters averaged {s.streak.mean():.1f} consecutive dots at their worst.")
    return fig, txt


block("7. Strangled innings", c7, height=450)
