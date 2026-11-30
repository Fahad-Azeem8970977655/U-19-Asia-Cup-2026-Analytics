import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS
from utils.winprob import fit_model, chase_curve

D = page_setup("Match Turning Points", "🔀", "A win-probability curve for every chase and the exact ball that swung it")
M, B = D["matches"], D["balls"]

model = fit_model(D["balls_all"])
C = chase_curve(B, M, model)
C = C.merge(M[["match_id", "label", "chase_win", "second_bat"]], on="match_id", how="left")
C["over_f"] = (C.legal_idx / 6)
C["event"] = np.select(
    [C.is_wicket == 1, C.is_six == 1, C.is_four == 1, (C.is_wide == 1) | (C.is_noball == 1), C.total_runs == 0],
    ["Wicket", "Six", "Four", "Wide / no-ball", "Dot ball"], default="1s, 2s and 3s")

st.caption(f"Model: expected runs still to come from (balls left, wickets in hand), learned from {model['n_innings']} first innings of this "
           "tournament, turned into a win chance for the chasing side. It is a transparent guide to the shape of a chase, not a calibrated forecast.")

# ---------------------------------------------------------- takeaways
tk = []
big = C.loc[C.dp.abs().idxmax()]
tk.append(f"Biggest single-ball swing: <b>{big.label}</b>, over {big.over_ball}: {abs(big.dp) * 100:.0f} percentage points "
          f"({big.batter} v {big.bowler}).")
ev = C.groupby("event").dp.apply(lambda s: s.abs().sum())
tk.append(f"Share of all win-probability movement: wickets <b>{ev.get('Wicket', 0) / ev.sum() * 100:.0f}%</b>, fours and sixes "
          f"<b>{(ev.get('Four', 0) + ev.get('Six', 0)) / ev.sum() * 100:.0f}%</b>.")
kpi_row([("🔀", "Chases analysed", len(M)), ("✅", "Chases won", f"{int(M.chase_win.sum())} ({M.chase_win.mean() * 100:.0f}%)"),
         ("💥", "Biggest one-ball swing", f"{abs(big.dp) * 100:.0f} pts"),
         ("☝️", "Share of swing from wickets", f"{ev.get('Wicket', 0) / ev.sum() * 100:.0f}%"),
         ("4️⃣", "Share from fours and sixes", f"{(ev.get('Four', 0) + ev.get('Six', 0)) / ev.sum() * 100:.0f}%")])
takeaways(tk)

# ------------------------------------------------------------------ row 1
sel = st.selectbox("Choose a chase", M.sort_values("match_no").apply(lambda r: f"{r.match_no}. {r.label}", axis=1).tolist(),
                   index=len(M) - 1)
mno = int(sel.split(".")[0])
mid = int(M[M.match_no == mno].match_id.iloc[0])


def c1():
    g = C[C.match_id == mid]
    r = M[M.match_id == mid].iloc[0]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g.over_f, y=g.p * 100, mode="lines", line=dict(color="#1b8a3c", width=3), name=f"{r.second_bat} win chance",
                             hovertext=g.batter + " v " + g.bowler, hoverinfo="text+y"))
    fig.add_hline(y=50, line_dash="dot")
    top = g.loc[g.dp.abs().nlargest(3).index]
    for t in top.itertuples():
        fig.add_trace(go.Scatter(x=[t.over_f], y=[t.p * 100], mode="markers+text", text=[f"{t.dp * 100:+.0f}"], textposition="top center",
                                 marker=dict(size=12, color="#e03131" if t.dp < 0 else "#1f6fd1"), showlegend=False,
                                 hovertext=[str(t.commentary)[:110]], hoverinfo="text"))
    wk = g[g.is_wicket == 1]
    fig.add_trace(go.Scatter(x=wk.over_f, y=wk.p * 100, mode="markers", name="Wicket", marker=dict(symbol="x", size=9, color="#000")))
    fig.update_layout(title=f"{r.label}: chasing side's win chance (labels = biggest swings, pts)",
                      xaxis_title="Over", yaxis_title="Win chance %", yaxis=dict(range=[0, 100]))
    t = top.iloc[0]
    txt = (f"Biggest swing: over {t.over_ball} ({t.dp * 100:+.0f} pts), {str(t.commentary)[:140]}. "
           f"Win chance started at {g.p_before.iloc[0] * 100:.0f}% and the chase {'succeeded' if r.chase_win else 'failed'}.")
    return fig, txt


block("1. Win-probability curve of the chosen match", c1, height=430)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c2():
        idx = C.groupby("match_id").dp.apply(lambda s: s.abs().idxmax())
        d = C.loc[idx.values].copy()
        d["swing"] = d.dp.abs() * 100
        d["Who gained"] = np.where(d.dp > 0, "Chasing side", "Defending side")
        d["lbl"] = d.label + " ov " + d.over_ball.astype(str)
        d = d.sort_values("swing")
        fig = px.bar(d, x="swing", y="lbl", color="Who gained", orientation="h", text=d.event,
                     color_discrete_map={"Chasing side": "#1b8a3c", "Defending side": "#e03131"},
                     labels={"swing": "Win-probability swing (points)", "lbl": ""}, title="The single biggest ball of every match")
        t = d.iloc[-1]
        n_w = int((d.event == "Wicket").sum())
        txt = (f"Biggest of all: {t.label} ({t.swing:.0f} pts, a {t.event.lower()}). {n_w} of {len(d)} matches had a wicket as their biggest swing; "
               f"the rest turned on boundaries or other events.")
        return fig, txt
    block("2. Match-defining moments", c2, height=470)

with r:
    def c3():
        d = C.groupby("event").agg(avg=("dp", "mean"), n=("dp", "size")).reset_index()
        d["avg_pts"] = d.avg * 100
        d = d.sort_values("avg_pts")
        fig = px.bar(d, x="event", y="avg_pts", color="avg_pts", color_continuous_scale="RdYlGn", text=d.avg_pts.round(2),
                     hover_data=["n"], labels={"avg_pts": "Average change in chasing side's win chance (points)", "event": ""},
                     title="What an average ball of each type is worth")
        fig.update_layout(coloraxis_showscale=False)
        w = d[d.event == "Wicket"].avg_pts.iloc[0]
        s = d[d.event == "Six"].avg_pts.iloc[0]
        txt = (f"An average wicket costs the chasing side {abs(w):.1f} points of win chance; an average six adds {s:.1f}. "
               f"Wicket impact is about {abs(w) / max(s, 0.01):.1f}x a six.")
        return fig, txt
    block("3. The currency of a chase", c3, height=470)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c4():
        d = C.groupby("batter").dp.sum().sort_values(ascending=False) * 100
        top = pd.concat([d.head(7), d.tail(3)]).reset_index()
        top.columns = ["Batter", "pts"]
        top = top.sort_values("pts")
        fig = px.bar(top, x="pts", y="Batter", orientation="h", color="pts", color_continuous_scale="RdYlGn",
                     labels={"pts": "Net win-probability points added", "Batter": ""}, title="Chasing batters: win probability added")
        fig.update_layout(coloraxis_showscale=False)
        txt = (f"{top.iloc[-1].Batter} added the most win probability while chasing ({top.iloc[-1].pts:+.0f} pts); "
               f"{top.iloc[0].Batter} lost the most ({top.iloc[0].pts:+.0f}). Totals depend on how hard the chases were that each batter faced.")
        return fig, txt
    block("4. Batters who moved the chase", c4, height=430)

with r:
    def c5():
        d = (-C.groupby("bowler").dp.sum().sort_values() * 100)
        top = pd.concat([d.sort_values(ascending=False).head(7), d.sort_values().head(3)]).reset_index()
        top.columns = ["Bowler", "pts"]
        top = top.sort_values("pts")
        fig = px.bar(top, x="pts", y="Bowler", orientation="h", color="pts", color_continuous_scale="RdYlGn",
                     labels={"pts": "Win-probability points taken from the chasing side", "Bowler": ""},
                     title="Defending bowlers: win probability taken")
        fig.update_layout(coloraxis_showscale=False)
        txt = (f"{top.iloc[-1].Bowler} did the most to defend ({top.iloc[-1].pts:+.0f} pts); "
               f"{top.iloc[0].Bowler} was the most costly ({top.iloc[0].pts:+.0f}).")
        return fig, txt
    block("5. Bowlers who closed the chase", c5, height=430)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c6():
        d = C[(C.legal_idx % 6 == 0) & (C.legal_ball == 1)].drop_duplicates(["match_id", "legal_idx"]).copy()
        d["Result"] = np.where(d.chase_win, "Chase succeeded", "Chase failed")
        fig = px.line(d, x="over_f", y=d.p * 100, color="Result", line_group="label", hover_name="label",
                      color_discrete_map={"Chase succeeded": "#1b8a3c", "Chase failed": "#e03131"},
                      labels={"over_f": "Over", "y": "Win chance %"}, title="All chases together: when did the result separate?")
        fig.update_layout(yaxis=dict(range=[0, 100]))
        wmean = d[(d.over_f == 10) & d.chase_win].p.mean() * 100
        lmean = d[(d.over_f == 10) & ~d.chase_win].p.mean() * 100
        txt = (f"By over 10 the eventual winners already averaged a {wmean:.0f}% win chance vs {lmean:.0f}% for the eventual losers "
               "(chases that finished early stop at their end).")
        return fig, txt
    block("6. The panorama of every chase", c6, height=430)

with r:
    def c7():
        rows = []
        for (mid_, lab, res), g in C.groupby(["match_id", "label", "chase_win"]):
            o = g[(g.legal_ball == 1)].copy()
            inside = ((o.p > 0.1) & (o.p < 0.9)).values
            last_open = np.where(inside)[0]
            dec = o.over_f.iloc[last_open[-1]] if len(last_open) else 0
            rows.append((lab, "Chase succeeded" if res else "Chase failed", dec))
        d = pd.DataFrame(rows, columns=["label", "Result", "over"]).sort_values("over")
        fig = px.bar(d, x="over", y="label", color="Result", orientation="h",
                     color_discrete_map={"Chase succeeded": "#1b8a3c", "Chase failed": "#e03131"},
                     labels={"over": "Over after which the result was never in doubt again (win chance outside 10-90%)", "label": ""},
                     title="When was each chase decided?")
        med = d.over.median()
        late = d.sort_values("over").iloc[-1]
        txt = (f"The median chase was effectively decided by over {med:.0f}. The longest-running contest was {late.label} (open until over {late.over:.0f}).")
        return fig, txt
    block("7. The moment each chase was decided", c7, height=470)
