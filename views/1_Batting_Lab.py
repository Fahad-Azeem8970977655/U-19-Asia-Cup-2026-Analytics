import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.common import kpi_row, page_setup, block, takeaways, TEAM_COLORS, short

D = page_setup("Batting Lab", "🏏", "Who scores, how they score, and what the scorecard hides")
P, BT, I = D["bat_tot"], D["batting"], D["innings"]

min_balls = st.sidebar.slider("Min balls faced (player charts)", 20, 150, 60, step=10)
Q = P[P.balls >= min_balls].copy()
Q["avg_adj"] = Q.runs / Q.outs.clip(lower=1)

_t = P.sort_values("runs", ascending=False).iloc[0]
kpi_row([("🏏", "Runs off the bat", f"{int(P.runs.sum()):,}"), ("⭐", "Top scorer", f"{_t['name']} ({int(_t.runs)})"),
         ("⚡", "Strike rate", f"{P.runs.sum() / P.balls.sum() * 100:.1f}"),
         ("💯", "Innings of 50+", f"{int((BT.runs >= 50).sum())}", "Includes hundreds"),
         ("💥", "Sixes", int(P.sixes.sum())), ("🎯", "Runs from boundaries", f"{P.boundary_runs.sum() / P.runs.sum() * 100:.0f}%")])

# ---------------------------------------------------------------- takeaways
tk = []
top = P.sort_values("runs", ascending=False).head(1)
if len(top):
    r = top.iloc[0]
    tk.append(f"<b>{r['name']}</b> scored {int(r.runs)} runs, and {r.bdry_share:.0f}% of them came from boundaries.")
if len(Q):
    anchor = Q.sort_values("dot_pct").iloc[0]
    tk.append(f"Fewest dot balls (min {min_balls} balls): <b>{anchor['name']}</b> at {anchor.dot_pct:.0f}% "
              f"(tournament average {P.dots.sum() / P.balls.sum() * 100:.0f}%).")
conv = (BT.runs >= 50).sum() / max((BT.runs >= 30).sum(), 1) * 100
tk.append(f"Of every 100 batters who reached 30, <b>{conv:.0f}</b> went on to 50.")
takeaways(tk)

# ---------------------------------------------------------------- row 1
l, r = st.columns(2)
with l:
    def c1():
        d = P.sort_values("runs", ascending=False).head(12).sort_values("runs")
        d["running"] = d.runs - d.boundary_runs
        fig = go.Figure()
        fig.add_trace(go.Bar(y=d["name"], x=d.running, name="Ran (1s, 2s, 3s)", orientation="h", marker_color="#1f6fd1"))
        fig.add_trace(go.Bar(y=d["name"], x=d.boundary_runs, name="Boundaries (4s, 6s)", orientation="h", marker_color="#e8590c"))
        fig.update_layout(barmode="stack", title="Top 12 run scorers: where the runs came from", xaxis_title="Runs")
        hi = d.sort_values("bdry_share").iloc[-1]
        lo = d.sort_values("bdry_share").iloc[0]
        txt = (f"{hi['name']} earned {hi.bdry_share:.0f}% of his runs in boundaries; {lo['name']} only {lo.bdry_share:.0f}%. "
               "Same run tally, very different risk profile.")
        return fig, txt
    block("1. Boundary dependence: hit it or run it?", c1, height=420)

with r:
    def c2():
        fig = px.scatter(Q, x="sr", y="avg_adj", size="runs", color="team", color_discrete_map=TEAM_COLORS,
                         hover_name="name", labels={"sr": "Strike rate", "avg_adj": "Runs per dismissal"},
                         title=f"Anchor vs aggressor (min {min_balls} balls)")
        fig.add_vline(x=Q.sr.median(), line_dash="dot")
        fig.add_hline(y=Q.avg_adj.median(), line_dash="dot")
        elite = Q[(Q.sr > Q.sr.median()) & (Q.avg_adj > Q.avg_adj.median())].sort_values("runs", ascending=False)
        txt = ("Top-right (fast and durable): " + ", ".join(elite["name"].head(4)) +
               ". Not-out innings are counted as one dismissal-free run, so averages are not inflated to infinity.")
        return fig, txt
    block("2. Anchors and aggressors", c2, height=420)

# ---------------------------------------------------------------- row 2
l, r = st.columns(2)
with l:
    def c3():
        fig = px.scatter(Q, x="dot_pct", y="bdry_pct", size="balls", color="team", color_discrete_map=TEAM_COLORS,
                         hover_name="name", labels={"dot_pct": "Dot-ball %", "bdry_pct": "Boundary % of balls"},
                         title="Pressure absorbers vs pressure releasers")
        fig.add_vline(x=Q.dot_pct.median(), line_dash="dot")
        fig.add_hline(y=Q.bdry_pct.median(), line_dash="dot")
        eff = Q[(Q.dot_pct < Q.dot_pct.median()) & (Q.bdry_pct > Q.bdry_pct.median())]
        txt = (f"{len(eff)} of {len(Q)} batters beat the median on both low dots and high boundary rate: "
               + ", ".join(eff.sort_values("runs", ascending=False)["name"].head(4)) + ".")
        return fig, txt
    block("3. Dot-ball burden vs boundary power", c3)

with r:
    def c4():
        d = BT.copy()
        d["slot"] = pd.cut(d.batting_pos, [0, 3, 7, 11], labels=["Top order (1-3)", "Middle (4-7)", "Lower (8-11)"])
        t = d.groupby("slot", observed=True).agg(runs=("runs", "sum"), balls=("balls", "sum"), inns=("runs", "size")).reset_index()
        t["share"] = t.runs / t.runs.sum() * 100
        t["sr"] = t.runs / t.balls * 100
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=t.slot.astype(str), y=t.share, name="Share of runs %", marker_color="#1b8a3c",
                             text=t.share.round(0).astype(int).astype(str) + "%", textposition="outside"), secondary_y=False)
        fig.add_trace(go.Scatter(x=t.slot.astype(str), y=t.sr, name="Strike rate", mode="lines+markers",
                                 line=dict(color="#e03131")), secondary_y=True)
        fig.update_layout(title="Where the runs are made: batting-order slots")
        fig.update_yaxes(title_text="Share of runs %", secondary_y=False)
        fig.update_yaxes(title_text="Strike rate", secondary_y=True)
        top3 = t[t.slot == "Top order (1-3)"]
        txt = (f"Batters 1-3 produced {top3.share.iloc[0]:.0f}% of all runs. The lower order (8-11) "
               f"managed only {t[t.slot == 'Lower (8-11)'].share.iloc[0]:.0f}%, so tail contributions rarely decided games.")
        return fig, txt
    block("4. Batting-order slot productivity", c4)

# ---------------------------------------------------------------- row 3
l, r = st.columns(2)
with l:
    def c5():
        marks = [10, 20, 30, 50, 100]
        d = pd.DataFrame({"Reached": [f"{m}+" for m in marks], "Innings": [int((BT.runs >= m).sum()) for m in marks]})
        d["Conversion from previous milestone %"] = (d.Innings / d.Innings.shift(1) * 100).round(0)
        fig = px.bar(d, x="Reached", y="Innings", text="Innings", color_discrete_sequence=["#6f42c1"],
                     title="Innings conversion funnel (how many batters kick on)")
        c30_50 = d.loc[d.Reached == "50+", "Conversion from previous milestone %"].iloc[0]
        c50_100 = d.loc[d.Reached == "100+", "Conversion from previous milestone %"].iloc[0]
        txt = (f"{c30_50:.0f}% of 30s became 50s, but only {c50_100:.0f}% of 50s became hundreds. "
               "Starts are plentiful; conversion into big scores is the scarce skill.")
        return fig, txt
    block("5. Start-to-big-score conversion", c5)

with r:
    def c6():
        d = BT[BT.runs > 0].sort_values("runs", ascending=False).drop_duplicates(["match_id", "innings"]).copy()
        d["Result"] = np.where(d.won, "Team won", "Team lost")
        fig = px.box(d, x="Result", y="share", color="Result", points="all", hover_name="name",
                     color_discrete_map={"Team won": "#1b8a3c", "Team lost": "#e03131"},
                     labels={"share": "Top scorer's share of team runs %"},
                     title="Top-scorer dependency: winners vs losers")
        w = d[d.won].share.median()
        lo = d[~d.won].share.median()
        txt = (f"In winning innings the top scorer made a median {w:.0f}% of the team total vs {lo:.0f}% in losing ones. "
               + ("Winning sides were more reliant on one big innings." if w > lo else
                  "Winning sides spread the load more evenly."))
        return fig, txt
    block("6. Does one big innings win matches?", c6)

# ---------------------------------------------------------------- row 4 (full width)


def c7():
    t = BT.groupby("team")[["dots", "ones", "twos", "threes", "fours", "sixes"]].sum()
    t["twos_threes"] = t.twos + t.threes
    t = t[["dots", "ones", "twos_threes", "fours", "sixes"]]
    pc = t.div(t.sum(axis=1), axis=0) * 100
    pc = pc.sort_values("dots")
    pc.index = [short(x) for x in pc.index]
    fig = go.Figure()
    names = {"dots": "Dot balls", "ones": "Singles", "twos_threes": "Twos and threes", "fours": "Fours", "sixes": "Sixes"}
    cols = {"dots": "#adb5bd", "ones": "#74c0fc", "twos_threes": "#1f6fd1", "fours": "#f0a500", "sixes": "#e03131"}
    for k in names:
        # label a segment only when it is tall enough to hold text; thin ones are shown in the strip above the bars
        lab = pc[k].apply(lambda v: f"{v:.0f}" if v >= 4 else "")
        fig.add_trace(go.Bar(x=pc.index, y=pc[k], name=names[k], marker_color=cols[k],
                             marker_line=dict(color="white", width=0.6),
                             text=lab, textposition="inside", insidetextanchor="middle",
                             textfont=dict(color="white" if k in ("twos_threes", "sixes", "fours") else "#212529"),
                             hovertemplate="%{x}: %{y:.1f}%<extra>" + names[k] + "</extra>"))
    for team in pc.index:   # sixes are only ~1-4% of balls: print their exact share above each bar so they never disappear
        fig.add_annotation(x=team, y=1.0, yref="paper", yanchor="bottom", showarrow=False,
                           text=f"<b>6s {pc.loc[team, 'sixes']:.1f}%</b>", font=dict(size=11, color="#e03131"))
    fig.update_layout(barmode="stack", title="How every ball faced was used (share of balls %)", yaxis_title="% of balls",
                      yaxis=dict(range=[0, 100]), margin=dict(t=70))
    best = pc.index[0]
    worst = pc.index[-1]
    txt = (f"{best} wasted the fewest balls ({pc.loc[best, 'dots']:.0f}% dots); {worst} the most ({pc.loc[worst, 'dots']:.0f}%). "
           f"Across the tournament {BT.dots.sum() / BT.balls.sum() * 100:.0f}% of balls faced were dots, so rotating the strike is the cheapest edge available. "
           "Sixes are a thin sliver of all balls, so their share is printed above each bar.")
    return fig, txt


block("7. Team batting DNA: dots, singles and boundaries", c7, height=430)