import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, TEAM_COLORS, GROUP_COLORS, short

D = page_setup("Bowling Lab", "🎯", "Wicket-takers, squeezers and what the economy rate hides")
W, BW, B, BT = D["bowl_tot"], D["bowling"], D["balls"], D["batting"]

min_balls = st.sidebar.slider("Min balls bowled (bowler charts)", 24, 150, 60, step=6)
Q = W[W.balls >= min_balls].copy()
name2group = dict(zip(W["name"], W["group"]))

_b = BW.sort_values(["wickets", "runs"], ascending=[False, True]).iloc[0]
kpi_row([("🎯", "Wickets (bowlers)", int(BW.wickets.sum())), ("📉", "Economy", f"{BW.runs.sum() / (BW.legal_balls.sum() / 6):.2f}"),
         ("⚫", "Dot-ball %", f"{BW.dots.sum() / BW.legal_balls.sum() * 100:.0f}%"),
         ("🏆", "Best figures", f"{_b['name']} {int(_b.wickets)}/{int(_b.runs)}"),
         ("🚫", "Wides + no-balls", int(BW.wides.sum() + BW.no_balls.sum())),
         ("⚡", "Pace share of wickets", f"{BW[BW.group == 'Pace'].wickets.sum() / BW.wickets.sum() * 100:.0f}%")])

# ----------------------------------------------------------------- takeaways
tk = []
pace = BW[BW.group == "Pace"]
spin = BW[BW.group == "Spin"]
if len(pace) and len(spin):
    tk.append(f"Pace took <b>{int(pace.wickets.sum())}</b> wickets at {pace.runs.sum() / (pace.legal_balls.sum() / 6):.2f} an over; "
              f"spin took <b>{int(spin.wickets.sum())}</b> at {spin.runs.sum() / (spin.legal_balls.sum() / 6):.2f}. "
              f"Spin bowled {spin.legal_balls.sum() / BW.legal_balls.sum() * 100:.0f}% of the balls.")
if len(Q):
    squeeze = Q.sort_values("dot_pct", ascending=False).iloc[0]
    tk.append(f"Best squeeze: <b>{squeeze['name']}</b> ({squeeze.dot_pct:.0f}% dots, {squeeze.econ:.2f} economy).")
wd = int(BW.wides.sum())
tk.append(f"Bowlers gifted <b>{wd}</b> wides and <b>{int(BW.no_balls.sum())}</b> no-balls: free runs the batters did not earn.")
takeaways(tk)

# ------------------------------------------------------------------- row 1
l, r = st.columns(2)
with l:
    def c1():
        d = W.sort_values("wkts", ascending=False).head(12).sort_values("wkts")
        fig = px.bar(d, x="wkts", y="name", color="group", orientation="h", text="wkts",
                     color_discrete_map=GROUP_COLORS, hover_data=["team", "econ"],
                     labels={"wkts": "Wickets", "name": ""}, title="Leading wicket-takers")
        t = d.iloc[-1]
        txt = (f"{t['name']} led the table with {int(t.wkts)} wickets. "
               f"{int((d.group == 'Pace').sum())} of the top 12 are pace bowlers.")
        return fig, txt
    block("1. Wicket leaders", c1, height=420)

with r:
    def c2():
        fig = px.scatter(Q, x="econ", y="sr", size="balls", color="group", color_discrete_map=GROUP_COLORS,
                         hover_name="name", labels={"econ": "Economy (runs/over)", "sr": "Bowling strike rate (balls/wkt)"},
                         title=f"Containers vs strikers (min {min_balls} balls)")
        fig.add_vline(x=Q.econ.median(), line_dash="dot")
        fig.add_hline(y=Q.sr.median(), line_dash="dot")
        fig.update_yaxes(autorange="reversed")
        both = Q[(Q.econ < Q.econ.median()) & (Q.sr < Q.sr.median())].sort_values("wkts", ascending=False)
        txt = ("Cheap AND wicket-taking (top-right after axis flip): " + ", ".join(both["name"].head(5)) +
               ".")
        return fig, txt
    block("2. Containers vs strikers", c2, height=420)

# ------------------------------------------------------------------- row 2
l, r = st.columns(2)
with l:
    def c3():
        fig = px.scatter(Q, x="dot_pct", y="bdry_pct", size="balls", color="team", color_discrete_map=TEAM_COLORS,
                         hover_name="name", labels={"dot_pct": "Dot-ball %", "bdry_pct": "Boundaries conceded % of balls"},
                         title="Pressure builders vs leakers")
        fig.add_vline(x=Q.dot_pct.median(), line_dash="dot")
        fig.add_hline(y=Q.bdry_pct.median(), line_dash="dot")
        best = Q[(Q.dot_pct > Q.dot_pct.median()) & (Q.bdry_pct < Q.bdry_pct.median())].sort_values("dot_pct", ascending=False)
        txt = (f"{len(best)} bowlers both bowled above-median dots and leaked below-median boundaries"
               + (": " + ", ".join(best["name"].head(4)) if len(best) else "") + ".")
        return fig, txt
    block("3. Pressure builders vs leakers", c3)

with r:
    def c4():
        d = BT[(BT.out) & (BT.kind != "Run out") & BT.bowler_out.notna()].copy()
        d["group"] = d.bowler_out.map(name2group)
        d = d.dropna(subset=["group"])
        t = d.groupby(["group", "kind"]).size().reset_index(name="n")
        t["share"] = t.n / t.groupby("group").n.transform("sum") * 100
        fig = px.bar(t, x="kind", y="share", color="group", barmode="group", text=t.share.round(0).astype(int).astype(str) + "%",
                     color_discrete_map=GROUP_COLORS, labels={"kind": "", "share": "% of that type's wickets"},
                     title="How pace and spin actually get wickets")
        sp = t[(t.group == "Spin")].set_index("kind").share
        pc = t[(t.group == "Pace")].set_index("kind").share
        txt = (f"Pace relied on catches ({pc.get('Caught', 0):.0f}%) and bowled+lbw ({pc.get('Bowled', 0) + pc.get('LBW', 0):.0f}%); "
               f"spin got {sp.get('Bowled', 0) + sp.get('LBW', 0):.0f}% bowled/lbw and "
               f"{sp.get('Stumped', 0):.0f}% stumped.")
        return fig, txt
    block("4. Wicket recipes: pace vs spin", c4)

# ------------------------------------------------------------------- row 3
l, r = st.columns(2)
with l:
    def c5():
        t = BW.groupby("team").agg(wides=("wides", "sum"), noballs=("no_balls", "sum"), runs=("runs", "sum")).reset_index()
        t["gifted"] = t.wides + t.noballs
        t["gift_pct"] = t.gifted / t.runs * 100
        t = t.sort_values("gifted", ascending=False)
        t["tm"] = t.team.map(short)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=t.tm, y=t.wides, name="Wides", marker_color="#f0a500"))
        fig.add_trace(go.Bar(x=t.tm, y=t.noballs, name="No-balls", marker_color="#e03131"))
        fig.update_layout(barmode="stack", title="Discipline: free runs given away (wides + no-balls)", yaxis_title="Count")
        w = t.iloc[0]
        txt = (f"{w.team} gifted {int(w.gifted)} wides/no-balls, equal to {w.gift_pct:.1f}% of the runs they conceded. "
               f"Tidiest side: {t.iloc[-1].team} ({int(t.iloc[-1].gifted)}).")
        return fig, txt
    block("5. Bowling discipline: extras gifted", c5)

with r:
    def c6():
        d = B.groupby(["opp", "phase"], observed=True).agg(runs=("total_runs", "sum"), balls=("legal_ball", "sum")).reset_index()
        d["econ"] = d.runs / d.balls * 6
        d["team"] = d.opp.map(short)
        piv = d.pivot(index="team", columns="phase", values="econ")
        piv = piv[[c for c in ["Powerplay", "Middle", "Death"] if c in piv.columns]]
        fig = px.imshow(piv.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdYlGn_r",
                        labels=dict(color="Economy"), title="Economy by phase and bowling team")
        worst = d.sort_values("econ").iloc[-1]
        best = d.sort_values("econ").iloc[0]
        txt = (f"Toughest to score against: {best.team} in the {best.phase} ({best.econ:.2f}). "
               f"Most expensive: {worst.team} in the {worst.phase} ({worst.econ:.2f}).")
        return fig, txt
    block("6. Which attack owns which phase?", c6)

# ------------------------------------------------------------------- row 4 (full width)


def c7():
    d = BT[(BT.out) & (BT.kind != "Run out") & BT.bowler_out.notna()].copy()
    d["slot"] = pd.cut(d.batting_pos, [0, 4, 7, 11], labels=["Top 4 batters", "Middle (5-7)", "Tail (8-11)"])
    top = W.sort_values("wkts", ascending=False).head(10)["name"].tolist()
    d = d[d.bowler_out.isin(top)]
    t = d.groupby(["bowler_out", "slot"], observed=True).size().reset_index(name="n")
    order = d.groupby("bowler_out").size().sort_values().index.tolist()
    fig = px.bar(t, x="n", y="bowler_out", color="slot", orientation="h", barmode="stack",
                 category_orders={"bowler_out": order},
                 color_discrete_map={"Top 4 batters": "#e03131", "Middle (5-7)": "#f0a500", "Tail (8-11)": "#adb5bd"},
                 labels={"n": "Wickets", "bowler_out": ""}, title="Wicket quality: whose wickets did the top 10 take?")
    share = d.assign(top4=d.slot.eq("Top 4 batters")).groupby("bowler_out").top4.mean().sort_values(ascending=False)
    avg_runs = d.groupby("bowler_out").runs.mean().sort_values(ascending=False)
    txt = (f"{share.index[0]} had the highest share of top-4 wickets ({share.iloc[0] * 100:.0f}%), while "
           f"{avg_runs.index[0]}'s victims had scored the most on average ({avg_runs.iloc[0]:.0f} runs each). "
           "Wickets of set batters hurt more than tail-end scalps; raw wicket counts hide that.")
    return fig, txt


block("7. Wicket quality: top-order scalps vs tail-end cleanup", c7, height=430)
