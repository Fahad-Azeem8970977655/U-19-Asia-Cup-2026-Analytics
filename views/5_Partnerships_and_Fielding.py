import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, TEAM_COLORS, PHASE_COLORS, short

D = page_setup("Partnerships & Fielding", "🤝", "Stands that built totals, wickets that broke them, and the hands that caught them")
PT, FW, FD, BT, B = D["partnerships"], D["fow"], D["fielding"], D["batting"], D["balls"]

kpi_row([("🤝", "Partnerships", len(PT)), ("5️⃣", "Stands of 50+", int((PT.total >= 50).sum())), ("💯", "Stands of 100+", int((PT.total >= 100).sum())),
         ("🏆", "Biggest stand", int(PT.total.max())),
         ("🧤", "Catches", int(FD.dismissal_type.isin(["Catch", "Caught & Bowled"]).sum())),
         ("🏃", "Run-outs", int((FD.dismissal_type == "Run Out").sum()))])

# -------------------------------------------------------------- takeaways
tk = []
bigp = PT.sort_values("total", ascending=False).iloc[0]
tk.append(f"Biggest stand: <b>{bigp.pair_name}</b> ({int(bigp.total)} off {int(bigp.balls)}) for {bigp.team} in {bigp.label}.")
c100 = int((PT.total >= 100).sum())
tk.append(f"<b>{c100}</b> century partnerships were added; teams that had one won "
          f"{int(PT[PT.total >= 100].drop_duplicates(['match_id', 'innings']).won.sum())} of "
          f"{PT[PT.total >= 100].drop_duplicates(['match_id', 'innings']).shape[0]} such innings.")
catches = FD[FD.dismissal_type.isin(["Catch", "Caught & Bowled"])]
tk.append(f"<b>{len(catches)}</b> catches were taken. The most reliable pair of hands: "
          f"<b>{catches.groupby('fielder').size().sort_values(ascending=False).index[0]}</b> "
          f"({catches.groupby('fielder').size().max()}).")
takeaways(tk)

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        d = PT.sort_values("total", ascending=False).head(10).sort_values("total")
        d["lbl"] = d.pair_name + " (" + d.team.map(short) + " v " + d.opp.map(short) + ")"
        fig = px.bar(d, x="total", y="lbl", orientation="h", color="rr", color_continuous_scale="YlOrRd",
                     text="total", labels={"total": "Partnership runs", "lbl": "", "rr": "Run rate"},
                     title="Ten biggest partnerships (colour = run rate)")
        fast = d.sort_values("rr").iloc[-1]
        txt = (f"The fastest big stand: {fast.pair_name} at {fast.rr:.1f} runs an over. "
               f"{int(d.won.sum())} of these ten stands came in innings that ended in a win for the batting side.")
        return fig, txt
    block("1. The ten biggest stands", c1, height=420)

with r:
    def c2():
        d = PT.copy()
        d["wk_slot"] = d.pair.clip(upper=10).astype(int)
        t = d.groupby("wk_slot").agg(avg=("total", "mean"), mx=("total", "max"), n=("total", "size")).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=t.wk_slot, y=t.avg, name="Average", marker_color="#1b8a3c"))
        fig.add_trace(go.Scatter(x=t.wk_slot, y=t.mx, name="Best", mode="lines+markers", line=dict(color="#e03131")))
        fig.update_layout(title="Partnership runs by wicket number", xaxis_title="Partnership for the Nth wicket",
                          yaxis_title="Runs", xaxis=dict(dtick=1))
        best = t.sort_values("avg").iloc[-1]
        worst = t.sort_values("avg").iloc[0]
        early = d[d.wk_slot <= 3].total.mean()
        late = d[d.wk_slot >= 7].total.mean()
        txt = (f"Wicket {int(best.wk_slot)} averaged the biggest stand ({best.avg:.0f}); wicket {int(worst.wk_slot)} the smallest ({worst.avg:.0f}). "
               f"Stands for wickets 1-3 averaged {early:.0f} runs vs {late:.0f} for wickets 7-10.")
        return fig, txt
    block("2. Which wicket produces the biggest stands?", c2, height=420)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        d = PT[PT.balls >= 12].copy()
        d["Result"] = np.where(d.won, "Team won", "Team lost")
        fig = px.scatter(d, x="balls", y="total", color="Result", size="rr", hover_name="pair_name",
                         color_discrete_map={"Team won": "#1b8a3c", "Team lost": "#e03131"},
                         labels={"balls": "Balls the partnership lasted", "total": "Runs"},
                         title="Partnership tempo: runs vs balls (bubble = run rate)")
        fig.add_trace(go.Scatter(x=[0, 300], y=[0, 300], mode="lines", line=dict(dash="dot", color="#868e96"),
                                 name="1 run per ball", hoverinfo="skip"))
        fast = d[d.rr >= 6]
        txt = (f"{len(fast)} partnerships (min 12 balls) ran at 6+ an over; teams won {fast.won.mean() * 100:.0f}% of those innings "
               f"vs {d[d.rr < 6].won.mean() * 100:.0f}% for slower stands.")
        return fig, txt
    block("3. Tempo of partnerships", c3)

with r:
    def c4():
        d = PT.copy()
        d["gap"] = (d.striker_runs - d.non_striker_runs).abs()
        d = d[d.total >= 40]
        d["Dominant partner share %"] = d.top_share
        fig = px.histogram(d, x="Dominant partner share %", nbins=10, color_discrete_sequence=["#6f42c1"],
                           title="Who carried the stand? Dominant partner's share (stands of 40+)")
        carried = (d.top_share >= 70).mean() * 100
        shared = (d.top_share < 60).mean() * 100
        txt = (f"Among {len(d)} stands of 40+, one batter scored 70%+ of the runs in {carried:.0f}% (a carry job) while "
               f"{shared:.0f}% were broadly shared (dominant partner under 60%).")
        return fig, txt
    block("4. Carry jobs vs true partnerships", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        d = FD[~FD.is_sub].copy()
        d["Type"] = d.dismissal_type.replace({"Catch": "Catches", "Caught & Bowled": "Caught & bowled", "Run Out": "Run-out involvements", "Stumping": "Stumpings"})
        t = d.groupby(["fielder", "Type"]).size().reset_index(name="n")
        top = t.groupby("fielder").n.sum().sort_values(ascending=False).head(12).index
        order = t[t.fielder.isin(top)].groupby("fielder").n.sum().sort_values().index.tolist()
        fig = px.bar(t[t.fielder.isin(top)], x="n", y="fielder", color="Type", orientation="h", barmode="stack",
                     category_orders={"fielder": order}, color_discrete_sequence=["#1b8a3c", "#74c0fc", "#e03131", "#f0a500"],
                     labels={"n": "Dismissals involved in", "fielder": ""}, title="Fielding leaders: dismissals by fielder")
        caught_share = (BT.kind.isin(["Caught", "Caught & Bowled"]).sum() / max(BT.out.sum(), 1)) * 100
        txt = (f"{order[-1]} was involved in the most dismissals ({int(t[t.fielder == order[-1]].n.sum())}). "
               f"{caught_share:.0f}% of all dismissals in this event were catches, so fielding decides more games than it gets credit for.")
        return fig, txt
    block("5. Fielding leaders", c5)

with r:
    def c6():
        d = BT[BT.out].copy()
        d["Phase"] = pd.cut(d.batting_pos, [0, 3, 7, 11], labels=["Top order", "Middle order", "Lower order"])
        t = d.groupby(["Phase", "kind"], observed=True).size().reset_index(name="n")
        t["share"] = t.n / t.groupby("Phase", observed=True).n.transform("sum") * 100
        fig = px.bar(t, x="Phase", y="share", color="kind", barmode="stack", text=t.share.round(0).astype(int).astype(str) + "%",
                     color_discrete_sequence=px.colors.qualitative.Set2, labels={"share": "% of dismissals", "Phase": "Batting position group"},
                     title="How each part of the order gets out")
        lwb = t[(t.Phase == "Top order") & (t.kind.isin(["LBW", "Bowled"]))].share.sum()
        lwl = t[(t.Phase == "Lower order") & (t.kind.isin(["LBW", "Bowled"]))].share.sum()
        cb = t[(t.Phase == "Top order") & (t.kind.isin(["Caught", "Caught & Bowled"]))].share.sum()
        cl = t[(t.Phase == "Lower order") & (t.kind.isin(["Caught", "Caught & Bowled"]))].share.sum()
        txt = (f"Top-order batters were bowled or lbw in {lwb:.0f}% of dismissals vs {lwl:.0f}% for the lower order; "
               f"caught dismissals made up {cb:.0f}% vs {cl:.0f}%.")
        return fig, txt
    block("6. Dismissal modes by batting order", c6)

# ------------------------------------------------------------------ row 4 (full width)


def c7():
    d = FW.copy()
    d["wk"] = d.wicket_no
    t = d.groupby(["team", "wk"]).score.mean().reset_index()
    fig = px.line(t, x="wk", y="score", color="team", markers=True, color_discrete_map=TEAM_COLORS,
                  labels={"wk": "Wicket number", "score": "Average team score when it fell"},
                  title="Fall-of-wickets curve: team score at each wicket")
    fig.update_layout(xaxis=dict(dtick=1))
    first = d[d.wk == 1].groupby("team").score.mean().sort_values(ascending=False)
    ten = d[d.wk >= 8].groupby("team").score.mean().sort_values()
    txt = (f"{first.index[0]} had the most durable openers (first wicket at {first.iloc[0]:.0f} on average). "
           f"{ten.index[0]} lost its 8th-10th wickets earliest (average team score {ten.iloc[0]:.0f}).")
    return fig, txt


block("7. Fall-of-wickets curve", c7, height=430)
