import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS
from utils.winprob import fit_model, chase_curve

D = page_setup("Finishing & Match Flow", "🏁", "Who accelerates at the end, and how each match swung from over to over")
B, I, M = D["balls"], D["innings"], D["matches"]
L = B[B.legal_ball == 1]
F = B[B.ball_faced == 1]
model = fit_model(D["balls_all"])
C = chase_curve(B, M, model)
ms = M.sort_values("match_no").apply(lambda r: f"{r.match_no}. {r.label}", axis=1).tolist()
msel = st.sidebar.selectbox("Match for the flow charts", ms, index=len(ms) - 1)
mid = int(M[M.match_no == int(msel.split(".")[0])].match_id.iloc[0])

full = I[I.balls >= 240]
ph = L.groupby(["team", "phase"], observed=True).total_runs.mean().unstack() * 6
ph["accel"] = ph["Death"] / ph["Middle"]


def swings(g):
    o = g[(g.legal_ball == 1) & (g.legal_idx % 6 == 0)].drop_duplicates("legal_idx")
    s = np.sign(o.p.values - 0.5)
    s = s[s != 0]
    return int((s[1:] != s[:-1]).sum()) if len(s) > 1 else 0


sw = C.groupby("match_id").apply(swings, include_groups=False)
kpi_row([("🔥", "Death-over run rate", f"{L[L.phase == 'Death'].total_runs.mean() * 6:.2f}"),
         ("🚀", "Death vs middle overs", f"{L[L.phase == 'Death'].total_runs.mean() / L[L.phase == 'Middle'].total_runs.mean():.2f}x"),
         ("☝️", "Wickets in the last 10 overs", f"{full.Death_wkts.sum() / len(full):.1f} per innings" if len(full) else "n/a", "Innings that lasted 40+ overs"),
         ("🏆", "Best accelerators", short(ph.accel.idxmax())),
         ("🔀", "Lead changes (all chases)", int(sw.sum()), "Times the chasing side's win chance crossed 50% at an over's end"),
         ("😮‍💨", "Most swinging match", M.set_index("match_id").label.get(sw.idxmax(), "n/a") if len(sw) else "n/a")])
takeaways([f"The best accelerator is <b>{ph.accel.idxmax()}</b> (death overs {ph.accel.max():.2f}x its middle-overs pace); the flattest is <b>{ph.accel.idxmin()}</b> ({ph.accel.min():.2f}x).",
           f"Across {len(sw)} chases the win chance crossed 50% only {int(sw.sum())} times in total: most chases were decided early with few lead changes."])

# ------------------------------------------------------------------ finishing
st.markdown("### Finishing")
l, r = st.columns(2)
with l:
    def c1():
        d = ph.reset_index()
        never = d[d.accel.isna()].team.tolist()
        d = d.dropna(subset=["accel"])
        d["tm"] = d.team.map(short)
        fig = px.bar(d.sort_values("accel"), x="tm", y="accel", color="team", color_discrete_map=TEAM_COLORS, text=d.sort_values("accel").accel.round(2),
                     labels={"tm": "", "accel": "Death run rate / middle-overs run rate"}, title="Acceleration index: how much faster at the death?")
        fig.update_layout(showlegend=False)
        fig.add_hline(y=1, line_dash="dot")
        txt = (f"{d.sort_values('accel').iloc[-1].team} scored {d.accel.max():.2f}x faster in overs 41-50 than in 11-40; "
               f"{d.sort_values('accel').iloc[0].team} only {d.accel.min():.2f}x. A value near 1 means no acceleration at all."
               + (f" {', '.join(never)} never reached the death overs (always bowled out first), so they have no value." if never else ""))
        return fig, txt
    block("1. Acceleration index", c1)

with r:
    def c2():
        g = full.groupby("team").agg(death=("Death_runs", "sum"), runs=("runs", "sum"), wk=("Death_wkts", "sum"), n=("runs", "size")).reset_index()
        g["share"] = g.death / g.runs * 100
        g["tm"] = g.team.map(short)
        fig = px.bar(g.sort_values("share"), x="tm", y="share", color="team", color_discrete_map=TEAM_COLORS, text=g.sort_values("share").share.round(0).astype(int).astype(str) + "%",
                     labels={"tm": "", "share": "% of runs scored in overs 41-50"}, title="How much of the total comes in the last 10 overs?")
        fig.update_layout(showlegend=False)
        t = g.sort_values("share").iloc[-1]
        txt = f"{t.team} made {t.share:.0f}% of their runs in the last 10 overs (innings lasting 40+ overs only); the field average is {g.death.sum() / g.runs.sum() * 100:.0f}%."
        return fig, txt
    block("2. Reliance on the death overs", c2)

l, r = st.columns(2)
with l:
    def c3():
        f = F[F.over >= 41].groupby(["batter", "team"]).agg(balls=("batter_runs", "size"), runs=("batter_runs", "sum"), outs=("is_wicket", "sum")).reset_index()
        f = f[f.balls >= 20].copy()
        f["sr"] = f.runs / f.balls * 100
        fig = px.scatter(f, x="balls", y="sr", size="runs", color="team", color_discrete_map=TEAM_COLORS, hover_name="batter", hover_data=["outs"],
                         labels={"balls": "Balls faced in overs 41-50", "sr": "Strike rate in overs 41-50"}, title="The finishers (20+ death-over balls)")
        fig.add_hline(y=f.runs.sum() / f.balls.sum() * 100, line_dash="dot", annotation_text="average")
        top = f.sort_values("sr", ascending=False).iloc[0]
        txt = f"Best strike rate in the last 10 overs: {top.batter} ({top.sr:.0f} off {int(top.balls)} balls). {len(f)} batters faced 20+ death balls."
        return fig, txt
    block("3. The finishers", c3, height=430)

with r:
    def c4():
        d = full.copy()
        d["rr"] = d.Death_runs / d.Death_balls.replace(0, np.nan) * 6
        d["tm"] = d.team.map(short)
        fig = px.scatter(d, x="Death_wkts", y="rr", color="team", color_discrete_map=TEAM_COLORS, hover_name="label",
                         labels={"Death_wkts": "Wickets lost in overs 41-50", "rr": "Run rate in overs 41-50"}, title="Risk and reward at the death (one dot per innings)")
        fig.update_traces(marker=dict(size=12))
        k = d.dropna(subset=["rr"])
        txt = f"Correlation between wickets lost and death run rate: {k.Death_wkts.corr(k.rr):+.2f} across {len(k)} innings. Highest death rate: {k.sort_values('rr').iloc[-1].label} ({k.rr.max():.1f})."
        return fig, txt
    block("4. Does hitting out cost wickets?", c4, height=430)

# ------------------------------------------------------------------ flow
st.markdown("### Match flow")
r1 = M[M.match_id == mid].iloc[0]


def c5():
    g = B[B.match_id == mid]
    cum = {k: g[g.innings == k].groupby("over").total_runs.sum().cumsum() for k in (1, 2)}
    overs = sorted(set(cum[1].index) | set(cum[2].index))
    lead = pd.Series({o: (cum[1].reindex(overs).ffill().get(o, 0) or 0) - (cum[2].reindex(overs).ffill().get(o, 0) or 0) for o in overs})
    cm = C[(C.match_id == mid) & (C.legal_ball == 1) & (C.legal_idx % 6 == 0)].drop_duplicates("legal_idx")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=lead.index, y=lead.values, name=f"{short(r1.first_bat)} lead (runs)", marker_color=np.where(lead.values >= 0, "#0B1F3A", "#e8590c")), secondary_y=False)
    fig.add_trace(go.Scatter(x=cm.legal_idx / 6, y=cm.p * 100, name=f"{short(r1.second_bat)} win chance %", mode="lines", line=dict(color="#0F766E", width=3)), secondary_y=True)
    fig.update_yaxes(title_text="Runs ahead of the chasing side", secondary_y=False)
    fig.update_yaxes(title_text="Chasing side win chance %", range=[0, 100], secondary_y=True)
    fig.update_layout(title=f"{msel}: runs lead and win chance by over", xaxis_title="Over")
    txt = (f"Lead changes (win chance crossing 50%): {int(sw.get(mid, 0))}. Chase started at {C[C.match_id == mid].p_before.iloc[0] * 100:.0f}% and ended "
           f"{'successfully' if r1.chase_win else 'short'}.")
    return fig, txt


block("5. How one match unfolded (choose it in the sidebar)", c5, height=430)

l, r = st.columns(2)
with l:
    def c6():
        g = B[B.match_id == mid]
        fig = go.Figure()
        notes = []
        for k, tm in [(1, r1.first_bat), (2, r1.second_bat)]:
            o = g[g.innings == k].groupby("over").total_runs.sum()
            roll = o.rolling(5, min_periods=3).mean()
            fig.add_trace(go.Scatter(x=roll.index, y=roll.values, mode="lines", name=short(tm), line=dict(color=TEAM_COLORS.get(tm, "#555"), width=3)))
            notes.append(f"{short(tm)} peak {roll.max():.1f} (over {int(roll.idxmax())})")
        fig.update_layout(title="Momentum: rolling 5-over run rate", xaxis_title="Over", yaxis_title="Runs per over (5-over average)")
        return fig, "Best 5-over scoring: " + "; ".join(notes) + "."
    block("6. Momentum in the chosen match", c6, height=400)

with r:
    def c7():
        d = pd.DataFrame({"match_id": sw.index, "swings": sw.values}).merge(M[["match_id", "label", "chase_win", "match_no"]], on="match_id").sort_values("match_no")
        d["Result"] = np.where(d.chase_win, "Chase succeeded", "Chase failed")
        fig = px.bar(d, x="label", y="swings", color="Result", color_discrete_map={"Chase succeeded": "#0F766E", "Chase failed": "#e03131"},
                     labels={"label": "", "swings": "Lead changes"}, title="Lead changes in every chase")
        fig.update_xaxes(tickangle=60)
        t = d.sort_values("swings").iloc[-1]
        txt = f"Most lead changes: {t.label} ({int(t.swings)}). {int((d.swings == 0).sum())} of {len(d)} chases never changed hands once their first over was done."
        return fig, txt
    block("7. Which matches kept swinging?", c7, height=400)


def c8():
    rows = []
    for (m_, k), g in B.groupby(["match_id", "innings"]):
        o = g.groupby("over").total_runs.sum()
        roll = o.rolling(5).sum()
        if roll.notna().any():
            rows.append((m_, k, roll.max(), int(roll.idxmax())))
    d = pd.DataFrame(rows, columns=["match_id", "innings", "burst", "end_over"]).merge(M[["match_id", "label", "match_no"]], on="match_id").sort_values("match_no")
    d["Innings"] = d.innings.map({1: "Batting first", 2: "Chasing"})
    fig = px.bar(d, x="label", y="burst", color="Innings", barmode="group", hover_data=["end_over"], color_discrete_sequence=["#0B1F3A", "#0F766E"],
                 labels={"label": "", "burst": "Most runs in any 5 overs"}, title="The biggest scoring burst of every innings")
    fig.update_xaxes(tickangle=60)
    t = d.sort_values("burst").iloc[-1]
    txt = f"Biggest burst: {int(t.burst)} runs in 5 overs ending over {int(t.end_over)} ({t.label}, {t.Innings.lower()} side). Average burst {d.burst.mean():.0f} runs."
    return fig, txt


block("8. Scoring bursts", c8, height=420)
