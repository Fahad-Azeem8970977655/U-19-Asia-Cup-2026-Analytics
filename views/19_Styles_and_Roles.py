import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.clustering import kmeans, pca2, zscore
from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS
from utils.impact import compute
from utils.winprob import fit_model

D = page_setup("Team Styles & Player Roles", "🧩", "Players and teams grouped by how they actually play, not by the label in the squad list")
B, P, W = D["balls"], D["bat_tot"], D["bowl_tot"]
min_b = st.sidebar.slider("Min balls (batters faced / bowlers bowled)", 30, 120, 60, step=10)

# ------------------------------------------------------------------ batter roles
Q = P[P.balls >= min_b].copy()
Q["bpi"] = Q.balls / Q.inns
bf = ["sr", "bdry_pct", "dot_pct", "rotation_pct", "bpi"]
bnames = {"sr": "Strike rate", "bdry_pct": "Boundary %", "dot_pct": "Dot-ball %", "rotation_pct": "Strike rotation %", "bpi": "Balls per innings"}
V = W[W.balls >= min_b].copy()
V["wk100"] = V.wkts / V.balls * 100
vf = ["econ", "dot_pct", "bdry_pct", "wk100"]
vnames = {"econ": "Economy", "dot_pct": "Dot-ball %", "bdry_pct": "Boundaries conceded %", "wk100": "Wickets per 100 balls"}
if len(Q) < 12 or len(V) < 9:
    st.info("Not enough players with this many balls in the selected stages. Lower the minimum balls or select more stages.")
    st.stop()

Xb = zscore(Q[bf].values)
lab, cen = kmeans(Xb, 4)
c = pd.DataFrame(cen, columns=bf)
names, left = {}, set(range(4))
j = (c.sr + c.bdry_pct).loc[list(left)].idxmax(); names[j] = "Power hitter"; left.discard(j)
j = (c.rotation_pct + c.bpi - c.dot_pct).loc[list(left)].idxmax(); names[j] = "Rotating anchor"; left.discard(j)
j = c.sr.loc[list(left)].idxmin(); names[j] = "Slow starter"; left.discard(j)
for j in left:
    names[j] = "Balanced accumulator"
Q["role"] = [names[x] for x in lab]
prof = pd.DataFrame(cen, columns=[bnames[x] for x in bf], index=[names[i] for i in range(4)])

Xv = zscore(V[vf].values)
labv, cv = kmeans(Xv, 3)
cvd = pd.DataFrame(cv, columns=vf)
vn, lv = {}, set(range(3))
j = cvd.wk100.loc[list(lv)].idxmax(); vn[j] = "Strike bowler"; lv.discard(j)
j = cvd.econ.loc[list(lv)].idxmin(); vn[j] = "Containing bowler"; lv.discard(j)
for j in lv:
    vn[j] = "Expensive bowler"
V["role"] = [vn[x] for x in labv]

ROLE_COL = {"Power hitter": "#e03131", "Rotating anchor": "#1f6fd1", "Balanced accumulator": "#0F766E", "Slow starter": "#868e96",
            "Strike bowler": "#e03131", "Containing bowler": "#1f6fd1", "Expensive bowler": "#868e96"}

# ------------------------------------------------------------------ team features
F = B[B.ball_faced == 1]
L = B[B.legal_ball == 1]
tf = F.groupby("team").agg(sr=("batter_runs", lambda s: s.mean() * 100), bdry=("boundary", lambda s: s.mean() * 100), dot=("bat_dot", lambda s: s.mean() * 100))
tf["rot"] = F.assign(r=F.batter_runs.isin([1, 2, 3])).groupby("team").r.mean() * 100
sp_ = F.dropna(subset=["bowler_group"]).groupby(["team", "bowler_group"]).batter_runs.mean().unstack() * 100
tf["sr_pace"], tf["sr_spin"] = sp_["Pace"], sp_["Spin"]
bo = L.groupby("opp").agg(econ=("bowler_runs", lambda s: s.mean() * 6), bdot=("is_dot", lambda s: s.mean() * 100))
tf["econ"], tf["bowl_dot"] = bo.econ, bo.bdot
tf["pace_share"] = L.assign(p=(L.bowler_group == "Pace")).groupby("opp").p.mean() * 100
ph = L.groupby(["team", "phase"], observed=True).total_runs.mean().unstack() * 6
tf["pp_rr"], tf["death_rr"] = ph["Powerplay"], ph["Death"]
tf = tf.dropna()
tnames = {"sr": "Batting SR", "bdry": "Boundary %", "dot": "Dot-ball % (bat)", "rot": "Strike rotation %", "sr_pace": "SR vs pace", "sr_spin": "SR vs spin",
          "econ": "Bowling economy", "bowl_dot": "Dot-ball % (bowl)", "pace_share": "Pace share of overs", "pp_rr": "Powerplay run rate", "death_rr": "Death run rate"}
Zt = pd.DataFrame(zscore(tf.values), index=tf.index, columns=[tnames[c] for c in tf.columns])
dist = pd.DataFrame(np.sqrt(((Zt.values[:, None, :] - Zt.values[None]) ** 2).sum(axis=2)), index=Zt.index.map(short), columns=Zt.index.map(short))
pairs = [(dist.index[i], dist.columns[j], dist.iloc[i, j]) for i in range(len(dist)) for j in range(i + 1, len(dist))]
alike = min(pairs, key=lambda x: x[2])
apart = max(pairs, key=lambda x: x[2])
distinct = dist.mean().sort_values().index[-1]

# ------------------------------------------------------------------ KPIs + takeaways
pw = Q[Q.role == "Power hitter"]
kpi_row([("🏏", "Batters grouped", len(Q), f"Batters with {min_b}+ balls"), ("🎯", "Bowlers grouped", len(V), f"Bowlers with {min_b}+ balls"),
         ("💥", "Power hitters found", len(pw)), ("🧭", "Most distinctive team", distinct),
         ("👯", "Most alike teams", f"{alike[0]} & {alike[1]}"), ("↔️", "Most different teams", f"{apart[0]} & {apart[1]}")])
takeaways([f"Batters fall into four natural groups: {', '.join(f'{r} ({n})' for r, n in Q.role.value_counts().items())}.",
           f"Power hitters average SR {pw.sr.mean():.0f} with {pw.bdry_pct.mean():.0f}% boundaries but only {pw.bpi.mean():.0f} balls an innings; "
           f"rotating anchors average {Q[Q.role == 'Rotating anchor'].bpi.mean():.0f} balls an innings."
           if len(pw) and (Q.role == "Rotating anchor").any() else "",
           f"Team styles: {alike[0]} and {alike[1]} play the most alike; {apart[0]} and {apart[1]} the most differently."])

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        xy, var = pca2(Xb)
        d = Q.assign(x=xy[:, 0], y=xy[:, 1])
        fig = px.scatter(d, x="x", y="y", color="role", color_discrete_map=ROLE_COL, hover_name="name", size="runs",
                         hover_data=["team", "sr", "bdry_pct", "bpi"], labels={"x": f"Style axis 1 ({var[0] * 100:.0f}% of variation)", "y": f"Style axis 2 ({var[1] * 100:.0f}%)"},
                         title="Batter style map (each dot = one batter, size = runs)")
        txt = ("Examples - " + "; ".join(f"{r}: {', '.join(Q[Q.role == r].sort_values('runs', ascending=False).name.head(3))}" for r in Q.role.unique()) + ".")
        return fig, txt
    block("1. Batter roles on a map", c1, height=470)

with r:
    def c2():
        fig = px.imshow(prof.round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r", zmin=-2, zmax=2,
                        labels=dict(color="Std. devs from average", x="", y=""), title="What defines each batting role (standard deviations from the average batter)")
        txt = ("Roles are found automatically from five measures with no labels given; each is named after its strongest traits. "
               f"Power hitters are {prof.loc['Power hitter', 'Boundary %']:+.1f} SD on boundary %, rotating anchors {prof.loc['Rotating anchor', 'Balls per innings']:+.1f} SD on balls per innings.")
        return fig, txt
    block("2. The anatomy of each role", c2, height=470)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        R = compute(B, fit_model(D["balls_all"]))["players"].set_index("name")
        d = Q.assign(impact=Q.name.map(R.bat_impact))
        fig = px.box(d, x="role", y="impact", color="role", points="all", color_discrete_map=ROLE_COL, hover_name="name",
                     labels={"role": "", "impact": "Batting impact (runs added)"}, title="Which batting role adds the most value?")
        fig.update_layout(showlegend=False)
        m = d.groupby("role").impact.agg(["mean", "size"])
        best = m["mean"].idxmax()
        txt = (f"Average batting impact: " + ", ".join(f"{k} {v['mean']:+.0f} (n={int(v['size'])})" for k, v in m.sort_values('mean', ascending=False).iterrows()) +
               f". {best} leads on average; impact comes from the Player Impact Rating page.")
        return fig, txt
    block("3. Role vs value", c3)

with r:
    def c4():
        t = Q.groupby(["team", "role"]).size().reset_index(name="n")
        t["tm"] = t.team.map(short)
        fig = px.bar(t, x="tm", y="n", color="role", barmode="stack", color_discrete_map=ROLE_COL, labels={"n": "Batters", "tm": ""},
                     title="Team batting line-ups by role")
        p = t[t.role == "Power hitter"].set_index("team").n
        txt = ((f"Most power hitters: {p.idxmax()} ({int(p.max())}). " if len(p) else "") +
               f"{int(Q.team.nunique() - t[t.role == 'Power hitter'].team.nunique())} teams have no power hitter with {min_b}+ balls.")
        return fig, txt
    block("4. Which team has which roles?", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        fig = px.scatter(V, x="econ", y="wk100", color="role", size="balls", color_discrete_map=ROLE_COL, hover_name="name",
                         hover_data=["team", "dot_pct"], labels={"econ": "Economy", "wk100": "Wickets per 100 balls"},
                         title="Bowler roles: economy vs wicket rate")
        s = V.groupby("role").agg(n=("name", "size"), e=("econ", "mean"), w=("wk100", "mean"))
        txt = "; ".join(f"{k}: {int(v.n)} bowlers, economy {v.e:.2f}, {v.w:.1f} wkts/100 balls" for k, v in s.iterrows()) + "."
        return fig, txt
    block("5. Bowler roles", c5, height=450)

with r:
    def c6():
        fig = px.imshow(Zt.set_axis(Zt.index.map(short), axis=0).round(1), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r", zmin=-2.5, zmax=2.5,
                        labels=dict(color="SD vs other teams", x="", y=""), title="Team style fingerprint (standard deviations vs the other teams)")
        top = Zt.stack().sort_values()
        hi, lo = top.index[-1], top.index[0]
        txt = f"Most extreme traits: {short(hi[0])} on {hi[1]} ({top.iloc[-1]:+.1f} SD) and {short(lo[0])} on {lo[1]} ({top.iloc[0]:+.1f} SD)."
        return fig, txt
    block("6. Team style fingerprints", c6, height=450)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        fig = px.imshow(dist.round(1), text_auto=True, aspect="auto", color_continuous_scale="Blues_r", labels=dict(color="Style distance"),
                        title="Which teams play alike? (smaller = more similar)")
        txt = f"Most alike: {alike[0]} and {alike[1]} (distance {alike[2]:.1f}); most different: {apart[0]} and {apart[1]} ({apart[2]:.1f})."
        return fig, txt
    block("7. Team similarity", c7, height=450)

with r:
    def c8():
        xy, var = pca2(Zt.values)
        d = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "team": Zt.index, "tm": Zt.index.map(short)})
        fig = px.scatter(d, x="x", y="y", text="tm", color="team", color_discrete_map=TEAM_COLORS,
                         labels={"x": f"Style axis 1 ({var[0] * 100:.0f}%)", "y": f"Style axis 2 ({var[1] * 100:.0f}%)"}, title="Team style map")
        fig.update_traces(textposition="top center", marker=dict(size=14))
        fig.update_layout(showlegend=False)
        txt = f"{distinct} sits furthest from the pack; the two axes capture {sum(var) * 100:.0f}% of the style differences among the 8 teams."
        return fig, txt
    block("8. Team style map", c8, height=450)

with st.expander("Every batter and bowler with their role"):
    t = pd.concat([Q.assign(kind="Batter")[["name", "team", "kind", "role", "runs", "sr"]], V.assign(kind="Bowler", runs=V.wkts, sr=V.econ)[["name", "team", "kind", "role", "runs", "sr"]]])
    t.columns = ["Player", "Team", "Kind", "Role", "Runs / wickets", "SR / economy"]
    st.dataframe(t.round(1).sort_values(["Kind", "Role"]), hide_index=True)
