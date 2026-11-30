import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, raw_sheet, TEAM_COLORS
from utils.nrr import clean_group_results, table, match_effect, needed_to_overtake, apply_edit

D = page_setup("Net Run Rate Simulator", "🧷", "Why the table ended as it did, what each match did to NRR, and what-if scorelines")
st.caption("Rule used (from your workbook): NRR = runs scored / overs faced minus runs conceded / overs bowled, and an ALL-OUT innings counts the full 50 overs. "
           "This page always uses all group matches (it ignores the stage filter).")

gr = clean_group_results(raw_sheet("ACC_Group_Results"))
M = D["matches_all"]
T = table(gr)
lab = dict(zip(M.match_id, M.label))
off = D["standings"].set_index("team").nrr
ok = float((T.set_index("team").nrr - off.reindex(T.team).values).abs().max()) if True else 0

def ov(x):                                    # 25.5 (overs.balls) -> 25 + 5/6
    o = np.floor(x)
    return o + np.round((x - o) * 10) / 6

gr["of_act"] = gr.overs_faced.map(ov)
gr["oa_act"] = gr.overs_bowled.map(ov)

# ---------------------------------------------------------------- KPIs
tight = []
for gname, g in T.groupby("group"):
    g = g.reset_index(drop=True)
    for i in range(len(g) - 1):
        if g.points[i] == g.points[i + 1]:
            tight.append((g.team[i], g.team[i + 1], abs(g.nrr[i] - g.nrr[i + 1])))
kpi_row([("🧷", "Group matches", gr.match_id.nunique()),
         ("✅", "Recomputed NRR matches official", f"within {ok:.4f}", "Maximum difference between this page's NRR and the official standings"),
         ("🥇", "Highest NRR", f"{short(T.sort_values('nrr').iloc[-1].team)} ({T.nrr.max():+.2f})"),
         ("📉", "Lowest NRR", f"{short(T.sort_values('nrr').iloc[0].team)} ({T.nrr.min():+.2f})"),
         ("🤝", "Teams level on points", f"{len(tight)} pair(s)" if tight else "none", "NRR only decides positions between teams level on points"),
         ("🏁", "Qualifiers (top 2 per group)", ", ".join(short(t) for t in T[T.position <= 2].team))])

tk = []
if not tight:
    tk.append("No two teams in the same group finished level on points, so <b>net run rate did not decide any position</b> in the group stage; "
              "it only shows how dominant each side was.")
else:
    tk.append("Teams level on points where NRR decided the order: " + "; ".join(f"{short(a)} ahead of {short(b)} by {g:.2f}" for a, b, g in tight) + ".")
nr = T.copy()
nr["rank_by_nrr"] = nr.groupby("group").nrr.rank(ascending=False).astype(int)
diff = nr[nr.rank_by_nrr != nr.position]
tk.append("Ranking by NRR alone would change " + (", ".join(f"{short(r.team)} ({r.position} to {r.rank_by_nrr})" for r in diff.itertuples()) if len(diff) else "nothing") + ".")
takeaways(tk)

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        d = T.copy()
        d["tm"] = d.team.map(short)
        fig = px.bar(d, x="tm", y="nrr", color="group", text=d.apply(lambda x: f"{int(x.points)} pts", axis=1),
                     color_discrete_sequence=["#1f6fd1", "#0F766E"], labels={"tm": "", "nrr": "Net run rate"}, title="Official net run rate and points")
        fig.update_traces(textposition="outside")
        top, bot = d.sort_values("nrr").iloc[-1], d.sort_values("nrr").iloc[0]
        txt = f"{top.team} ({top.nrr:+.2f}) and {bot.team} ({bot.nrr:+.2f}) are the extremes. The recomputed values equal the official table to within {ok:.4f}."
        return fig, txt
    block("1. The table, recomputed", c1)

with r:
    def c2():
        d = T.copy()
        d["tm"] = d.team.map(short)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=d.tm, y=d.rr_for, name="Runs scored per over", marker_color="#2f9e44"))
        fig.add_trace(go.Bar(x=d.tm, y=d.rr_against, name="Runs conceded per over", marker_color="#e03131"))
        fig.update_layout(barmode="group", title="NRR = scored per over minus conceded per over", yaxis_title="Runs per over")
        a = d.assign(g=d.rr_for - d.rr_against)
        txt = (f"NRR comes from both ends: {a.sort_values('rr_for').iloc[-1].team} scored fastest ({a.rr_for.max():.2f}), "
               f"{a.sort_values('rr_against').iloc[0].team} conceded slowest ({a.rr_against.min():.2f}).")
        return fig, txt
    block("2. Where each side's NRR comes from", c2)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        g = gr.groupby("team").agg(rf=("runs_for", "sum"), ra=("runs_against", "sum"), of=("of_act", "sum"), oa=("oa_act", "sum"),
                                   ofn=("overs_for_nrr", "sum"), oan=("overs_against_nrr", "sum")).reset_index()
        g["Official rule (all-out = 50 overs)"] = g.rf / g.ofn - g.ra / g.oan
        g["Actual overs used"] = g.rf / g.of - g.ra / g.oa
        long = g.melt(id_vars="team", value_vars=["Official rule (all-out = 50 overs)", "Actual overs used"], var_name="Method", value_name="nrr")
        long["tm"] = long.team.map(short)
        fig = px.bar(long, x="tm", y="nrr", color="Method", barmode="group", labels={"tm": "", "nrr": "NRR"},
                     color_discrete_sequence=["#0B1F3A", "#74c0fc"], title="The all-out rule: official NRR vs NRR from actual overs")
        g["gap"] = g["Official rule (all-out = 50 overs)"] - g["Actual overs used"]
        w, b = g.sort_values("gap").iloc[0], g.sort_values("gap").iloc[-1]
        txt = (f"The quota rule hurts {w.team} most ({w.gap:+.2f} NRR vs using actual overs) and helps {b.team} most ({b.gap:+.2f}). "
               "A side bowled out cheaply is charged for 50 overs it never faced, which lowers its runs per over.")
        return fig, txt
    block("3. What the all-out rule costs", c3)

with r:
    def c4():
        tsel = st.selectbox("Choose a team (chart 4)", sorted(gr.team.unique()), index=0)
        e = match_effect(gr, tsel)
        e["Match"] = e.match_id.map(lab).str.replace(r" \(Group .\)", "", regex=True)
        e["Effect"] = np.where(e.effect >= 0, "Raised NRR", "Lowered NRR")
        fig = px.bar(e, x="Match", y="effect", color="Effect", text=e.effect.round(2), color_discrete_map={"Raised NRR": "#2f9e44", "Lowered NRR": "#e03131"},
                     labels={"effect": "Change in team NRR caused by this match"}, title=f"{tsel}: what each match did to its NRR")
        best, worst = e.sort_values("effect").iloc[-1], e.sort_values("effect").iloc[0]
        txt = f"{best.Match} lifted NRR by {best.effect:+.2f}; {worst.Match} moved it {worst.effect:+.2f}. Effects are measured against the team's NRR from its other matches."
        return fig, txt
    block("4. Match-by-match effect on one team", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        rows = []
        for tm in gr.team.unique():
            e = match_effect(gr, tm)
            e["team"] = tm
            rows.append(e)
        e = pd.concat(rows)
        e["lbl"] = e.team.map(short) + " in " + e.match_id.map(lab).str.replace(r" \(Group .\)", "", regex=True)
        e["abs"] = e.effect.abs()
        top = e.sort_values("abs", ascending=False).head(10).sort_values("effect")
        fig = px.bar(top, x="effect", y="lbl", orientation="h", color="effect", color_continuous_scale="RdYlGn", range_color=[-3, 3],
                     labels={"effect": "NRR effect", "lbl": ""}, title="The ten biggest single-match NRR swings")
        fig.update_layout(coloraxis_showscale=False)
        t = top.sort_values("abs").iloc[-1]
        txt = f"Biggest swing: {t.lbl} ({t.effect:+.2f}). One heavy result can outweigh a team's other two matches combined."
        return fig, txt
    block("5. Matches that moved NRR the most", c5, height=430)

with r:
    def c6():
        gsel = st.radio("Group (chart 6)", ["Group A", "Group B"], horizontal=True)
        g = T[T.group == gsel].reset_index(drop=True)
        rows = []
        for i in range(1, len(g)):
            need = needed_to_overtake(g.iloc[i], g.iloc[i - 1])
            if need:
                rows.append((short(g.team[i]) + " over " + short(g.team[i - 1]), need["gap"], need["runs_more"], need["runs_less"], need["overs_faster"],
                             int(g.points[i]), int(g.points[i - 1])))
        d = pd.DataFrame(rows, columns=["Pair", "NRR gap", "Extra runs scored", "Fewer runs conceded", "Overs faster in a chase", "pts", "pts_above"])
        long = d.melt(id_vars=["Pair", "pts", "pts_above"], value_vars=["Extra runs scored", "Fewer runs conceded"], var_name="What it takes", value_name="Runs")
        fig = px.bar(long, x="Pair", y="Runs", color="What it takes", barmode="group", color_discrete_sequence=["#0F766E", "#e8590c"],
                     text=long.Runs.round(0).astype(int), labels={"Pair": "", "Runs": "Runs needed (if level on points)"},
                     title=f"{gsel}: what it would take to overtake the team above on NRR")
        w = d.sort_values("NRR gap").iloc[0]
        txt = (f"Closest pair, {w.Pair}: the NRR gap is {w['NRR gap']:.2f}. That is about {w['Extra runs scored']:.0f} more runs scored, or {w['Fewer runs conceded']:.0f} fewer conceded, "
               f"or finishing a chase {w['Overs faster in a chase']:.1f} overs sooner, spread over the whole group stage. These only matter when teams are level on points.")
        return fig, txt
    block("6. What would it take to overtake?", c6, height=430)

# ------------------------------------------------------------------ simulator
st.markdown("### What-if scoreline simulator")
st.caption("Pick a group match, change the scores and see the table, NRR and qualifiers update. Balls only matter if the chasing side reaches the target; "
           "otherwise the chasing innings counts as the full 50 overs.")
gm = M[M.stage.isin(["Group A", "Group B"])].sort_values("match_no")
opts = (gm.match_no.astype(str) + ". " + gm.label).tolist()
pick = st.selectbox("Group match to change", opts, index=0)
row = gm.iloc[opts.index(pick)]
mid = int(row.match_id)
first = row.first_bat
chaser = row.second_bat
B = D["balls_all"]
ch_balls = int(B[(B.match_id == mid) & (B.innings == 2)].legal_ball.sum())
r1 = int(gr[(gr.match_id == mid) & (gr.team == first)].runs_for.iloc[0])
r2 = int(gr[(gr.match_id == mid) & (gr.team == chaser)].runs_for.iloc[0])
c = st.columns(3)
n1 = c[0].slider(f"{short(first)} (batting first) runs", 0, 450, r1)
n2 = c[1].slider(f"{short(chaser)} (chasing) runs", 0, 450, r2)
nb = c[2].slider(f"{short(chaser)} balls used (if the target is reached)", 6, 300, min(max(ch_balls, 6), 300))

G2 = apply_edit(gr, mid, first, n1, n2, nb)
T2 = table(G2)
winner = first if n1 > n2 else (chaser if n2 > n1 else "Tie")
actual_winner = first if r1 > r2 else chaser
kpi_row([("🏏", "Scenario", f"{short(first)} {n1} v {short(chaser)} {n2}"),
         ("🏆", "Winner in the scenario", short(winner) if winner != "Tie" else "Tie (1 point each)"),
         ("📜", "Winner in real life", short(actual_winner)),
         ("🏁", "Qualifiers (top 2 per group)", ", ".join(short(t) for t in T2[T2.position <= 2].team)),
         ("🔄", "Teams changing position", int((T2.set_index("team").position != T.set_index("team").position).sum()))])

def s1():
    d = T.merge(T2[["team", "nrr", "points", "position"]], on="team", suffixes=("", "_new"))
    d["tm"] = d.team.map(short)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d.tm, y=d.nrr, name="Actual NRR", marker_color="#0B1F3A"))
    fig.add_trace(go.Bar(x=d.tm, y=d.nrr_new, name="Scenario NRR", marker_color="#0F766E",
                         text=d.apply(lambda x: f"{int(x.points_new)} pts, P{int(x.position_new)}", axis=1), textposition="outside"))
    fig.update_layout(barmode="group", title="Table after the scenario: NRR (labels = points and position)", yaxis_title="NRR")
    chg = d[(d.position != d.position_new)]
    big = d.assign(dd=(d.nrr_new - d.nrr).abs()).sort_values("dd").iloc[-1]
    txt = (("Position changes: " + "; ".join(f"{short(x.team)} {int(x.position)} to {int(x.position_new)}" for x in chg.itertuples()) + ". ") if len(chg) else "No team changes position. ") + \
          (f"Largest NRR move: {big.team} ({big.nrr:+.2f} to {big.nrr_new:+.2f})." if big.dd > 0 else "Move the sliders away from the real score to see an effect.")
    return fig, txt


block("7. The scenario table", s1, height=420)

with st.expander("Scenario table (full)"):
    t = T2.merge(T[["team", "points", "nrr", "position"]], on="team", suffixes=("", "_actual"))
    t = t[["group", "team", "played", "points", "nrr", "position", "points_actual", "nrr_actual", "position_actual"]]
    t.columns = ["Group", "Team", "Played", "Points (scenario)", "NRR (scenario)", "Position (scenario)", "Points (actual)", "NRR (actual)", "Position (actual)"]
    st.dataframe(t.round(3), hide_index=True)
