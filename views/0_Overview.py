import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, table, safe, short, TEAM_COLORS

D = page_setup("Tournament Overview", "🏆", "DP World Men's U19 Asia Cup 2026 | the story of the tournament in 7 views", home=True)
M, I, B = D["matches"], D["innings"], D["balls"]

# ------------------------------------------------------------------ KPI strip
kpi_row([("🏏", "Matches", len(M)), ("🏃", "Runs scored", f"{int(I.runs.sum()):,}"),
         ("⚡", "Run rate", f"{I.runs.sum() / I.balls.sum() * 6:.2f}", "Runs per over, all innings"),
         ("💥", "Boundaries (4s+6s)", f"{int(I.fours.sum() + I.sixes.sum())}"),
         ("⚫", "Dot-ball %", f"{I.dots.sum() / I.balls.sum() * 100:.1f}%"),
         ("🎯", "Chase win %", f"{M.chase_win.mean() * 100:.0f}%", "Share of matches won by the side batting second")])

# ------------------------------------------------------------ top takeaways
toss_w = int(M.toss_winner_won.sum())
first = I[I.innings == 1]
tk = []
tk.append(f"The toss was no edge: toss winners won only <b>{toss_w} of {len(M)}</b> matches "
          f"({toss_w / len(M) * 100:.0f}%).")
tk.append(f"Chasing teams won <b>{int(M.chase_win.sum())} of {len(M)}</b>, even though only "
          f"{int((M.toss_decision == 'Field').sum())} captains who won the toss chose to field.")
close = M[M.close]
if len(close):
    tk.append(f"Only <b>{len(close)}</b> match(es) were genuinely close: " + ", ".join(close.label) + ".")
big = M.loc[M.total_runs.idxmax()]
tk.append(f"Highest-scoring game: <b>{big.label}</b> with {int(big.total_runs)} runs in the match.")
takeaways(tk)

# ------------------------------------------------------------------- row 1
left, right = st.columns(2)

with left:
    def b1():
        s = D["standings"].copy()
        s["short"] = s.team.map(short)
        s = s.sort_values(["group", "points", "nrr"], ascending=[True, False, False])
        fig = px.bar(s, x="short", y="nrr", color="group", text=s.points.map(lambda p: f"{p} pts"),
                     labels={"short": "", "nrr": "Net run rate"}, title="Net run rate and points by group",
                     color_discrete_sequence=["#1f6fd1", "#1b8a3c"])
        fig.update_traces(textposition="outside")
        top = s.sort_values("nrr").iloc[-1]
        bot = s.sort_values("nrr").iloc[0]
        txt = (f"{top.team} (NRR {top.nrr:+.2f}) and {bot.team} ({bot.nrr:+.2f}) sit at opposite extremes. "
               "NRR separates teams level on points, so margins of victory counted.")
        return fig, txt
    block("1. Group tables: who really dominated", b1)

with right:
    def b2():
        d = M.sort_values("match_no").copy()
        d["How"] = np.where(d.chase_win, "Chased down", "Defended")
        d["label2"] = d.match_no.astype(str) + ". " + d.label
        fig = px.bar(d, x="cushion", y="label2", color="How", orientation="h",
                     color_discrete_map={"Chased down": "#1b8a3c", "Defended": "#1f6fd1"},
                     labels={"cushion": "Winning cushion %", "label2": ""},
                     title="Winning cushion (chase: balls to spare % | defend: runs margin % of score)")
        fig.update_yaxes(autorange="reversed")
        thin = d.sort_values("cushion").head(3)
        txt = ("Thinnest wins: " + "; ".join(f"{r.label} ({r.cushion:.0f}%)" for r in thin.itertuples()) +
               ". A 0% cushion means the chase needed every single ball.")
        return fig, txt
    block("2. Margin of victory: how safe was each win?", b2, height=460)

# ------------------------------------------------------------------- row 2
left, right = st.columns(2)

with left:
    def b3():
        d = M.copy()
        d["decision"] = d.toss_decision.map({"Bat": "Chose to bat", "Field": "Chose to field"})
        t = d.groupby("decision").agg(matches=("match_id", "size"), won=("toss_winner_won", "sum")).reset_index()
        t["lost"] = t.matches - t.won
        long = t.melt(id_vars="decision", value_vars=["won", "lost"], var_name="Toss winner", value_name="Matches")
        long["Toss winner"] = long["Toss winner"].map({"won": "went on to win", "lost": "went on to lose"})
        fig = px.bar(long, x="decision", y="Matches", color="Toss winner", barmode="stack", text="Matches",
                     color_discrete_map={"went on to win": "#1b8a3c", "went on to lose": "#e03131"},
                     labels={"decision": ""}, title="Toss decision vs outcome")
        bat = t[t.decision == "Chose to bat"]
        fld = t[t.decision == "Chose to field"]
        txt = ("Toss winners who chose to bat won "
               f"{int(bat.won.sum()) if len(bat) else 0} of {int(bat.matches.sum()) if len(bat) else 0}; those who chose to field won "
               f"{int(fld.won.sum()) if len(fld) else 0} of {int(fld.matches.sum()) if len(fld) else 0}. "
               "Winning the toss is not the same as winning the match.")
        return fig, txt
    block("3. The toss myth", b3)

with right:
    def b4():
        d = first.merge(M[["match_id", "chase_win", "label"]], on="match_id")
        d["Result"] = np.where(d.chase_win, "Chasing side won", "Defending side won")
        fig = px.scatter(d, x="runs", y="wkts", color="Result", size="rr", hover_name="label",
                         color_discrete_map={"Chasing side won": "#1b8a3c", "Defending side won": "#1f6fd1"},
                         labels={"runs": "First-innings total", "wkts": "Wickets lost"},
                         title="First-innings score vs result (bubble = run rate)")
        fig.add_vline(x=250, line_dash="dash", annotation_text="250", annotation_position="top")
        ge250 = d[d.runs >= 250]
        lt250 = d[d.runs < 250]
        d_hi = (~ge250.chase_win).mean() if len(ge250) else 0
        d_lo = (~lt250.chase_win).mean() if len(lt250) else 0
        txt = (f"Totals of 250+ were defended {int((~ge250.chase_win).sum())}/{len(ge250)} times; "
               f"below 250 the defending side won {int((~lt250.chase_win).sum())}/{len(lt250)}."
               + (" 250 looks like the tipping point in this event." if d_hi > d_lo else ""))
        return fig, txt
    block("4. The par score: where does a total become safe?", b4)

# ------------------------------------------------------------------- row 3
left, right = st.columns(2)

with left:
    def b5():
        bat = I.groupby("team").agg(runs=("runs", "sum"), balls=("balls", "sum"), lost=("wkts", "sum")).reset_index()
        bat["bat_rr"] = bat.runs / bat.balls * 6
        bowl = I.groupby("opp").agg(runs=("runs", "sum"), balls=("balls", "sum"), taken=("wkts", "sum")).reset_index()
        bowl["bowl_econ"] = bowl.runs / bowl.balls * 6
        t = bat.merge(bowl, left_on="team", right_on="opp", suffixes=("", "_b"))
        t["net"] = t.bat_rr - t.bowl_econ
        fig = px.scatter(t, x="bat_rr", y="bowl_econ", text=t.team.map(short), size=t.net.abs() + 0.5,
                         color="team", color_discrete_map=TEAM_COLORS,
                         labels={"bat_rr": "Runs per over scored", "bowl_econ": "Runs per over conceded"},
                         title="Balance of power: scoring vs conceding")
        fig.update_traces(textposition="top center")
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(showlegend=False)
        best = t.sort_values("net").iloc[-1]
        txt = (f"{best.team} had the best scoring-minus-conceding gap ({best.net:+.2f} runs/over). "
               "Top-right (after the axis flip) is the sweet spot: score fast, concede slowly.")
        return fig, txt
    block("5. Team balance: batting vs bowling", b5)

with right:
    def b6():
        rows = []
        for r in M.itertuples():
            rows.append((r.winner, "Won chasing" if r.chase_win else "Won defending"))
        d = pd.DataFrame(rows, columns=["team", "How"])
        t = d.groupby(["team", "How"]).size().reset_index(name="wins")
        fig = px.bar(t, x="team", y="wins", color="How", text="wins", barmode="stack",
                     color_discrete_map={"Won chasing": "#1b8a3c", "Won defending": "#1f6fd1"},
                     labels={"team": ""}, title="Wins by method")
        top = t.groupby("team").wins.sum().sort_values(ascending=False)
        txt = (f"{top.index[0]} won the most matches ({int(top.iloc[0])}). "
               f"Chase wins total {int((t[t.How == 'Won chasing'].wins).sum())} vs "
               f"{int((t[t.How == 'Won defending'].wins).sum())} defending wins.")
        return fig, txt
    block("6. How teams win: chasing vs defending", b6)

# ------------------------------------------------------------------- row 4 (full width)


def b7():
    d = M.sort_values("match_no").copy()
    d["Stage"] = d.stage
    fig = go.Figure()
    fig.add_trace(go.Bar(x=d.match_no, y=d.inn1_runs, name="1st innings", marker_color="#1f6fd1"))
    fig.add_trace(go.Bar(x=d.match_no, y=d.inn2_runs, name="2nd innings", marker_color="#1b8a3c"))
    fig.add_trace(go.Scatter(x=d.match_no, y=d.total_runs, name="Match total", mode="lines+markers",
                             line=dict(color="#e03131", dash="dot")))
    fig.update_layout(barmode="group", xaxis_title="Match number (chronological)", yaxis_title="Runs",
                      title="Runs per innings across the tournament", xaxis=dict(dtick=1))
    ko = d[d.knockout]
    g = d[~d.knockout]
    txt = (f"Group games averaged {g.total_runs.mean():.0f} runs per match; knockouts averaged "
           f"{ko.total_runs.mean():.0f}. " if len(ko) and len(g) else f"Average runs per match in this selection: {d.total_runs.mean():.0f}. ")
    txt += "The highest match aggregate of the event came in the Final." if \
        M.loc[M.total_runs.idxmax(), "stage"] == "Final" else ""
    return fig, txt


block("7. Tournament timeline: scoring heat by match", b7, height=420)

with st.expander("Full results table"):
    t = M[["match_no", "stage", "date", "ground", "team1", "team2", "toss_winner", "toss_decision", "result",
           "inn1_runs", "inn2_runs", "pom"]].copy()
    t["date"] = t.date.dt.strftime("%d %b")
    t.columns = ["#", "Stage", "Date", "Ground", "Team 1", "Team 2", "Toss won by", "Chose to", "Result",
                 "Inn 1", "Inn 2", "Player of the match"]
    table(t)
