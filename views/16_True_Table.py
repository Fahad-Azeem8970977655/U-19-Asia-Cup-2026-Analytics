import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS
from utils.truetable import match_table, group_tables, simulate
from utils.winprob import fit_model

D = page_setup("True Table", "📊", "Points the group stage 'deserved' given the targets set, how lucky each result was, and what a replay would look like")
st.caption("This page always uses all 15 matches (it ignores the stage filter). Method: after the first innings the win-probability model gives the chasing side "
           "a chance of success given the target (p_break). Expected points = 2 x that chance for the chaser and 2 x (1 - chance) for the defender. "
           "'Luck' = actual points minus expected points: results better or worse than an average chase from that position. It mixes luck with real "
           "chasing/defending skill, and 12 group matches is a small sample.")

model = fit_model(D["balls_all"])
MT = match_table(D["balls_all"], D["matches_all"], model)
G = group_tables(MT, D["standings"])
teams, grp, pts, qual = simulate(MT)
res = pd.DataFrame({"team": teams, "group": [grp[t] for t in teams], "mean_pts": pts.mean(0), "p5": np.percentile(pts, 5, axis=0),
                    "p95": np.percentile(pts, 95, axis=0), "p_qual": qual.mean(0)}).merge(G[["team", "points", "actual_rank"]], on="team")
res["qualified"] = res.actual_rank <= 2
actual_q = set(res[res.qualified].team)
same_four = float(np.mean([set(np.array(teams)[qual[k]]) == actual_q for k in range(len(pts))]))

# ---------------------------------------------------------------- KPIs
upsets = MT[MT.p_winner < 0.5]
lucky = G.sort_values("luck_pts", ascending=False).iloc[0]
unl = G.sort_values("luck_pts").iloc[0]
close = MT.sort_values("winner_low").iloc[0]
kpi_row([("🧾", "Group matches", int(MT.stage.isin(["Group A", "Group B"]).sum())),
         ("🎲", "Wins as the underdog", f"{len(upsets)} of {len(MT)}", "Matches won by the side the target had made the underdog (under 50%) at the break"),
         ("🍀", "Most over-achieving", f"{short(lucky.team)} ({lucky.luck_pts:+.1f} pts)"),
         ("😬", "Most under-achieving", f"{short(unl.team)} ({unl.luck_pts:+.1f} pts)"),
         ("🔁", "Same 4 semi-finalists in a replay", f"{same_four * 100:.0f}%", "Share of 5,000 simulated group stages with exactly the real qualifiers"),
         ("😮‍💨", "Closest call", f"{close.label.split(' (')[0]} ({close.winner_low * 100:.1f}%)", "Lowest win chance the eventual winner ever had")])

rk = G[G.actual_rank != G.true_rank]
takeaways([f"A replay of the group stage from the same targets produces the same four semi-finalists only <b>{same_four * 100:.0f}%</b> of the time (about 1 in {max(round(1 / max(same_four, 0.001)), 1)}).",
           f"<b>{lucky.team}</b> took {lucky.luck_pts:+.1f} more points than the targets suggested; <b>{unl.team}</b> {unl.luck_pts:+.1f}.",
           (f"By expected points {len(rk)} teams would sit in a different position: " + "; ".join(f"{r.team} ({int(r.actual_rank)} to {int(r.true_rank)})" for r in rk.itertuples()) + ".") if len(rk) else
           "The expected-points table would give the same group order as the real one."])

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        d = G.sort_values(["group", "points"], ascending=[True, False]).copy()
        d["tm"] = d.team.map(short)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=d.tm, y=d.points, name="Actual points", marker_color="#0B1F3A"))
        fig.add_trace(go.Bar(x=d.tm, y=d.exp_pts, name="Expected points", marker_color="#0F766E",
                             text=d.exp_pts.round(1), textposition="outside"))
        fig.update_layout(barmode="group", title="Group stage: actual vs expected points", yaxis_title="Points")
        gap = d.assign(g=d.points - d.exp_pts).sort_values("g")
        txt = (f"Largest gap: {gap.iloc[-1].team} {int(gap.iloc[-1].points)} actual vs {gap.iloc[-1].exp_pts:.1f} expected; "
               f"{gap.iloc[0].team} {int(gap.iloc[0].points)} vs {gap.iloc[0].exp_pts:.1f}. Totals match overall ({int(d.points.sum())} points) by construction, so one team's gain is another's loss.")
        return fig, txt
    block("1. Actual vs expected points", c1)

with r:
    def c2():
        d = G.sort_values("luck_pts").copy()
        d["tm"] = d.team.map(short)
        d["Result"] = np.where(d.luck_pts >= 0, "Better than the targets suggested", "Worse than the targets suggested")
        fig = px.bar(d, x="luck_pts", y="tm", color="Result", orientation="h", text=d.luck_pts.round(1),
                     color_discrete_map={"Better than the targets suggested": "#2f9e44", "Worse than the targets suggested": "#e03131"},
                     labels={"luck_pts": "Actual minus expected points", "tm": ""}, title="The luck index")
        txt = (f"{lucky.team} gained the most ({lucky.luck_pts:+.1f}); {unl.team} lost the most ({unl.luck_pts:+.1f}). "
               "Two points = one win, so a +2 team effectively won an extra match against the odds.")
        return fig, txt
    block("2. Who over- and under-achieved?", c2)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        fig = go.Figure()
        for gname, off in [("Group A", 0), ("Group B", 3)]:
            d = G[G.group == gname]
            for t in d.itertuples():
                fig.add_trace(go.Scatter(x=[off, off + 1], y=[t.actual_rank, t.true_rank], mode="lines+markers+text",
                                         text=[f"{short(t.team)}", f"{short(t.team)}"], textposition=["middle left", "middle right"],
                                         line=dict(color="#e03131" if t.actual_rank != t.true_rank else "#adb5bd", width=3),
                                         marker=dict(size=9), showlegend=False, hoverinfo="text"))
        fig.update_yaxes(autorange="reversed", dtick=1, title="Position")
        fig.update_xaxes(tickvals=[0, 1, 3, 4], ticktext=["A: actual", "A: expected", "B: actual", "B: expected"], range=[-0.8, 4.8])
        fig.update_layout(title="Table positions: actual vs expected points (red = changes place)")
        txt = (("Changes of place: " + "; ".join(f"{short(r.team)} {int(r.actual_rank)} to {int(r.true_rank)}" for r in rk.itertuples()) + ". ")
               if len(rk) else "No team changes place. ") + "Ties on expected points are broken by net run rate."
        return fig, txt
    block("3. Actual table vs expected table", c3, height=420)

with r:
    def c4():
        d = MT.sort_values("p_winner").copy()
        d["lbl"] = d.match_no.astype(str) + ". " + d.label
        d["Verdict"] = np.where(d.p_winner < 0.5, "Won as the underdog", "Won as the favourite")
        fig = px.bar(d, x="p_winner", y="lbl", color="Verdict", orientation="h",
                     color_discrete_map={"Won as the underdog": "#e03131", "Won as the favourite": "#2f9e44"},
                     labels={"p_winner": "Chance the eventual winner had at the end of the first innings", "lbl": ""},
                     title="Result vs the target: how likely was each winner?")
        fig.update_xaxes(tickformat=".0%", range=[0, 1.02])
        fig.add_vline(x=0.5, line_dash="dash")
        u = d.iloc[0]
        txt = (f"{len(upsets)} matches were won by the side the target had made the underdog (a 47% chance is close to a coin-flip): " + ", ".join(f"{x.label.split(' (')[0]} ({x.p_winner * 100:.0f}%)" for x in upsets.sort_values("p_winner").itertuples()) +
               f". Biggest: {u.label} ({u.p_winner * 100:.0f}%).")
        return fig, txt
    block("4. Winners: favourites or underdogs?", c4, height=520)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        d = MT.sort_values("winner_low", ascending=False).copy()
        d["lbl"] = d.match_no.astype(str) + ". " + d.label
        d["Winner"] = np.where(d.chase_win, d.chaser, d.defender)
        fig = px.bar(d, x="winner_low", y="lbl", color="Winner", orientation="h", color_discrete_map=TEAM_COLORS,
                     labels={"winner_low": "Lowest win chance the winner ever had", "lbl": ""}, title="Closest calls: how near was the winner to losing?")
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(autorange="reversed")
        worst = d.sort_values("winner_low").head(3)
        txt = ("Tightest escapes: " + "; ".join(f"{x.label.split(' (')[0]} ({x.winner_low * 100:.1f}% at the lowest point)" for x in worst.itertuples()) +
               ". Winners who never dropped below 90% were never really in danger.")
        return fig, txt
    block("5. Closest calls", c5, height=520)

with r:
    def c6():
        d = res.sort_values(["group", "p_qual"], ascending=[True, False]).copy()
        d["tm"] = d.team.map(short)
        d["Actually qualified"] = np.where(d.qualified, "Yes", "No")
        fig = px.bar(d, x="tm", y="p_qual", color="Actually qualified", facet_col="group", text=(d.p_qual * 100).round(0).astype(int).astype(str) + "%",
                     color_discrete_map={"Yes": "#0F766E", "No": "#adb5bd"}, labels={"p_qual": "Chance of finishing top 2 in a replay", "tm": ""},
                     title="Replay odds: how likely was each team to qualify?")
        fig.update_xaxes(matches=None)
        fig.update_yaxes(tickformat=".0%")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        low = res[res.qualified].sort_values("p_qual").iloc[0]
        high = res[~res.qualified].sort_values("p_qual").iloc[-1]
        txt = (f"The least likely qualifier was {low.team} ({low.p_qual * 100:.0f}% in replays); the most likely team to miss out was {high.team} ({high.p_qual * 100:.0f}%). "
               "Replays use p_break as each match's win chance and break points ties at random (the real tie-break is net run rate).")
        return fig, txt
    block("6. Replay: qualification odds", c6, height=520)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        d = res.sort_values("mean_pts").copy()
        d["tm"] = d.team.map(short)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.tm, y=d.mean_pts, mode="markers", name="Replay average", marker=dict(size=11, color="#0F766E"),
                                 error_y=dict(type="data", symmetric=False, array=d.p95 - d.mean_pts, arrayminus=d.mean_pts - d.p5, color="#0F766E")))
        fig.add_trace(go.Scatter(x=d.tm, y=d.points, mode="markers", name="Actual points", marker=dict(size=13, color="#0B1F3A", symbol="diamond")))
        fig.update_layout(title="Replay range of points (5th to 95th percentile) vs actual", yaxis_title="Points")
        out = d[(d.points < d.p5) | (d.points > d.p95)]
        txt = (f"{len(out)} teams finished outside their 90% replay range" + (": " + ", ".join(out.team) if len(out) else "") +
               ". Group stages of three matches give very wide ranges, so most results sit comfortably inside them.")
        return fig, txt
    block("7. Where actual points sit in the replay range", c7, height=420)

with r:
    def c8():
        rows = []
        for r_ in MT.itertuples():
            for t, won in [(r_.winner, 1), (r_.chaser if r_.winner == r_.defender else r_.defender, 0)]:
                rows.append((t, bool(r_.cushion <= 25), won))
        d = pd.DataFrame(rows, columns=["team", "close", "won"])
        t = d.groupby(["team", "close", "won"]).size().reset_index(name="n")
        t["Type"] = np.where(t.close, "Narrow match", "Comfortable match") + np.where(t.won == 1, ": won", ": lost")
        t["tm"] = t.team.map(short)
        fig = px.bar(t, x="tm", y="n", color="Type", barmode="stack", labels={"n": "Matches", "tm": ""},
                     color_discrete_map={"Narrow match: won": "#2f9e44", "Narrow match: lost": "#e03131",
                                         "Comfortable match: won": "#a9d6b5", "Comfortable match: lost": "#f4b6b6"},
                     title="Narrow vs comfortable results by team (all 15 matches)")
        cw = d[d.close & (d.won == 1)].groupby("team").size()
        cl = d[d.close & (d.won == 0)].groupby("team").size()
        txt = (f"{int((MT.cushion <= 25).sum())} of {len(MT)} matches were narrow (winning cushion of 25% or less: balls to spare for a chase, runs margin for a defence). "
               f"Teams with narrow wins: {', '.join(short(x) for x in cw.index)}; narrow losses: {', '.join(short(x) for x in cl.index)}.")
        return fig, txt
    block("8. Narrow matches: who won the coin-flips?", c8, height=420)

with st.expander("Full True Table"):
    t = G.sort_values(["group", "points", "nrr"], ascending=[True, False, False])[["group", "team", "played", "won", "points", "exp_wins", "exp_pts", "luck_pts", "nrr", "actual_rank", "true_rank"]].copy()
    t.columns = ["Group", "Team", "Played", "Won", "Points", "Expected wins", "Expected points", "Luck (points)", "NRR", "Actual position", "Expected position"]
    st.dataframe(t.round(2), hide_index=True)
with st.expander("Match-by-match expectations"):
    t = MT[["match_no", "label", "chaser", "p_break", "chase_win", "p_winner", "winner_low"]].copy()
    t.columns = ["#", "Match", "Chasing side", "Chasing side's chance at the break", "Chase won", "Winner's chance at the break", "Winner's lowest chance"]
    st.dataframe(t.round(2), hide_index=True)
