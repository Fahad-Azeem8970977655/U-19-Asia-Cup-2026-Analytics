import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.common import kpi_row, page_setup, block, takeaways, short, raw_sheet, GROUP_COLORS, PHASE_COLORS
from utils.data import SHORT

D = page_setup("Ground & Timing", "🏟️", "Do the two grounds, the day of the tournament or the start time change how matches play out?")
M, I, B = D["matches"], D["innings"], D["balls"]

# start times come from the raw match sheet (the cleaned table keeps only the date)
raw = raw_sheet("ACC_Matches")
raw["start"] = raw.match_date.astype(str).str[11:16]
M = M.merge(raw[["match_id", "start"]], on="match_id", how="left")
M["gname"] = M.ground.str.replace("OCA ", "", regex=False).str.split(",").str[0]
M["afternoon"] = M.start != "09:00"
gmap = dict(zip(M.match_id, M.gname))
I = I.assign(gname=I.match_id.map(gmap))
B = B.assign(gname=B.match_id.map(gmap), day=B.match_id.map(dict(zip(M.match_id, M.day))))

n_aft = int(M.afternoon.sum())
st.caption(f"Start times: {int((~M.afternoon).sum())} matches began at 09:00 and {n_aft} at {', '.join(M[M.afternoon].start.unique()) or 'another time'}. "
           "A morning-vs-afternoon comparison is therefore NOT possible with one afternoon match; timing here means the day of the tournament. "
           "With 7-8 matches per ground and different teams at each, every difference below is a hint, not a proof.")

# ---------------------------------------------------------------- KPIs
gs = sorted(M.gname.unique())
cards = []
for g in gs:
    m = M[M.gname == g]
    cards.append(("🏟️", f"{g}", f"{len(m)} matches | {m.inn1_runs.mean():.0f} avg 1st inns"))
aft = M[M.afternoon]
cards.append(("🌤️", "Afternoon start", f"{short(aft.iloc[0].team1)} v {short(aft.iloc[0].team2)} ({aft.iloc[0].start})" if len(aft) else "none"))
cards.append(("🎯", "Chase win %", ", ".join(f"{g}: {M[M.gname == g].chase_win.mean() * 100:.0f}%" for g in gs)))
cards.append(("📅", "Tournament days", int(M.day.max())))
kpi_row(cards)

by = I.groupby("gname").apply(lambda x: x.runs.sum() / x.balls.sum() * 6, include_groups=False)
a, b_ = (gs + [None, None])[:2]
takeaways([f"Run rate: {a} {by[a]:.2f} vs {b_} {by[b_]:.2f} runs per over." if b_ else "",
           "Chase win rate: " + ", ".join(f"{g} {M[M.gname == g].chase_win.sum()}/{len(M[M.gname == g])}" for g in gs) + ".",
           f"Only {n_aft} match started in the afternoon, so no conclusion about start times is possible; the page flags it on the day trend."])

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        t = I.groupby(["gname", "innings"]).apply(lambda x: x.runs.sum() / x.balls.sum() * 6, include_groups=False).reset_index(name="rr")
        t["Innings"] = t.innings.map({1: "Batting first", 2: "Chasing"})
        fig = px.bar(t, x="gname", y="rr", color="Innings", barmode="group", text=t.rr.round(2), color_discrete_sequence=["#1f6fd1", "#0F766E"],
                     labels={"gname": "", "rr": "Runs per over"}, title="Scoring rate by ground and innings")
        p = t.pivot(index="gname", columns="Innings", values="rr")
        gap = (p["Chasing"] - p["Batting first"]).sort_values()
        txt = (f"At {gap.index[-1]} chasing sides scored {gap.iloc[-1]:+.2f} runs/over more than sides batting first; at {gap.index[0]} the gap was {gap.iloc[0]:+.2f}. "
               "Chasing innings include early finishes, which raise their run rate.")
        return fig, txt
    block("1. Does a ground favour batting first or chasing?", c1)

with r:
    def c2():
        L = B[B.legal_ball == 1]
        t = L.groupby(["gname", "phase"], observed=True).apply(lambda x: x.total_runs.sum() / len(x) * 6, include_groups=False).reset_index(name="rr")
        fig = px.bar(t, x="phase", y="rr", color="gname", barmode="group", text=t.rr.round(2), category_orders={"phase": ["Powerplay", "Middle", "Death"]},
                     color_discrete_sequence=["#0B1F3A", "#e8590c"], labels={"phase": "", "rr": "Runs per over", "gname": "Ground"}, title="Scoring by phase at each ground")
        p = t.pivot(index="phase", columns="gname", values="rr")
        d = (p[gs[0]] - p[gs[1]]) if len(gs) > 1 else None
        txt = (f"Largest gap in the {d.abs().idxmax()} ({gs[0]} minus {gs[1]}: {d[d.abs().idxmax()]:+.2f} runs/over)." if d is not None else "")
        return fig, txt
    block("2. Phase scoring by ground", c2)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        L = B[(B.legal_ball == 1)].dropna(subset=["bowler_group"])
        t = L.groupby(["gname", "bowler_group"]).agg(n=("legal_ball", "size"), r=("bowler_runs", "sum"), w=("bowler_wicket", "sum")).reset_index()
        t["Economy"] = t.r / t.n * 6
        t["Wickets per 100 balls"] = t.w / t.n * 100
        long = t.melt(id_vars=["gname", "bowler_group", "n"], value_vars=["Economy", "Wickets per 100 balls"], var_name="Metric", value_name="Value")
        fig = px.bar(long, x="bowler_group", y="Value", color="gname", barmode="group", facet_col="Metric", hover_data=["n"],
                     color_discrete_sequence=["#0B1F3A", "#e8590c"], labels={"bowler_group": "", "gname": "Ground"}, title="Pace and spin at each ground")
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        sp = t[t.bowler_group == "Spin"].set_index("gname")
        txt = (f"Spin economy: " + ", ".join(f"{g} {sp.loc[g, 'Economy']:.2f}" for g in gs) + "; spin wickets per 100 balls: " + ", ".join(f"{g} {sp.loc[g, 'Wickets per 100 balls']:.1f}" for g in gs) + ".")
        return fig, txt
    block("3. Does spin work better at one ground?", c3)

with r:
    def c4():
        F = B[B.ball_faced == 1]
        t = F.groupby("gname").agg(fours=("is_four", "sum"), sixes=("is_six", "sum"), dots=("bat_dot", "mean"), balls=("batter_runs", "size")).reset_index()
        mc = M.groupby("gname").size()
        t["Fours per match"] = t.fours / t.gname.map(mc)
        t["Sixes per match"] = t.sixes / t.gname.map(mc)
        t["Dot-ball %"] = t.dots * 100
        long = t.melt(id_vars="gname", value_vars=["Fours per match", "Sixes per match", "Dot-ball %"], var_name="Metric", value_name="Value")
        fig = px.bar(long, x="gname", y="Value", color="Metric", barmode="group", text=long.Value.round(1), facet_col="Metric",
                     color_discrete_sequence=["#f0a500", "#e03131", "#868e96"], labels={"gname": ""}, title="Boundaries and dots at each ground")
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_layout(showlegend=False)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        w = t.sort_values("Sixes per match").iloc[-1]
        txt = f"{w.gname} produced more sixes per match ({w['Sixes per match']:.1f}); dot-ball share {', '.join(f'{r.gname} {r['Dot-ball %']:.0f}%' for _, r in t.iterrows())}."
        return fig, txt
    block("4. Boundaries and dots by ground", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        d = M.copy()
        d["Start"] = np.where(d.afternoon, "Afternoon start", "09:00 start")
        fig = px.scatter(d, x="day", y="total_runs", color="gname", symbol="Start", hover_name="label", color_discrete_sequence=["#0B1F3A", "#e8590c"],
                         labels={"day": "Tournament day", "total_runs": "Total runs in the match", "gname": "Ground"}, title="Runs per match across the tournament")
        fig.update_traces(marker=dict(size=13))
        k = np.polyfit(d.day, d.total_runs, 1)
        xs = np.linspace(d.day.min(), d.day.max(), 10)
        fig.add_trace(go.Scatter(x=xs, y=k[0] * xs + k[1], mode="lines", line=dict(dash="dot", color="#868e96"), name="Trend"))
        txt = (f"Trend: {k[0]:+.0f} runs per match for each extra day (correlation {d.day.corr(d.total_runs):+.2f}, {len(d)} matches). "
               + ("That is weak and could easily be noise." if abs(d.day.corr(d.total_runs)) < 0.5 else "That is a notable trend, but the knockouts feature stronger teams."))
        return fig, txt
    block("5. Do scores change as the tournament goes on?", c5)

with r:
    def c6():
        L = B[(B.legal_ball == 1)].dropna(subset=["bowler_group"]).copy()
        L["Period"] = pd.cut(L.day, [0, 4, 8, 99], labels=["Days 1-4", "Days 5-8", "Day 9+"])
        t = L.groupby(["Period", "bowler_group"], observed=True).agg(n=("legal_ball", "size"), r=("bowler_runs", "sum"), w=("bowler_wicket", "sum")).reset_index()
        t["Economy"] = t.r / t.n * 6
        fig = px.bar(t, x="Period", y="Economy", color="bowler_group", barmode="group", color_discrete_map=GROUP_COLORS, text=t.Economy.round(2),
                     hover_data=["n"], labels={"bowler_group": ""}, title="Pace and spin economy as pitches wear")
        sp = t[t.bowler_group == "Spin"].set_index("Period").Economy
        txt = (f"Spin economy by period: " + ", ".join(f"{k} {v:.2f}" for k, v in sp.items()) + ". Matches in later periods also involve different teams, so wear is not isolated.")
        return fig, txt
    block("6. Spin and pace as the days pass", c6)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        d = M.copy()
        d["Choice"] = d.toss_decision.map({"Bat": "Chose to bat", "Field": "Chose to field"})
        d["Outcome"] = np.where(d.chase_win, "Chasing side won", "Defending side won")
        t = d.groupby(["gname", "Choice", "Outcome"]).size().reset_index(name="n")
        fig = px.bar(t, x="Choice", y="n", color="Outcome", facet_col="gname", barmode="stack", text="n",
                     color_discrete_map={"Chasing side won": "#0F766E", "Defending side won": "#1f6fd1"}, labels={"n": "Matches", "Choice": ""},
                     title="Toss decisions and results at each ground")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        f = d.groupby("gname").apply(lambda x: (x.toss_decision == "Field").mean() * 100, include_groups=False)
        txt = "Share of toss winners choosing to field: " + ", ".join(f"{g} {v:.0f}%" for g, v in f.items()) + "."
        return fig, txt
    block("7. Toss behaviour by ground", c7)

with r:
    def c8():
        rows = []
        for m in M.itertuples():
            for t in (m.team1, m.team2):
                rows.append((short(t), m.gname))
        d = pd.DataFrame(rows, columns=["team", "gname"]).groupby(["team", "gname"]).size().unstack(fill_value=0)
        fig = px.imshow(d, text_auto=True, aspect="auto", color_continuous_scale="Blues", labels=dict(color="Matches", x="Ground", y="Team"),
                        title="Who played where? (why ground differences are hard to isolate)")
        lop = d[(d.min(axis=1) == 0)]
        txt = (f"{len(lop)} of {len(d)} teams played at only one ground, so ground effects are mixed up with team strength: "
               + ", ".join(lop.index) + ".")
        return fig, txt
    block("8. Teams by ground", c8)

with st.expander("Match list with ground, start time and totals"):
    t = M.sort_values("match_no")[["match_no", "stage", "date", "gname", "start", "team1", "team2", "inn1_runs", "inn2_runs", "result"]].copy()
    t["date"] = t.date.dt.strftime("%d %b")
    t.columns = ["#", "Stage", "Date", "Ground", "Start", "Team 1", "Team 2", "Inn 1", "Inn 2", "Result"]
    st.dataframe(t, hide_index=True)
