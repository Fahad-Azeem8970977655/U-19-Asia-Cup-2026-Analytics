import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS, PHASE_COLORS
from utils.labels import declutter_labels
from utils.impact import compute
from utils.winprob import fit_model

D = page_setup("Player Impact Rating", "🏅", "One number per player: runs added over an average player, batting and bowling together")
B = D["balls"]
model = fit_model(D["balls_all"])
R = compute(B, model)
V = R["V"]

min_inv = st.sidebar.slider("Min balls (faced + bowled)", 12, 150, 60, step=6)

team_of = {**dict(zip(D["bowl_tot"].name, D["bowl_tot"].team)), **dict(zip(D["bat_tot"].name, D["bat_tot"].team))}
P = R["players"].copy()
P["team"] = P.name.map(team_of)
Q = P[P.involvement >= min_inv].copy()

st.caption(f"How it works: every ball is compared with what an average player produced in the same phase. Batting impact = runs above average "
           f"minus the cost of extra dismissals; bowling impact = runs saved plus the value of extra wickets. A wicket is valued at "
           f"{V:.1f} runs (from the first-innings model). Impacts sum to zero across the tournament. "
           "Not adjusted for opposition strength, so runs against weaker sides count the same.")

# ---------------------------------------------------------------- KPIs
top = Q.sort_values("impact", ascending=False).iloc[0]
bb = Q[Q.bat_balls >= 30].sort_values("bat_impact", ascending=False).iloc[0]
bwl = Q[Q.bowl_balls >= 30].sort_values("bowl_impact", ascending=False).iloc[0]
ar = Q[(Q.bat_balls >= 30) & (Q.bowl_balls >= 30)].sort_values("impact", ascending=False)
kpi_row([("🏅", "Top impact", f"{top['name']} (+{top.impact:.0f})"),
         ("🏏", "Best batting impact", f"{bb['name']} (+{bb.bat_impact:.0f})"),
         ("🎯", "Best bowling impact", f"{bwl['name']} (+{bwl.bowl_impact:.0f})"),
         ("🔁", "Best all-rounder", f"{ar.iloc[0]['name']} (+{ar.iloc[0].impact:.0f})" if len(ar) else "n/a", "Faced and bowled 30+ balls each"),
         ("☝️", "Value of a wicket", f"{V:.1f} runs"),
         ("👥", "Players rated", len(Q), f"Players with {min_inv}+ balls faced or bowled")])

tk = [f"<b>{top['name']}</b> added the most value: <b>{top.impact:+.0f} runs</b> over an average player (±{top.se:.0f}).",
      f"{int((Q.impact - 2 * Q.se > 0).sum())} of {len(Q)} players are clearly above average (more than 2 standard errors); "
      f"{int((Q.impact + 2 * Q.se < 0).sum())} are clearly below. Most ratings sit inside the noise band, so rankings below the top few are soft."]
takeaways(tk)

# ------------------------------------------------------------------ row 1
def c1():
    d = Q.sort_values("impact", ascending=False).head(15).sort_values("impact")
    fig = go.Figure()
    fig.add_trace(go.Bar(y=d["name"], x=d.bat_impact, name="Batting", orientation="h", marker_color="#1f6fd1"))
    fig.add_trace(go.Bar(y=d["name"], x=d.bowl_impact, name="Bowling", orientation="h", marker_color="#e8590c"))
    fig.add_trace(go.Scatter(y=d["name"], x=d.impact, mode="markers", name="Total (±1 standard error)",
                             marker=dict(color="#0B1F3A", size=8), error_x=dict(type="data", array=d.se, color="#0B1F3A")))
    fig.update_layout(barmode="relative", title="Top 15 by total impact (runs added over an average player)", xaxis_title="Runs added")
    batters = int((d.bat_impact.abs() > d.bowl_impact.abs()).sum())
    txt = (f"{batters} of the top 15 earn most of their value with the bat, {15 - batters} with the ball. "
           f"The black dots with bars show ±1 standard error: players whose bar crosses zero cannot be separated from average with this little data.")
    return fig, txt


block("1. Impact leaderboard", c1, height=520)

l, r = st.columns(2)
with l:
    def c2():
        d = Q.copy()
        d["size"] = d.involvement
        d["lab"] = np.where((d.bat_balls >= 30) & (d.bowl_balls >= 30), d["name"], "")
        d = d.reset_index(drop=True)
        fig = px.scatter(d, x="bat_impact", y="bowl_impact", size="size", color="team", color_discrete_map=TEAM_COLORS,
                         hover_name="name", labels={"bat_impact": "Batting impact (runs)", "bowl_impact": "Bowling impact (runs)"},
                         title="Batters, bowlers and all-rounders (labelled: faced and bowled 30+ balls)", size_max=16)
        fig.update_traces(marker=dict(opacity=0.75, line=dict(color="white", width=0.5)))
        declutter_labels(fig, d, "bat_impact", "bowl_impact", "lab", size="size", plot_w=360, plot_h=340, size_max=16)
        fig.add_vline(x=0, line_dash="dot")
        fig.add_hline(y=0, line_dash="dot")
        both = d[(d.bat_impact > 0) & (d.bowl_impact > 0)]
        txt = (f"{len(both)} players are above average in BOTH disciplines"
               + (": " + ", ".join(both.sort_values("impact", ascending=False)["name"].head(4)) if len(both) else "") + ". The top-right corner is rare.")
        return fig, txt
    block("2. Two-way value map", c2, height=470)

with r:
    def c3():
        d = Q[Q.bat_balls >= 30].sort_values("bat_impact", ascending=False).head(12).sort_values("bat_impact")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=d["name"], x=d.bat_runs_above, name="Runs above average", orientation="h", marker_color="#1f6fd1"))
        fig.add_trace(go.Bar(y=d["name"], x=d.bat_wicket_term, name="Wicket-keeping value (fewer dismissals)", orientation="h", marker_color="#2f9e44"))
        fig.update_layout(barmode="relative", title="Top batters: where the impact comes from", xaxis_title="Runs")
        keep = d.sort_values("bat_wicket_term").iloc[-1]
        fast = d.sort_values("bat_runs_above").iloc[-1]
        txt = (f"{keep['name']} gained {keep.bat_wicket_term:+.0f} runs from getting out less often than an average batter (and {keep.bat_runs_above:+.0f} from scoring speed). "
               f"{fast['name']} gained the most from scoring speed ({fast.bat_runs_above:+.0f}). Strike rate alone cannot show the surviving part.")
        return fig, txt
    block("3. Batting impact: scoring vs surviving", c3, height=470)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c4():
        d = Q[Q.bowl_balls >= 30].sort_values("bowl_impact", ascending=False).head(12).sort_values("bowl_impact")
        fig = go.Figure()
        fig.add_trace(go.Bar(y=d["name"], x=d.bowl_runs_saved, name="Runs saved (economy)", orientation="h", marker_color="#e8590c"))
        fig.add_trace(go.Bar(y=d["name"], x=d.bowl_wicket_term, name="Wicket value", orientation="h", marker_color="#e03131"))
        fig.update_layout(barmode="relative", title="Top bowlers: economy vs wickets", xaxis_title="Runs")
        wk = d.sort_values("bowl_wicket_term").iloc[-1]
        ec = d.sort_values("bowl_runs_saved").iloc[-1]
        txt = (f"{wk['name']} added the most through wickets ({wk.bowl_wicket_term:+.0f} runs, economy {wk.bowl_runs_saved:+.0f}); "
               f"{ec['name']} added the most through economy ({ec.bowl_runs_saved:+.0f} runs saved, wickets {ec.bowl_wicket_term:+.0f}).")
        return fig, txt
    block("4. Bowling impact: containing vs striking", c4, height=470)

with r:
    def c5():
        d = Q.copy()
        d["se_rate"] = R["sd_ball"] / np.sqrt(d.involvement) * 100
        d["Signal"] = np.where(d.per100 > 2 * d.se_rate, "Clearly above average",
                               np.where(d.per100 < -2 * d.se_rate, "Clearly below average", "Within the noise"))
        fig = px.scatter(d, x="involvement", y="per100", color="Signal", hover_name="name",
                         color_discrete_map={"Clearly above average": "#2f9e44", "Clearly below average": "#e03131", "Within the noise": "#adb5bd"},
                         labels={"involvement": "Balls faced + bowled", "per100": "Impact per 100 balls"},
                         title="Is it skill or small-sample luck? (funnel: ±2 standard errors)")
        xs = np.linspace(max(d.involvement.min(), 12), d.involvement.max(), 60)
        for sgn in (1, -1):
            fig.add_trace(go.Scatter(x=xs, y=sgn * 2 * R["sd_ball"] / np.sqrt(xs) * 100, mode="lines", line=dict(color="#212529", dash="dot"),
                                     showlegend=False, hoverinfo="skip"))
        fig.add_hline(y=0)
        ab = d[d.Signal == "Clearly above average"].sort_values("per100", ascending=False)
        txt = (f"{len(ab)} players sit above the funnel: " + ", ".join(ab["name"].head(5)) + ". Dots inside the dotted lines could be average players "
               "who had a good tournament; the funnel narrows as players face or bowl more balls.")
        return fig, txt
    block("5. Skill or luck? The funnel plot", c5, height=470)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c6():
        t = P.groupby("team").agg(bat=("bat_impact", "sum"), bowl=("bowl_impact", "sum")).reset_index()
        t["total"] = t.bat + t.bowl
        t = t.sort_values("total")
        t["tm"] = t.team.map(short)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=t.tm, y=t.bat, name="Batting", marker_color="#1f6fd1"))
        fig.add_trace(go.Bar(x=t.tm, y=t.bowl, name="Bowling", marker_color="#e8590c"))
        fig.add_trace(go.Scatter(x=t.tm, y=t.total, mode="markers", name="Team total", marker=dict(color="#0B1F3A", size=10, symbol="diamond")))
        fig.update_layout(barmode="relative", title="Team impact: sum of every player's rating", yaxis_title="Runs added")
        st_ = D["standings"].set_index("team").nrr
        cc = np.corrcoef(t.team.map(st_).fillna(0), t.total)[0, 1] if t.team.map(st_).notna().sum() >= 4 else float("nan")
        best = t.iloc[-1]
        txt = (f"{best.team} had the highest team impact ({best.total:+.0f}), driven by "
               f"{'batting' if best.bat > best.bowl else 'bowling'}. Team totals track net run rate closely (correlation {cc:.2f} across 8 teams)." if not np.isnan(cc) else
               f"{best.team} had the highest team impact ({best.total:+.0f}).")
        return fig, txt
    block("6. Team impact: where each side's strength sits", c6, height=430)

with r:
    def c7():
        d = R["bat_phase"].merge(Q[["name"]], on="name")
        top_b = Q[Q.bat_balls >= 30].sort_values("bat_impact", ascending=False).head(10)["name"].tolist()
        a = d[d.name.isin(top_b)]
        a = a.assign(side="Batting", imp=a.bat_impact)[["name", "phase", "imp", "side"]]
        e = R["bowl_phase"].merge(Q[["name"]], on="name")
        top_w = Q[Q.bowl_balls >= 30].sort_values("bowl_impact", ascending=False).head(10)["name"].tolist()
        b = e[e.name.isin(top_w)]
        b = b.assign(side="Bowling", imp=b.bowl_impact)[["name", "phase", "imp", "side"]]
        t = pd.concat([a, b])
        fig = px.bar(t, x="imp", y="name", color="phase", orientation="h", facet_col="side", barmode="relative",
                     color_discrete_map=PHASE_COLORS, category_orders={"phase": ["Powerplay", "Middle", "Death"]},
                     labels={"imp": "Runs added", "name": ""}, title="When the top players add value: by phase")
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.for_each_annotation(lambda x: x.update(text=x.text.split("=")[-1]))
        ph = a.groupby("phase").imp.sum()
        txt = (f"Among the top-10 batters the largest combined gain came in the {ph.idxmax()} ({ph.max():+.0f} runs), the phase with the most balls. "
               "Phase splits use fewer balls per player, so single bars are noisy.")
        return fig, txt
    block("7. Value by phase (top 10 batters and bowlers)", c7, height=430)

# ------------------------------------------------------------------ row 4
def c8():
    d = Q[Q.bat_balls >= 60].copy()
    d["rank_runs"] = d.bat_runs.rank(ascending=False, method="min")
    d["rank_imp"] = d.bat_impact.rank(ascending=False, method="min")
    d["move"] = d.rank_runs - d.rank_imp                      # positive = better by impact than by raw runs
    mv = pd.concat([d.sort_values("move", ascending=False).head(6), d.sort_values("move").head(6)]).drop_duplicates("name").sort_values("move")
    mv["Direction"] = np.where(mv.move > 0, "Ranks higher by impact", "Ranks lower by impact")
    fig = px.bar(mv, x="move", y="name", color="Direction", orientation="h", hover_data=["bat_runs", "bat_impact"],
                 color_discrete_map={"Ranks higher by impact": "#2f9e44", "Ranks lower by impact": "#e03131"},
                 labels={"move": "Places gained (+) or lost (-) vs run-scorers list", "name": ""},
                 title=f"Hidden value: batters ({int(len(d))} with 60+ balls) ranked by impact vs by runs")
    up = mv.iloc[-1]
    dn = mv.iloc[0]
    txt = (f"{up['name']} is {int(up.move)} places higher by impact than by runs ({int(up.bat_runs)} runs, impact {up.bat_impact:+.0f}); "
           f"{dn['name']} is {int(-dn.move)} places lower ({int(dn.bat_runs)} runs, impact {dn.bat_impact:+.0f}). "
           "Impact rewards scoring fast and not getting out; the runs table rewards volume.")
    return fig, txt


block("8. Who the run-scorers table misleads", c8, height=470)

with st.expander("Full rating table"):
    t = Q.sort_values("impact", ascending=False)[["name", "team", "bat_balls", "bowl_balls", "bat_impact", "bowl_impact", "impact", "se", "per100"]].copy()
    t.columns = ["Player", "Team", "Balls faced", "Balls bowled", "Batting impact", "Bowling impact", "Total impact", "± 1 SE", "Impact per 100 balls"]
    st.dataframe(t.round(1), hide_index=True)