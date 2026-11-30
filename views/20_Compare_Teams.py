import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS, PHASE_COLORS, GROUP_COLORS
from utils.impact import compute
from utils.winprob import fit_model

D = page_setup("Compare Teams", "⚖️", "Pick any two teams and see where each one is stronger")
B, I, M, P, W = D["balls"], D["innings"], D["matches"], D["bat_tot"], D["bowl_tot"]

teams = sorted(B.team.unique())
wins = M.winner.value_counts()
order = [t for t in wins.index if t in teams] + [t for t in teams if t not in wins.index]
a_sel = st.sidebar.selectbox("Team A", teams, index=teams.index(order[0]))
b_sel = st.sidebar.selectbox("Team B", [t for t in teams if t != a_sel], index=0 if order[1] == a_sel else [t for t in teams if t != a_sel].index(order[1]))
A, Bt = a_sel, b_sel
col = {A: "#0B1F3A", Bt: "#e8590c"}
F = B[B.ball_faced == 1]
L = B[B.legal_ball == 1]


def rr(df):
    return df.total_runs.sum() / max(len(df), 1) * 6


def team_stats(t):
    bf, bl = F[F.team == t], L[L.opp == t]
    ph_s = L[L.team == t].groupby("phase", observed=True).apply(rr, include_groups=False)
    ph_c = L[L.opp == t].groupby("phase", observed=True).apply(rr, include_groups=False)
    pn = bf.dropna(subset=["bowler_group"]).groupby("bowler_group").batter_runs.mean() * 100
    en = bl.dropna(subset=["bowler_group"]).groupby("bowler_group").bowler_runs.mean() * 6
    return dict(sr=bf.batter_runs.mean() * 100, bdry=bf.boundary.mean() * 100, dot=bf.bat_dot.mean() * 100,
                pp=ph_s.get("Powerplay", np.nan), death=ph_s.get("Death", np.nan), econ=bl.bowler_runs.mean() * 6,
                bdot=bl.is_dot.mean() * 100, wk=bl.bowler_wicket.mean() * 100, ph_s=ph_s, ph_c=ph_c, pace_sr=pn.get("Pace"), spin_sr=pn.get("Spin"),
                pace_ec=en.get("Pace"), spin_ec=en.get("Spin"))


S = {t: team_stats(t) for t in teams}

# ------------------------------------------------------------------ head to head + KPIs
h2h = M[((M.team1 == A) & (M.team2 == Bt)) | ((M.team1 == Bt) & (M.team2 == A))]
rec = lambda t: f"{int((M.winner == t).sum())}-{int(((M.team1 == t) | (M.team2 == t)).sum() - (M.winner == t).sum())}"
inn = lambda t: I[I.team == t]
opp = lambda t: I[I.opp == t]
kpi_row([("🅰️", short(A) + " record (W-L)", rec(A)), ("🅱️", short(Bt) + " record (W-L)", rec(Bt)),
         ("⚡", "Runs per over scored", f"{inn(A).runs.sum() / inn(A).balls.sum() * 6:.2f} v {inn(Bt).runs.sum() / inn(Bt).balls.sum() * 6:.2f}", f"{short(A)} v {short(Bt)}"),
         ("🛡️", "Runs per over conceded", f"{opp(A).runs.sum() / opp(A).balls.sum() * 6:.2f} v {opp(Bt).runs.sum() / opp(Bt).balls.sum() * 6:.2f}", f"{short(A)} v {short(Bt)}"),
         ("🤝", "Played each other", f"{len(h2h)} time(s)" + (f": {short(h2h.iloc[0].winner)} won" if len(h2h) else "")),
         ("👥", "Common opponents", len(set(M[(M.team1 == A) | (M.team2 == A)].apply(lambda r: r.team2 if r.team1 == A else r.team1, axis=1)) &
                                          set(M[(M.team1 == Bt) | (M.team2 == Bt)].apply(lambda r: r.team2 if r.team1 == Bt else r.team1, axis=1)) - {A, Bt}))])

tk = []
adv = [(k, S[A][k] - S[Bt][k]) for k in ["sr", "bdry", "pp", "death"]]
tk.append(f"Batting: {short(A)} strike rate {S[A]['sr']:.0f} vs {short(Bt)} {S[Bt]['sr']:.0f}; boundaries {S[A]['bdry']:.1f}% vs {S[Bt]['bdry']:.1f}% of balls.")
tk.append(f"Bowling: economy {S[A]['econ']:.2f} vs {S[Bt]['econ']:.2f}; dot balls {S[A]['bdot']:.0f}% vs {S[Bt]['bdot']:.0f}%.")
takeaways(tk, title=f"{A} vs {Bt}")

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        metrics = [("Batting SR", "sr", 1), ("Boundary %", "bdry", 1), ("Dot-ball control", "dot", -1), ("Powerplay RR", "pp", 1),
                   ("Death RR", "death", 1), ("Bowling economy", "econ", -1), ("Bowling dot %", "bdot", 1), ("Wicket rate", "wk", 1)]
        fig = go.Figure()
        vals = {}
        for t in (A, Bt):
            v = []
            for _, k, sgn in metrics:
                series = pd.Series({x: S[x][k] for x in teams}).dropna()
                rank = (series * sgn).rank(pct=True)
                v.append(float(rank.get(t, np.nan)) * 100)
            vals[t] = v
            fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=[m[0] for m in metrics] + [metrics[0][0]], fill="toself", name=t, line=dict(color=col[t]), opacity=0.55))
        fig.update_layout(title="Strength profile (percentile among the 8 teams, 100 = best)", polar=dict(radialaxis=dict(range=[0, 100], visible=True)))
        diff = pd.Series(np.array(vals[A]) - np.array(vals[Bt]), index=[m[0] for m in metrics])
        txt = f"{short(A)} is stronger on {diff.idxmax()} ({diff.max():+.0f} percentile points); {short(Bt)} on {diff.idxmin()} ({-diff.min():+.0f})."
        return fig, txt
    block("1. Strength profile", c1, height=470)

with r:
    def c2():
        rows = []
        for t in (A, Bt):
            for ph in ["Powerplay", "Middle", "Death"]:
                rows.append((t, ph, "Scored", S[t]["ph_s"].get(ph, np.nan)))
                rows.append((t, ph, "Conceded", S[t]["ph_c"].get(ph, np.nan)))
        d = pd.DataFrame(rows, columns=["team", "phase", "side", "rr"]).dropna()
        d["tm"] = d.team.map(short)
        fig = px.bar(d, x="tm", y="rr", color="tm", facet_col="phase", facet_row="side", text=d.rr.round(1),
                     color_discrete_map={short(A): col[A], short(Bt): col[Bt]}, category_orders={"phase": ["Powerplay", "Middle", "Death"], "side": ["Scored", "Conceded"]},
                     labels={"rr": "Runs per over", "tm": ""}, title="Phase by phase: runs scored and conceded per over")
        fig.update_layout(showlegend=False)
        fig.for_each_annotation(lambda x: x.update(text=x.text.split("=")[-1]))
        net = {t: {ph: S[t]["ph_s"].get(ph, np.nan) - S[t]["ph_c"].get(ph, np.nan) for ph in ["Powerplay", "Middle", "Death"]} for t in (A, Bt)}
        gap = pd.Series({ph: net[A][ph] - net[Bt][ph] for ph in net[A]}).dropna()
        txt = f"Net edge by phase ({short(A)} minus {short(Bt)}): " + ", ".join(f"{k} {v:+.2f}" for k, v in gap.items()) + " runs/over."
        return fig, txt
    block("2. Phase battle", c2, height=470)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        rows = []
        for t in (A, Bt):
            rows += [(t, "Batting SR vs pace", S[t]["pace_sr"]), (t, "Batting SR vs spin", S[t]["spin_sr"]),
                     (t, "Economy of own pace bowlers", S[t]["pace_ec"]), (t, "Economy of own spin bowlers", S[t]["spin_ec"])]
        d = pd.DataFrame(rows, columns=["team", "Measure", "v"]).dropna()
        d["tm"] = d.team.map(short)
        fig = px.bar(d, x="Measure", y="v", color="tm", barmode="group", text=d.v.round(1), color_discrete_map={short(A): col[A], short(Bt): col[Bt]},
                     labels={"v": "Value", "tm": ""}, title="Pace and spin: batting and bowling sides")
        sp = S[A]["spin_sr"] - S[Bt]["spin_sr"]
        pc = S[A]["pace_sr"] - S[Bt]["pace_sr"]
        txt = f"Batting SR: {short(A)} is {pc:+.0f} vs pace and {sp:+.0f} vs spin relative to {short(Bt)}. Economy rows show how each side's pace and spin bowlers fared."
        return fig, txt
    block("3. Pace and spin", c3)

with r:
    def c4():
        def opps(t):
            mt = M[(M.team1 == t) | (M.team2 == t)]
            out = {}
            for x in mt.itertuples():
                o = x.team2 if x.team1 == t else x.team1
                a_ = I[(I.match_id == x.match_id) & (I.team == t)].iloc[0]
                b_ = I[(I.match_id == x.match_id) & (I.team == o)].iloc[0]
                out[o] = (a_.runs / a_.balls - b_.runs / b_.balls) * 6
            return out
        oa, ob = opps(A), opps(Bt)
        common = sorted((set(oa) & set(ob)) - {A, Bt})
        if not common:
            raise ValueError("no common opponents")
        d = pd.DataFrame([(short(o), short(A), oa[o]) for o in common] + [(short(o), short(Bt), ob[o]) for o in common], columns=["Opponent", "team", "diff"])
        fig = px.bar(d, x="Opponent", y="diff", color="team", barmode="group", text=d["diff"].round(2), color_discrete_map={short(A): col[A], short(Bt): col[Bt]},
                     labels={"diff": "Run-rate margin in the match (scored minus conceded)", "team": ""}, title="Against the same opponents")
        w = d.pivot(index="Opponent", columns="team", values="diff")
        txt = f"Against {len(common)} common opponent(s): " + ", ".join(f"{o}: {short(A)} {w.loc[o, short(A)]:+.2f} vs {short(Bt)} {w.loc[o, short(Bt)]:+.2f}" for o in w.index) + "."
        return fig, txt
    block("4. Common opponents", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        R = compute(B, fit_model(D["balls_all"]))["players"]
        tm = {**dict(zip(W.name, W.team)), **dict(zip(P.name, P.team))}
        R["team"] = R.name.map(tm)
        d = R[R.team.isin([A, Bt])].sort_values("impact", ascending=False).groupby("team").head(5)
        d = d.sort_values("impact")
        d["tm"] = d.team.map(short)
        fig = px.bar(d, x="impact", y="name", color="tm", orientation="h", color_discrete_map={short(A): col[A], short(Bt): col[Bt]},
                     labels={"impact": "Impact (runs added)", "name": "", "tm": ""}, title="Each team's five most valuable players")
        s = R[R.team.isin([A, Bt])].groupby("team").impact.sum()
        txt = f"Total player impact: {short(A)} {s.get(A, 0):+.0f} vs {short(Bt)} {s.get(Bt, 0):+.0f} runs (from the Player Impact Rating page)."
        return fig, txt
    block("5. Key players", c5, height=430)

with r:
    def c6():
        fig = go.Figure()
        txt = []
        for t in (A, Bt):
            p = P[P.team == t].sort_values("runs", ascending=False).runs.head(8)
            share = p.cumsum() / P[P.team == t].runs.sum() * 100
            fig.add_trace(go.Scatter(x=list(range(1, len(share) + 1)), y=share.values, mode="lines+markers", name=t, line=dict(color=col[t])))
            txt.append(f"{short(t)}: top 3 batters scored {share.iloc[min(2, len(share) - 1)]:.0f}% of the runs")
        fig.update_layout(title="Run dependency: cumulative share of team runs by batter rank", xaxis_title="Batters ranked by runs", yaxis_title="Cumulative % of runs", xaxis=dict(dtick=1))
        return fig, "; ".join(txt) + ". A steeper line means a few batters carry the side."
    block("6. How concentrated are the runs?", c6, height=430)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        d = pd.concat([I[I.team == A].assign(Side="Scored", t=short(A)), I[I.opp == A].assign(Side="Conceded", t=short(A)),
                       I[I.team == Bt].assign(Side="Scored", t=short(Bt)), I[I.opp == Bt].assign(Side="Conceded", t=short(Bt))])
        fig = px.strip(d, x="Side", y="runs", color="t", hover_name="label", color_discrete_map={short(A): col[A], short(Bt): col[Bt]},
                       labels={"runs": "Innings total", "t": ""}, title="Innings totals scored and conceded")
        fig.update_traces(marker=dict(size=11))
        txt = (f"Average score: {short(A)} {inn(A).runs.mean():.0f} vs {short(Bt)} {inn(Bt).runs.mean():.0f}; average conceded: "
               f"{short(A)} {opp(A).runs.mean():.0f} vs {short(Bt)} {opp(Bt).runs.mean():.0f}.")
        return fig, txt
    block("7. Score distributions", c7, height=430)

with r:
    def c8():
        rows = []
        for t in (A, Bt):
            for x in M[(M.team1 == t) | (M.team2 == t)].sort_values("match_no").itertuples():
                o = x.team2 if x.team1 == t else x.team1
                a_ = I[(I.match_id == x.match_id) & (I.team == t)].iloc[0]
                b_ = I[(I.match_id == x.match_id) & (I.team == o)].iloc[0]
                rows.append((short(t), x.day, (a_.runs / a_.balls - b_.runs / b_.balls) * 6, x.label, "Won" if x.winner == t else "Lost"))
        d = pd.DataFrame(rows, columns=["team", "day", "margin", "label", "Result"])
        fig = px.bar(d, x="day", y="margin", color="team", barmode="group", pattern_shape="Result", hover_name="label",
                     color_discrete_map={short(A): col[A], short(Bt): col[Bt]}, labels={"day": "Tournament day", "margin": "Run-rate margin (scored minus conceded)"},
                     title="Match by match: how dominant was each result?")
        c = d.groupby("team").margin.agg(["mean", "std"])
        txt = ", ".join(f"{k}: average margin {v['mean']:+.2f} (spread {v['std']:.2f})" for k, v in c.iterrows()) + ". A big spread means an inconsistent team."
        return fig, txt
    block("8. Consistency across the tournament", c8, height=430)
