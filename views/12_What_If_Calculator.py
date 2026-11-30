import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, insight, table
from utils.winprob import fit_model, win_prob, expected_remaining, chase_curve

D = page_setup("What-If Calculator", "🧮", "Pick a score, wickets and over, and see how teams in this tournament fared from similar positions")
M, B = D["matches"], D["balls"]
model = fit_model(D["balls_all"])


def wilson(k, n, z=1.645):
    """90% Wilson interval for a win rate (honest about small samples)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


# ------------------------------------------------------------- end-of-over states
e = B[(B.legal_ball == 1) & (B.legal_idx % 6 == 0)].drop_duplicates(["match_id", "innings", "legal_idx"], keep="last")
S = e[["match_id", "innings", "team", "legal_idx", "team_score", "team_wickets"]].copy()
S["over"] = S.legal_idx // 6
S = S.merge(M[["match_id", "target", "chase_win", "winner", "label"]], on="match_id")
S["won"] = np.where(S.innings == 2, S.chase_win, S.team == S.winner)

# ------------------------------------------------------------------ inputs
mode = st.radio("Innings", ["Chasing", "Batting first"], horizontal=True)
st.sidebar.markdown("### How close counts as 'similar'?")
wo = st.sidebar.slider("Overs either side", 1, 10, 5)
tw = st.sidebar.slider("Wickets either side", 0, 3, 2)
tr = st.sidebar.slider("Required rate either side (chase)", 0.5, 3.0, 1.5, step=0.5)
ts = st.sidebar.slider("Runs either side (batting first)", 5, 50, 25, step=5)
st.sidebar.caption("Wider = more matches found but less alike. Each match is counted once, at its closest moment.")

c1_, c2_, c3_, c4_ = st.columns(4)
if mode == "Chasing":
    target = c1_.slider("Target (runs to win)", 100, 350, 250, step=1)
    over = c2_.slider("Overs completed", 1, 49, 30)
    score = c3_.slider("Score now", 0, target - 1, min(int(target * 0.55), target - 1))
    wk = c4_.slider("Wickets lost", 0, 9, 4)
else:
    over = c1_.slider("Overs completed", 1, 49, 30)
    score = c2_.slider("Score now", 0, 350, 140)
    wk = c3_.slider("Wickets lost", 0, 9, 4)
    c4_.metric("Run rate so far", f"{score / over:.2f}")

u = 300 - over * 6

# =============================================================================== CHASE
if mode == "Chasing":
    need = target - score
    req = need / u * 6
    p_model = float(win_prob(model, u, wk, need))
    C = S[(S.innings == 2)].copy()
    C["need"] = C.target - C.team_score
    C["bl"] = 300 - C.legal_idx
    C = C[(C.need > 0) & (C.bl > 0) & (C.team_wickets < 10)]
    C["req"] = C.need / C.bl * 6
    C["p_model"] = win_prob(model, C.bl, C.team_wickets, C.need)
    cand = C[(abs(C.over - over) <= wo) & (abs(C.req - req) <= tr) & (abs(C.team_wickets - wk) <= tw)].copy()
    cand["dist"] = abs(cand.over - over) / wo + abs(cand.req - req) / tr + abs(cand.team_wickets - wk) / max(tw, 1)
    A = cand.sort_values("dist").drop_duplicates("match_id")
    n, k = len(A), int(A.won.sum())
    lo, hi = wilson(k, n)

    kpi_row([("🎯", "Runs needed", need), ("⏳", "Balls left", u), ("⚡", "Required rate", f"{req:.2f}"),
             ("🧮", "Model win chance", f"{p_model * 100:.0f}%"), ("🔎", "Similar tournament chases", f"{k} won of {n}" if n else "none found")])

    tk = []
    if n:
        tk.append(f"From <b>{n}</b> comparable positions in this tournament, the chasing side won <b>{k}</b> ({k / n * 100:.0f}%). "
                  f"With so few matches the honest range is {lo * 100:.0f}% to {hi * 100:.0f}% (90% interval).")
    else:
        tk.append("No chase in this tournament was ever in a position this close. Widen the sliders in the sidebar, or lean on the model estimate.")
    tk.append(f"The model (learned from this tournament's first innings) puts the chase at <b>{p_model * 100:.0f}%</b> from here.")
    takeaways(tk)
    st.caption(f"Only {M.shape[0]} chases exist in the selected stages, so the 'similar position' count is small by nature. "
               "The model estimate is the steadier guide; the analogues show what actually happened.")

    # ---- 1 compare
    def c1():
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[f"Tournament analogues (n={n})"], y=[k / n * 100 if n else 0], marker_color="#1f6fd1",
                             error_y=dict(type="data", symmetric=False, array=[(hi - k / n) * 100 if n else 0], arrayminus=[(k / n - lo) * 100 if n else 0]),
                             text=[f"{k / n * 100:.0f}%" if n else "n/a"], textposition="inside", name="Actual results"))
        fig.add_trace(go.Bar(x=["Model estimate"], y=[p_model * 100], marker_color="#1b8a3c", text=[f"{p_model * 100:.0f}%"],
                             textposition="inside", name="Model"))
        fig.update_layout(title="Chance of winning from here", yaxis=dict(range=[0, 100], title="Win chance %"), showlegend=False)
        if n == 0:
            txt = f"No similar positions found; the model says {p_model * 100:.0f}%."
        elif n < 4:
            txt = (f"Only {n} similar position(s) found ({k} won), far too few to compare with the model's {p_model * 100:.0f}%. "
                   "Widen the sliders for more matches, at the cost of less similar ones.")
        else:
            txt = (f"Actual results from similar spots: {k}/{n} ({k / n * 100:.0f}%). The model says {p_model * 100:.0f}%. "
                   + ("They broadly agree." if abs(k / n - p_model) < 0.25 else "They differ; with this few matches that is not surprising."))
        return fig, txt
    block("1. Actual results vs the model", c1, height=360)

    # ---- 2 map
    l, r = st.columns(2)
    with l:
        def c2():
            near = C[abs(C.over - over) <= wo].copy()
            near["dist2"] = abs(near.over - over)
            near = near.sort_values("dist2").drop_duplicates("match_id")
            near["Result"] = np.where(near.won, "Chase won", "Chase lost")
            near["Similar"] = near.match_id.isin(A.match_id)
            fig = px.scatter(near, x="req", y="team_wickets", color="Result", symbol="Similar", hover_name="label",
                             color_discrete_map={"Chase won": "#1b8a3c", "Chase lost": "#e03131"},
                             labels={"req": "Required run rate", "team_wickets": "Wickets lost"},
                             title=f"Every chase near over {over}: required rate vs wickets lost")
            fig.update_traces(marker=dict(size=12))
            fig.add_trace(go.Scatter(x=[req], y=[wk], mode="markers", name="YOU", marker=dict(symbol="star", size=20, color="#f0a500", line=dict(width=1, color="#000"))))
            wn, ls = near[near.won], near[~near.won]
            txt = (f"{len(near)} chases had a state within {wo} overs of yours. Eventual winners averaged {wn.req.mean():.1f} required and "
                   f"{wn.team_wickets.mean():.1f} down; eventual losers {ls.req.mean():.1f} and {ls.team_wickets.mean():.1f}. The star is you ({req:.1f}, {wk} down)."
                   if len(wn) and len(ls) else f"{len(near)} chases had a state within {wo} overs of yours; the star is you.")
            return fig, txt
        block("2. Where you sit among the tournament's chases", c2)

    # ---- 3 what-if grid
    with r:
        def c3():
            ws = [x for x in range(wk - 2, wk + 3) if 0 <= x <= 9]
            ds = list(range(-30, 31, 10))
            z = np.array([[float(win_prob(model, u, w_, need - dd)) * 100 for dd in ds] for w_ in ws])
            fig = go.Figure(go.Heatmap(z=z, x=[f"{score + dd}" for dd in ds], y=[f"{w_} down" for w_ in ws], colorscale="RdYlGn", zmin=0, zmax=100,
                                       text=np.round(z, 0), texttemplate="%{text}%", colorbar=dict(title="Win %")))
            fig.update_layout(title="What-if grid: model win chance for other scores and wickets (same over)", xaxis_title="Score now")
            here = float(win_prob(model, u, wk, need)) * 100
            up = float(win_prob(model, u, wk, need - 10)) * 100
            wdn = float(win_prob(model, u, min(wk + 1, 10), need)) * 100
            txt = (f"10 more runs now is worth about {up - here:+.1f} points of win chance; one extra wicket lost costs {wdn - here:+.1f}. "
                   f"So a wicket is worth roughly {abs((wdn - here) / max(up - here, 0.01)) * 10:.0f} runs at this stage.")
            return fig, txt
        block("3. What if you were 10 runs ahead, or one wicket worse off?", c3)

    # ---- 4 projections
    l, r = st.columns(2)
    with l:
        def c4():
            fig = go.Figure()
            maxj = min(10, 50 - over)
            for rate, col in [(4, "#e03131"), (6, "#f0a500"), (8, "#1b8a3c"), (10, "#1f6fd1")]:
                for every, dash in [(None, "solid"), (3, "dot")]:
                    xs, ys = [0], [p_model * 100]
                    for j in range(1, maxj + 1):
                        w_ = min(wk + (j // every if every else 0), 10)
                        nd = need - rate * j
                        ys.append(float(win_prob(model, u - 6 * j, w_, nd)) * 100)
                        xs.append(j)
                    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=col, dash=dash),
                                             name=f"{rate} an over" + (", a wicket every 3 overs" if every else ", no wickets")))
            fig.update_layout(title="Next 10 overs: win chance if you score X an over", xaxis_title="Overs from now", yaxis=dict(range=[0, 100], title="Win chance %"))
            txt = (f"Needing {req:.1f} an over, scoring 8 an over with no wicket for 10 overs would lift the model's win chance to "
                   f"{float(win_prob(model, u - 60, wk, need - 80)) * 100:.0f}%, while 4 an over with a wicket every 3 overs would drop it to "
                   f"{float(win_prob(model, u - 60, min(wk + 3, 10), need - 40)) * 100:.0f}%." if over <= 40 else
                   "Fewer than 10 overs remain, so the lines run to the end of the innings.")
            return fig, txt
        block("4. Scenarios for the next 10 overs", c4)

    # ---- 5 analogue bars
    with r:
        def c5():
            d = A.sort_values("dist").copy()
            d["Result"] = np.where(d.won, "Chase won", "Chase lost")
            d["lbl"] = d.label + " (over " + d.over.astype(str) + ", " + d.team_wickets.astype(str) + " down)"
            fig = px.bar(d, x="req", y="lbl", color="Result", orientation="h", color_discrete_map={"Chase won": "#1b8a3c", "Chase lost": "#e03131"},
                         labels={"req": "Required rate at that moment", "lbl": ""}, title="The matches that matched you")
            fig.add_vline(x=req, line_dash="dash", annotation_text="you", annotation_position="top")
            txt = ("Closest analogue: " + d.iloc[0].lbl + f", needing {d.iloc[0].req:.1f} an over and it ended in a "
                   + ("win" if d.iloc[0].won else "loss") + ".")
            return fig, txt
        if n:
            block("5. Your closest analogues", c5)
        else:
            st.info("5. No similar chase positions found. Widen the sliders in the sidebar.")

    # ---- 6 wickets effect
    l, r = st.columns(2)
    with l:
        def c6():
            band = C[abs(C.req - req) <= max(tr, 1.5)].copy()
            band["grp"] = pd.cut(band.team_wickets, [-1, 2, 4, 6, 9], labels=["0-2 down", "3-4 down", "5-6 down", "7-9 down"])
            one = band.sort_values("over").drop_duplicates(["match_id", "grp"])
            t = one.groupby("grp", observed=True).agg(n=("won", "size"), wins=("won", "sum")).reset_index()
            t["pct"] = t.wins / t.n * 100
            fig = px.bar(t, x="grp", y="pct", text=t.apply(lambda x: f"{int(x.wins)}/{int(x.n)}", axis=1), color_discrete_sequence=["#6f42c1"],
                         labels={"grp": "Wickets lost at that moment", "pct": "% of chases won"},
                         title=f"At a required rate near {req:.1f}: does wickets-in-hand matter?")
            fig.update_yaxes(range=[0, 105])
            lead = t.iloc[0]
            last = t.iloc[-1]
            txt = (f"With {lead.grp}, {int(lead.wins)} of {int(lead.n)} matched chases were won; with {last.grp}, {int(last.wins)} of {int(last.n)}. "
                   "Each match is counted once per group, and groups of only a couple of matches are not reliable.")
            return fig, txt
        block("6. How much do wickets in hand matter at this asking rate?", c6)

    # ---- 7 comebacks
    with r:
        def c7():
            curve = chase_curve(B, M, model)
            low = curve.groupby("match_id").agg(minp=("p", "min")).reset_index().merge(M[["match_id", "label", "chase_win"]], on="match_id")
            w = low[low.chase_win].sort_values("minp", ascending=False)
            w["pct"] = w.minp * 100
            fig = px.bar(w, x="pct", y="label", orientation="h", color_discrete_sequence=["#1b8a3c"],
                         labels={"pct": "Lowest win chance the winning chase ever dipped to (%)", "label": ""},
                         title="How deep a hole did winning chases climb out of?")
            fig.add_vline(x=p_model * 100, line_dash="dash", annotation_text="you now", annotation_position="top")
            deeper = int((w.pct <= p_model * 100).sum())
            txt = (f"{deeper} of {len(w)} winning chases were at some point in a position as bad as yours or worse "
                   f"(by the model); the deepest comeback was {w.iloc[-1].label} (down to {w.iloc[-1].pct:.1f}%).")
            return fig, txt
        block("7. Comeback depth of winning chases", c7)

    with st.expander("Matched positions in detail"):
        if n:
            t = A[["label", "over", "team_score", "team_wickets", "need", "req", "won"]].copy()
            t.columns = ["Match", "Over", "Score", "Wickets", "Runs needed", "Required rate", "Chase won"]
            t["Required rate"] = t["Required rate"].round(2)
            table(t)
        else:
            st.write("No matches matched. Try wider sliders.")

# =========================================================================== BATTING FIRST
else:
    P1 = S[S.innings == 1].copy()
    P1["final"] = P1.match_id.map(B[B.innings == 1].groupby("match_id").team_score.max())
    exp_rem = float(expected_remaining(model, u, wk))
    proj = score + exp_rem
    sd = model["s"] * math.sqrt(max(u, 1))
    cand = P1[(abs(P1.over - over) <= wo) & (abs(P1.team_score - score) <= ts) & (abs(P1.team_wickets - wk) <= tw)].copy()
    cand["dist"] = abs(cand.over - over) / wo + abs(cand.team_score - score) / ts + abs(cand.team_wickets - wk) / max(tw, 1)
    A = cand.sort_values("dist").drop_duplicates("match_id")
    n, k = len(A), int(A.won.sum())
    lo, hi = wilson(k, n)

    kpi_row([("📈", "Projected total (model)", f"{proj:.0f}"), ("↔️", "Typical range", f"{max(proj - sd, score):.0f} - {proj + sd:.0f}"),
             ("🔎", "Similar innings", n), ("🏆", "Won the match", f"{k} of {n}" if n else "none found")])
    tk = []
    if n:
        tk.append(f"From <b>{n}</b> comparable first-innings positions, the batting side won <b>{k}</b> ({k / n * 100:.0f}%; 90% range {lo * 100:.0f}%-{hi * 100:.0f}%). "
                  f"Those innings finished on average at <b>{A.final.mean():.0f}</b>.")
    else:
        tk.append("No first innings matched. Widen the sliders in the sidebar.")
    tk.append(f"The model projects about <b>{proj:.0f}</b> (typical range {max(proj - sd, score):.0f} to {proj + sd:.0f}) from {score}/{wk} after {over} overs.")
    takeaways(tk)

    l, r = st.columns(2)
    with l:
        def b1():
            fig = go.Figure()
            fig.add_trace(go.Histogram(x=A.final, nbinsx=8, marker_color="#1f6fd1", name="Similar innings (final totals)"))
            fig.add_vline(x=proj, line_dash="dash", line_color="#1b8a3c", annotation_text="model projection", annotation_position="top")
            fig.add_vline(x=A.final.mean(), line_dash="dot", line_color="#e03131", annotation_text="analogue average", annotation_position="bottom")
            fig.update_layout(title="Where similar innings finished", xaxis_title="Final total", yaxis_title="Innings")
            txt = (f"Similar innings ended between {int(A.final.min())} and {int(A.final.max())} (average {A.final.mean():.0f}); the model projects {proj:.0f}.")
            return fig, txt
        if n:
            block("1. Final totals of similar innings", b1)
        else:
            st.info("1. No similar first innings found. Widen the sliders in the sidebar.")

    with r:
        def b2():
            near = P1[abs(P1.over - over) <= wo].copy()
            near["d"] = abs(near.over - over)
            near = near.sort_values("d").drop_duplicates("match_id")
            near["Result"] = np.where(near.won, "Won match", "Lost match")
            near["Similar"] = near.match_id.isin(A.match_id)
            fig = px.scatter(near, x="team_score", y="team_wickets", color="Result", symbol="Similar", hover_name="label",
                             color_discrete_map={"Won match": "#1b8a3c", "Lost match": "#e03131"},
                             labels={"team_score": "Score", "team_wickets": "Wickets lost"}, title=f"Every first innings near over {over}")
            fig.update_traces(marker=dict(size=12))
            fig.add_trace(go.Scatter(x=[score], y=[wk], mode="markers", name="YOU", marker=dict(symbol="star", size=20, color="#f0a500", line=dict(width=1, color="#000"))))
            txt = f"{len(near)} first innings had a state within {wo} overs of yours. The star marks your position."
            return fig, txt
        block("2. Where you sit among first innings", b2)

    l, r = st.columns(2)
    with l:
        def b3():
            d = P1.groupby(["over", "won"]).team_score.mean().reset_index()
            d["Result"] = np.where(d.won, "Eventually won", "Eventually lost")
            fig = px.line(d, x="over", y="team_score", color="Result", color_discrete_map={"Eventually won": "#1b8a3c", "Eventually lost": "#e03131"},
                          labels={"over": "Over", "team_score": "Average score"}, title="Par curves: average score of winners vs losers")
            fig.add_trace(go.Scatter(x=[over], y=[score], mode="markers", name="YOU", marker=dict(symbol="star", size=18, color="#f0a500", line=dict(width=1, color="#000"))))
            w_ = d[(d.over == over) & d.won].team_score
            l_ = d[(d.over == over) & ~d.won].team_score
            txt = (f"At over {over}, first innings that went on to win averaged {w_.iloc[0]:.0f} vs {l_.iloc[0]:.0f} for those that lost; you are on {score}."
                   if len(w_) and len(l_) else "Not enough innings at this over for a winners-versus-losers comparison.")
            return fig, txt
        block("3. Are you ahead of the winners' par?", b3)

    with r:
        def b4():
            ws = list(range(0, 10))
            ex = [score + float(expected_remaining(model, u, w_)) for w_ in ws]
            fig = px.line(x=ws, y=ex, markers=True, labels={"x": "Wickets lost now", "y": "Projected final total"},
                          title=f"Same score ({score}) but different wickets: projected total")
            fig.add_trace(go.Scatter(x=[wk], y=[proj], mode="markers", name="YOU", marker=dict(symbol="star", size=18, color="#f0a500", line=dict(width=1, color="#000"))))
            per = (float(expected_remaining(model, u, max(wk - 1, 0))) - exp_rem)
            txt = f"Each wicket in hand is worth roughly {per:.0f} projected runs at this point of the innings."
            return fig, txt
        block("4. What a wicket is worth", b4)

    l, r = st.columns(2)
    with l:
        def b5():
            ws = [x for x in range(wk - 2, wk + 3) if 0 <= x <= 9]
            ds = list(range(-30, 31, 10))
            z = np.array([[score + dd + float(expected_remaining(model, u, w_)) for dd in ds] for w_ in ws])
            fig = go.Figure(go.Heatmap(z=z, x=[f"{score + dd}" for dd in ds], y=[f"{w_} down" for w_ in ws], colorscale="Blues",
                                       text=np.round(z, 0), texttemplate="%{text}", colorbar=dict(title="Projected")))
            fig.update_layout(title="What-if grid: projected total for other scores and wickets", xaxis_title="Score now")
            txt = f"From {score}/{wk}: +10 runs now adds 10 to the projection; one more wicket lost takes off about {proj - (score + float(expected_remaining(model, u, min(wk + 1, 10)))):.0f}."
            return fig, txt
        block("5. What-if grid", b5)

    with r:
        def b6():
            allp = P1[P1.over == over].copy()
            allp["par"] = allp.team_score.median()
            allp["Side"] = np.where(allp.team_score >= allp.team_score.median(), "At or above median score", "Below median score")
            t = allp.groupby("Side").agg(n=("won", "size"), wins=("won", "sum")).reset_index()
            t["pct"] = t.wins / t.n * 100
            fig = px.bar(t, x="Side", y="pct", text=t.apply(lambda x: f"{int(x.wins)}/{int(x.n)}", axis=1), color_discrete_sequence=["#6f42c1"],
                         labels={"pct": "% of those teams that won the match", "Side": ""}, title=f"At exactly over {over}: ahead or behind the median score")
            fig.update_yaxes(range=[0, 105])
            txt = f"Median score at over {over} across the tournament was {allp.team_score.median():.0f}; you are {'above' if score >= allp.team_score.median() else 'below'} it."
            return fig, txt
        block("6. Ahead or behind the tournament median?", b6)

    with st.expander("Matched innings in detail"):
        if n:
            t = A[["label", "team", "over", "team_score", "team_wickets", "final", "won"]].copy()
            t.columns = ["Match", "Team", "Over", "Score", "Wickets", "Final total", "Won match"]
            table(t)
        else:
            st.write("No matches matched. Try wider sliders.")
