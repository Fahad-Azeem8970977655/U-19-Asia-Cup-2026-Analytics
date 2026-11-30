import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.common import kpi_row, page_setup, block, takeaways, PHASE_COLORS, short, TEAM_COLORS

D = page_setup("Phases & Pressure", "⏱️", "Where matches are won: overs, collapses, dot-ball pressure and chases")
B, I, M = D["balls"], D["innings"], D["matches"]
L = B[B.legal_ball == 1].copy()

# ------------------------------------------------------------ derived tables
over_t = L.groupby("over").agg(runs=("total_runs", "sum"), balls=("legal_ball", "size"), wk=("is_wicket", "sum")).reset_index()
all_over = B.groupby("over").agg(runs=("total_runs", "sum"), wk=("is_wicket", "sum")).reset_index()
over_t["rr"] = over_t.runs / over_t.balls * 6
over_t = over_t[over_t.balls >= 60]                          # ignore overs few innings reached

# dot-ball streak before each legal delivery (within an innings)
L = L.sort_values(["match_id", "innings", "legal_idx"]).copy()
streak = np.zeros(len(L), dtype=int)
prev_key = None
c = 0
for i, (k, d) in enumerate(zip(zip(L.match_id.values, L.innings.values), L.is_dot.values)):
    if k != prev_key:
        c = 0
        prev_key = k
    streak[i] = c
    c = c + 1 if d == 1 else 0
L["prev_dots"] = streak

_ph = L.groupby("phase", observed=True).apply(lambda g: g.total_runs.sum() / len(g) * 6, include_groups=False)
kpi_row([("🔵", "Powerplay run rate", f"{_ph.get('Powerplay', float('nan')):.2f}", "Overs 1-10"),
         ("🟡", "Middle-overs run rate", f"{_ph.get('Middle', float('nan')):.2f}", "Overs 11-40"),
         ("🔴", "Death-overs run rate", f"{_ph.get('Death', float('nan')):.2f}", "Overs 41-50"),
         ("☝️", "Wickets per innings", f"{B.is_wicket.sum() / len(I):.1f}"),
         ("⚫", "Dot-ball %", f"{I.dots.sum() / I.balls.sum() * 100:.1f}%")])

# ------------------------------------------------------------------ takeaways
tk = []
if len(over_t):
    worst = over_t.sort_values("rr").iloc[0]
    best = over_t.sort_values("rr").iloc[-1]
    tk.append(f"Slowest over of the tournament on average: <b>over {int(worst.over)}</b> ({worst.rr:.1f} an over). "
              f"Fastest: <b>over {int(best.over)}</b> ({best.rr:.1f}).")
dw = all_over.sort_values("wk", ascending=False).iloc[0]
tk.append(f"Most wickets in any single over number: <b>over {int(dw.over)}</b> with {int(dw.wk)} wickets across the event.")
long_dots = L[L.prev_dots >= 6]
base = L[L.prev_dots == 0]
if len(long_dots) and len(base):
    tk.append(f"After 6+ dot balls in a row a wicket falls <b>{long_dots.is_wicket.mean() * 100:.1f}%</b> of the time "
              f"vs {base.is_wicket.mean() * 100:.1f}% when the batter has just scored.")
takeaways(tk)

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        fig = go.Figure()
        fig.add_vrect(x0=0.5, x1=10.5, fillcolor=PHASE_COLORS["Powerplay"], opacity=0.08, line_width=0)
        fig.add_vrect(x0=10.5, x1=40.5, fillcolor=PHASE_COLORS["Middle"], opacity=0.06, line_width=0)
        fig.add_vrect(x0=40.5, x1=50.5, fillcolor=PHASE_COLORS["Death"], opacity=0.08, line_width=0)
        fig.add_trace(go.Scatter(x=over_t.over, y=over_t.rr, mode="lines+markers", name="Run rate",
                                 line=dict(color="#1b8a3c", width=3)))
        fig.update_layout(title="Average run rate in every over (shaded: Powerplay | Middle | Death)",
                          xaxis_title="Over", yaxis_title="Runs per over")
        mid = over_t[(over_t.over > 10) & (over_t.over <= 40)].rr.mean()
        dth = over_t[over_t.over > 40].rr.mean()
        pp = over_t[over_t.over <= 10].rr.mean()
        txt = (f"Powerplay {pp:.1f}, middle overs {mid:.1f}, death {dth:.1f} runs an over. "
               f"The middle overs out-score the Powerplay by only {mid - pp:+.1f} runs an over, while the death overs add {dth - mid:+.1f} on top of that.")
        return fig, txt
    block("1. The tournament's heartbeat: run rate over by over", c1)

with r:
    def c2():
        rows = []
        for mid_, g in I.groupby("match_id"):
            if len(g) != 2:
                continue
            a, bb = g.iloc[0], g.iloc[1]
            for ph in ["Powerplay", "Middle", "Death"]:
                if a[f"{ph}_balls"] < 30 or bb[f"{ph}_balls"] < 30:
                    continue
                rra = a[f"{ph}_runs"] / a[f"{ph}_balls"]
                rrb = bb[f"{ph}_runs"] / bb[f"{ph}_balls"]
                if rra == rrb:
                    continue
                better = a.team if rra > rrb else bb.team
                fewer = a.team if a[f"{ph}_wkts"] < bb[f"{ph}_wkts"] else (bb.team if bb[f"{ph}_wkts"] < a[f"{ph}_wkts"] else None)
                rows.append((ph, better == a.winner, None if fewer is None else fewer == a.winner))
        d = pd.DataFrame(rows, columns=["Phase", "faster_won", "fewer_won"])
        t = d.groupby("Phase").agg(faster=("faster_won", "mean"), fewer=("fewer_won", "mean"), n=("faster_won", "size")).reset_index()
        t["Phase"] = t.Phase + " (n=" + t.n.astype(str) + ")"
        t = t.melt(id_vars=["Phase", "n"], var_name="Edge", value_name="Win share")
        t["Win share"] = t["Win share"] * 100
        t["Edge"] = t.Edge.map({"faster": "Scored faster in the phase", "fewer": "Lost fewer wickets in the phase"})
        fig = px.bar(t, x="Phase", y="Win share", color="Edge", barmode="group", text=t["Win share"].round(0).astype(int).astype(str) + "%",
                     color_discrete_sequence=["#1f6fd1", "#e8590c"],
                     labels={"Win share": "% of matches won by that side"}, title="Which phase decides the match?")
        fig.add_hline(y=50, line_dash="dot")
        big = t[t.n >= 8]
        best = (big if len(big) else t).sort_values("Win share").iloc[-1]
        txt = (f"The side that {best.Edge.lower()} in the {best.Phase.split(' (')[0]} won {best['Win share']:.0f}% of the {int(best.n)} matches measured "
               "(phases with fewer than 8 qualifying matches are shown but not ranked). "
               "Only matches where BOTH sides faced 30+ balls in the phase count (n shown), so lopsided games that ended early are excluded. "
               "A bar near 50% means winning that phase told you little.")
        return fig, txt
    block("2. Does winning a phase win the match?", c2)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        reach = B.groupby("over").apply(lambda g: g[["match_id", "innings"]].drop_duplicates().shape[0], include_groups=False)
        d = all_over.copy()
        d["innings_reaching"] = d.over.map(reach)
        d = d[d.innings_reaching >= 6]
        d["rate"] = d.wk / d.innings_reaching * 100
        d["Phase"] = np.where(d.over <= 10, "Powerplay", np.where(d.over <= 40, "Middle", "Death"))
        fig = px.bar(d, x="over", y="rate", color="Phase", color_discrete_map=PHASE_COLORS, hover_data=["wk", "innings_reaching"],
                     labels={"over": "Over", "rate": "Wickets per 100 innings reaching this over"},
                     title="Danger overs: wicket rate per innings that reached the over")
        top = d.sort_values("rate", ascending=False).head(3)
        txt = ("Highest wicket rates: " + ", ".join(f"over {int(r.over)} ({r.rate:.0f} per 100 innings)" for r in top.itertuples()) +
               ". Rates (not raw counts) are used so the late overs, which fewer innings reach, are compared fairly.")
        return fig, txt
    block("3. Danger overs", c3)

with r:
    def c4():
        d = L.copy()
        d["bucket"] = pd.cut(d.prev_dots, [-1, 0, 1, 2, 3, 5, 8, 100], labels=["0", "1", "2", "3", "4-5", "6-8", "9+"])
        t = d.groupby("bucket", observed=True).agg(n=("is_wicket", "size"), wk=("is_wicket", "mean"),
                                                   rpb=("batter_runs", "mean")).reset_index()
        t["wk"] *= 100
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(x=t.bucket.astype(str), y=t.wk, name="Wicket probability %", marker_color="#e03131"), secondary_y=False)
        fig.add_trace(go.Scatter(x=t.bucket.astype(str), y=t.rpb, name="Runs per ball", mode="lines+markers",
                                 line=dict(color="#1f6fd1")), secondary_y=True)
        fig.update_layout(title="Dot-ball pressure: consecutive dots before this ball", xaxis_title="Dot balls in a row before")
        fig.update_yaxes(title_text="Wicket %", secondary_y=False)
        fig.update_yaxes(title_text="Runs per ball", secondary_y=True)
        lo = t.iloc[0]
        hi = t.iloc[-1]
        txt = (f"Wicket chance goes from {lo.wk:.1f}% (batter has just scored) to {hi.wk:.1f}% after 9+ dots, while runs per ball "
               f"fall from {lo.rpb:.2f} to {hi.rpb:.2f}. The 9+ group is only {int(hi.n)} balls, so treat that last bar as directional.")
        return fig, txt
    block("4. How dot-ball pressure converts into wickets", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        rows = []
        for (mi, inn), g in L.groupby(["match_id", "innings"]):
            g = g.reset_index(drop=True)
            wk_idx = np.where(g.is_wicket.values == 1)[0]
            for ix in wk_idx:
                if ix < 12 or ix + 12 >= len(g):
                    continue
                before = g.total_runs.iloc[ix - 12:ix].sum()
                after = g.total_runs.iloc[ix + 1:ix + 13].sum()
                nth = int(g.team_wickets.iloc[ix])
                rows.append((nth, before, after))
        d = pd.DataFrame(rows, columns=["nth", "before", "after"])
        d["Wicket"] = pd.cut(d.nth, [0, 3, 6, 10], labels=["Wickets 1-3", "Wickets 4-6", "Wickets 7-10"])
        t = d.groupby("Wicket", observed=True).agg(before=("before", "mean"), after=("after", "mean"), n=("nth", "size")).reset_index()
        t["Before (12 balls)"] = t.before / 12 * 6
        t["After (12 balls)"] = t.after / 12 * 6
        long = t.melt(id_vars=["Wicket", "n"], value_vars=["Before (12 balls)", "After (12 balls)"], var_name="Window", value_name="rr")
        fig = px.bar(long, x="Wicket", y="rr", color="Window", barmode="group", text=long.rr.round(2),
                     color_discrete_sequence=["#868e96", "#e03131"], labels={"rr": "Run rate"},
                     title="The wicket hangover: scoring before vs after a wicket")
        drop = (1 - t.after.sum() / t.before.sum()) * 100
        txt = (f"Across {int(t.n.sum())} wickets with full data, the run rate in the next 12 balls was "
               f"{abs(drop):.0f}% {'lower' if drop > 0 else 'higher'} than in the previous 12. "
               "That is consistent with new batters consolidating before accelerating.")
        return fig, txt
    block("5. The post-wicket hangover", c5)

with r:
    def c6():
        rows = []
        for (mi, inn, team), g in L[L.is_wicket == 1].groupby(["match_id", "innings", "team"]):
            idx = g.legal_idx.values
            i = 0
            while i + 2 < len(idx):
                if idx[i + 2] - idx[i] <= 18:
                    j = i + 2
                    while j + 1 < len(idx) and idx[j + 1] - idx[j] <= 6:
                        j += 1
                    rows.append((team, mi, j - i + 1))
                    i = j + 1
                else:
                    i += 1
        d = pd.DataFrame(rows, columns=["team", "match", "wkts"])
        allteams = pd.DataFrame({"team": sorted(I.team.unique())})
        t = allteams.merge(d.groupby("team").agg(collapses=("wkts", "size"), wkts=("wkts", "sum")).reset_index(), on="team", how="left").fillna(0)
        t["tm"] = t.team.map(short)
        t = t.sort_values("collapses", ascending=False)
        fig = px.bar(t, x="tm", y="collapses", text="collapses", color="team", color_discrete_map=TEAM_COLORS,
                     labels={"tm": "", "collapses": "Collapse events"}, title="Collapse detector: 3+ wickets inside 18 balls")
        fig.update_layout(showlegend=False)
        worst = t.iloc[0]
        txt = (f"{int(t.collapses.sum())} collapses in the event; {worst.team} suffered the most ({int(worst.collapses)}, "
               f"losing {int(worst.wkts)} wickets in them). A 'collapse' here means 3 or more wickets within 3 overs.")
        return fig, txt
    block("6. Who collapses?", c6)

# ------------------------------------------------------------------ row 4 (full width)


def c7():
    rows = []
    for r_ in M.itertuples():
        g = L[(L.match_id == r_.match_id) & (L.innings == 2)].sort_values("legal_idx")
        if g.empty:
            continue
        cum = g.total_runs.cumsum().values
        idx = g.legal_idx.values
        for k in range(len(g)):
            if idx[k] % 6 == 0 and idx[k] >= 12 and idx[k] < 300:
                need = r_.target - cum[k]
                left = 300 - idx[k]
                if need <= 0:
                    continue
                req = need / left * 6
                act = cum[k] / idx[k] * 6
                rows.append((r_.label, "Chase succeeded" if r_.chase_win else "Chase failed", idx[k] // 6, act - req))
    d = pd.DataFrame(rows, columns=["label", "Result", "over", "gap"])
    fig = px.line(d, x="over", y="gap", color="Result", line_group="label", hover_name="label",
                  color_discrete_map={"Chase succeeded": "#1b8a3c", "Chase failed": "#e03131"},
                  labels={"over": "Over", "gap": "Current run rate minus required rate"},
                  title="Chase tracker: how far ahead or behind the asking rate")
    fig.add_hline(y=0, line_dash="dash")
    at30 = d[d.over == 30]
    ok = at30[at30.Result == "Chase succeeded"].gap
    bad = at30[at30.Result == "Chase failed"].gap
    txt = "Select more stages to compare successful and failed chases at over 30."
    if len(ok) and len(bad):
        txt = (f"At over 30, successful chases ({len(ok)} still alive) were on average {ok.mean():+.1f} runs/over ahead of the asking rate; "
               f"failed chases ({len(bad)}) were {bad.mean():+.1f}. Chases that completed early drop off the chart once they finish.")
    return fig, txt


block("7. Chase tracker: the asking rate story", c7, height=430)
