import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.common import kpi_row, page_setup, block, takeaways, GROUP_COLORS, PHASE_COLORS

D = page_setup("Bowler Accuracy", "📍", "How tightly each bowler groups deliveries, and whether accuracy actually pays")
B = D["balls"]

min_n = st.sidebar.slider("Min tracked balls (bowler charts)", 30, 150, 60, step=10)

T = B.dropna(subset=["x_pitch", "y_pitch"]).copy()
T["group"] = T.bowler_group
cent = T.groupby("bowler").agg(mx=("x_pitch", "mean"), my=("y_pitch", "mean"))
T = T.merge(cent, left_on="bowler", right_index=True)
T["miss"] = np.hypot(T.x_pitch - T.mx, T.y_pitch - T.my)          # distance from the bowler's own average landing spot

g = T.groupby("bowler")
S = g.agg(n=("x_pitch", "size"), sx=("x_pitch", "std"), sy=("y_pitch", "std"), spread=("miss", "median"),
          group=("group", lambda s: s.mode().iat[0]), team=("team", lambda s: "")).reset_index()
leg = T[T.legal_ball == 1].groupby("bowler").agg(balls=("legal_ball", "sum"), runs=("bowler_runs", "sum"), wk=("bowler_wicket", "sum"),
                                                  dots=("is_dot", "sum"), bd=("boundary", "sum")).reset_index()
S = S.merge(leg, on="bowler")
S["econ"] = S.runs / S.balls * 6
S["wk100"] = S.wk / S.balls * 100
S["dot_pct"] = S.dots / S.balls * 100
S["bdry_pct"] = S.bd / S.balls * 100
Q = S[S.n >= min_n].copy()

st.caption("Accuracy = how far a bowler's deliveries land from his OWN average landing spot (median distance, raw feed units; lower = tighter). "
           "The feed does not document the coordinate system, so only relative comparisons are made, and pace and spin are compared within their own type.")

kpi_row([("📍", "Tracked balls", f"{len(T):,}"), ("🎯", "Bowlers compared", len(Q), f"Bowlers with {min_n}+ tracked balls"),
         ("🥇", "Tightest bowler", Q.sort_values("spread").iloc[0].bowler if len(Q) else "n/a"),
         ("💨", "Median spread: pace", f"{Q[Q.group == 'Pace'].spread.median():.0f}"),
         ("🌀", "Median spread: spin", f"{Q[Q.group == 'Spin'].spread.median():.0f}"),
         ("📊", "Tracking coverage", f"{B.x_pitch.notna().mean() * 100:.0f}%")])

# ---------------------------------------------------------------- takeaways
tk = []
if len(Q) >= 5:
    tk.append(f"Tightest bowler (min {min_n} tracked balls): <b>{Q.sort_values('spread').iloc[0].bowler}</b>; loosest: "
              f"<b>{Q.sort_values('spread').iloc[-1].bowler}</b>.")
    r_e = Q.spread.corr(Q.econ)
    r_w = Q.spread.corr(Q.wk100)
    tk.append(f"Pooling pace and spin ({len(Q)} bowlers), looser grouping goes with higher economy (r = {r_e:+.2f}) and "
              f"{'more' if r_w > 0 else 'fewer'} wickets per ball (r = {r_w:+.2f}). Pace and spin differ in both, so chart 4 compares like with like.")
takeaways(tk)

# ------------------------------------------------------------------ row 1
bowlers = S[S.n >= 30].sort_values("wk", ascending=False).bowler.tolist()
sel = st.sidebar.selectbox("Bowler for the landing map", bowlers) if bowlers else None

l, r = st.columns([1.1, 0.9])
with l:
    def c1():
        d = T[T.bowler == sel].copy()
        d["Outcome"] = np.select([d.bowler_wicket == 1, d.boundary == 1, d.is_wide == 1, d.is_dot == 1],
                                 ["Wicket", "Boundary", "Wide", "Dot"], default="Runs (1-3)")
        cols = {"Wicket": "#e03131", "Boundary": "#f0a500", "Wide": "#868e96", "Dot": "#74c0fc", "Runs (1-3)": "#51cf66"}
        fig = go.Figure()
        for k, c in cols.items():
            s = d[d.Outcome == k]
            if len(s):
                fig.add_trace(go.Scatter(x=s.x_pitch, y=s.y_pitch, mode="markers", name=k,
                                         marker=dict(size=9 if k in ("Wicket", "Boundary") else 6, color=c, opacity=0.85,
                                                     line=dict(width=0.5, color="#333")),
                                         hovertext=s.commentary.astype(str).str[:90], hoverinfo="text"))
        cov = np.cov(d.x_pitch, d.y_pitch)
        vals, vecs = np.linalg.eigh(cov)
        th = np.linspace(0, 2 * np.pi, 80)
        ell = (vecs @ np.diag(1.5 * np.sqrt(np.maximum(vals, 0))) @ np.vstack([np.cos(th), np.sin(th)]))
        fig.add_trace(go.Scatter(x=d.x_pitch.mean() + ell[0], y=d.y_pitch.mean() + ell[1], mode="lines", name="Typical area",
                                 line=dict(color="#212529", dash="dash")))
        fig.add_trace(go.Scatter(x=[d.x_pitch.mean()], y=[d.y_pitch.mean()], mode="markers", name="Average spot",
                                 marker=dict(symbol="x", size=13, color="#212529")))
        fig.update_layout(title=f"{sel}: where {len(d)} deliveries landed", xaxis_title="Pitch x (raw)", yaxis_title="Pitch y (raw)")
        row = S[S.bowler == sel].iloc[0]
        wk_y = d[d.bowler_wicket == 1].y_pitch.mean()
        bd_y = d[d.boundary == 1].y_pitch.mean()
        txt = (f"{sel} ({row.group}): spread {row.spread:.0f}, economy {row.econ:.2f}, {int(row.wk)} wickets. "
               f"Average landing y for wicket balls {wk_y:.0f} vs boundary balls {bd_y:.0f} (overall {d.y_pitch.mean():.0f})."
               if d.bowler_wicket.sum() and d.boundary.sum() else f"{sel}: spread {row.spread:.0f}, economy {row.econ:.2f}.")
        return fig, txt
    block("1. Landing map of the selected bowler (sidebar)", c1, height=520)

with r:
    def c2():
        d = Q.sort_values("spread")
        d = pd.concat([d.head(10), d.tail(10)]).drop_duplicates("bowler").sort_values("spread", ascending=False)
        fig = px.bar(d, x="spread", y="bowler", color="group", orientation="h", color_discrete_map=GROUP_COLORS,
                     hover_data=["n", "econ", "wk"], labels={"spread": "Typical miss distance (lower = tighter)", "bowler": ""},
                     title="Ten tightest and ten loosest bowlers")
        tight = Q.sort_values("spread").iloc[0]
        txt = (f"{tight.bowler} grouped the tightest ({tight.spread:.0f}) at {tight.econ:.2f} an over. "
               f"Median spread: pace {Q[Q.group == 'Pace'].spread.median():.0f} vs spin {Q[Q.group == 'Spin'].spread.median():.0f}.")
        return fig, txt
    block("2. Accuracy ranking", c2, height=520)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        fig = px.scatter(Q, x="spread", y="econ", size="balls", color="group", color_discrete_map=GROUP_COLORS, hover_name="bowler",
                         labels={"spread": "Typical miss distance", "econ": "Economy"}, title="Does tighter mean cheaper?")
        k = np.polyfit(Q.spread, Q.econ, 1)
        xs = np.linspace(Q.spread.min(), Q.spread.max(), 20)
        fig.add_trace(go.Scatter(x=xs, y=k[0] * xs + k[1], mode="lines", line=dict(color="#212529", dash="dot"), name="Trend"))
        r_ = Q.spread.corr(Q.econ)
        txt = (f"Correlation {r_:+.2f} across {len(Q)} bowlers: each +10 in spread goes with about {k[0] * 10:+.2f} runs an over. "
               "Pace and spin sit at different levels, so see chart 4 for the like-for-like split.")
        return fig, txt
    block("3. Accuracy vs economy", c3)

with r:
    def c4():
        rows = []
        for grp, d in Q.groupby("group"):
            cut = d.spread.median()
            for lab, s in [("Tighter half", d[d.spread <= cut]), ("Looser half", d[d.spread > cut])]:
                b = s.balls.sum()
                rows.append((grp, lab, len(s), s.runs.sum() / b * 6, s.dots.sum() / b * 100, s.bd.sum() / b * 100, s.wk.sum() / b * 100))
        t = pd.DataFrame(rows, columns=["group", "Half", "bowlers", "Economy", "Dot %", "Boundary %", "Wickets per 100 balls"])
        long = t.melt(id_vars=["group", "Half", "bowlers"], var_name="Metric", value_name="Value")
        long["g"] = long.group + " - " + long.Half
        fig = px.bar(long, x="Metric", y="Value", color="Half", barmode="group", facet_row="group", hover_data=["bowlers"],
                     color_discrete_map={"Tighter half": "#1b8a3c", "Looser half": "#e8590c"}, title="Tighter vs looser bowlers, within pace and within spin")
        fig.update_yaxes(matches=None)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        p = t[t.group == "Pace"].set_index("Half")
        txt = (f"Among pace bowlers the tighter half went for {p.loc['Tighter half', 'Economy']:.2f} an over vs {p.loc['Looser half', 'Economy']:.2f} "
               f"for the looser half, and took {p.loc['Tighter half', 'Wickets per 100 balls']:.1f} vs {p.loc['Looser half', 'Wickets per 100 balls']:.1f} wickets per 100 balls. "
               "Halves are small groups of bowlers, so this shows direction, not proof.")
        return fig, txt
    block("4. Tighter half vs looser half", c4, height=470)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        fig = px.scatter(Q, x="sx", y="sy", size="balls", color="group", color_discrete_map=GROUP_COLORS, hover_name="bowler",
                         labels={"sx": "Variation in x (side-to-side)", "sy": "Variation in y (along the pitch)"},
                         title="Two kinds of inconsistency: x vs y variation")
        fig.add_vline(x=Q.sx.median(), line_dash="dot")
        fig.add_hline(y=Q.sy.median(), line_dash="dot")
        a = Q[(Q.sx < Q.sx.median()) & (Q.sy < Q.sy.median())].sort_values("econ")
        txt = (f"{len(a)} bowlers are below the median on BOTH dimensions" + (f", the cheapest being {a.iloc[0].bowler} ({a.iloc[0].econ:.2f})." if len(a) else ".") +
               " Bowlers right of the line wander side to side; bowlers above it vary their length.")
        return fig, txt
    block("5. Line consistency vs length consistency", c5)

with r:
    def c6():
        d = T[T.legal_ball == 1].dropna(subset=["group"]).copy()
        d["xb"] = pd.cut(d.x_pitch, np.linspace(-225, 225, 7))
        d["yb"] = pd.cut(d.y_pitch, np.linspace(-225, 275, 7))
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Pace", "Spin"], shared_yaxes=True)
        mins = []
        for i, grp in enumerate(["Pace", "Spin"], start=1):
            s = d[d.group == grp].groupby(["yb", "xb"], observed=True).agg(n=("bowler_runs", "size"), rpb=("bowler_runs", "mean")).reset_index()
            s.loc[s.n < 15, "rpb"] = np.nan
            piv = s.pivot(index="yb", columns="xb", values="rpb")
            fig.add_trace(go.Heatmap(z=(piv.values * 6), colorscale="RdYlGn_r", showscale=(i == 2), colorbar=dict(title="Runs/over"),
                                     text=np.round(piv.values * 6, 1), texttemplate="%{text}", zmin=2, zmax=10), row=1, col=i)
            mins.append((grp, np.nanmin(piv.values * 6), np.nanmax(piv.values * 6)))
        fig.update_layout(title="Cost map: runs per over by landing cell (cells with 15+ balls)")
        fig.update_xaxes(showticklabels=False)
        fig.update_yaxes(showticklabels=False)
        txt = "; ".join(f"{g}: cheapest cell {lo:.1f}, dearest cell {hi:.1f} runs an over" for g, lo, hi in mins) + \
              ". Rows run along the pitch and columns across it, using the feed's raw axes."
        return fig, txt
    block("6. Where it hurts: cost map by landing cell", c6)

# ------------------------------------------------------------------ row 4 (full width)


def c7():
    d = T.dropna(subset=["group"])
    t = d.groupby(["group", "phase"], observed=True).agg(miss=("miss", "median"), n=("miss", "size")).reset_index()
    fig = px.bar(t, x="phase", y="miss", color="group", barmode="group", color_discrete_map=GROUP_COLORS, text=t.miss.round(0),
                 category_orders={"phase": ["Powerplay", "Middle", "Death"]}, hover_data=["n"],
                 labels={"miss": "Median miss distance (lower = tighter)", "phase": ""}, title="Does accuracy change with the phase of the innings?")
    p = t[t.group == "Pace"].set_index("phase").miss
    s = t[t.group == "Spin"].set_index("phase").miss
    txt = (f"Pace is loosest in the {p.idxmax()} ({p.max():.0f}) and tightest in the {p.idxmin()} ({p.min():.0f}); "
           f"spin is loosest in the {s.idxmax()} ({s.max():.0f}) and tightest in the {s.idxmin()} ({s.min():.0f}). "
           "Distances are measured from each bowler's own average spot, so differences are about control, not about which end he bowls from.")
    return fig, txt


block("7. Accuracy by phase", c7, height=420)
