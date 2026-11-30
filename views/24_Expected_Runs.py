import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, GROUP_COLORS, TEAM_COLORS, PHASE_COLORS
from utils.xruns import fit

D = page_setup("Expected Runs (xRuns)", "🧪", "Delivery quality vs what actually happened: who beat the ball they were bowled, and who was beaten by luck")
B = D["balls_all"]                      # the model is fitted on the whole event
R = fit(B)
T = R["t"]
sd = R["resid_sd"]
keep = set(D["balls"].match_id)
T = T[T.match_id.isin(keep)].copy()      # stage filter applies to the displayed results
min_n = st.sidebar.slider("Min tracked balls (player charts)", 30, 150, 60, step=10)

st.caption(f"How it works: each legal delivery with tracked landing coordinates gets an expected number of runs off the bat from where it landed (6x6 grid), "
           f"the bowler type and the phase, learned from the whole tournament and predicted out-of-fold. The landing spot explains about {R['r2'] * 100:.0f}% of ball-to-ball variation in runs, "
           "so this separates a good delivery from a poor one only partly; the rest is batter skill, bowler skill and luck. Differences below are in runs off the bat on legal balls.")

bt = T.groupby("batter").agg(n=("xruns", "size"), act=("batter_runs", "sum"), exp=("xruns", "sum"), team=("team", "first")).reset_index()
bt = bt[bt.n >= min_n].copy()
bt["d100"] = (bt.act - bt.exp) / bt.n * 100
bt["se"] = sd / np.sqrt(bt.n) * 100
bt["sr"] = bt.act / bt.n * 100
bt["xsr"] = bt.exp / bt.n * 100
bw = T.groupby("bowler").agg(n=("xruns", "size"), act=("batter_runs", "sum"), exp=("xruns", "sum"), team=("opp", "first"), grp=("bowler_group", "first")).reset_index()
bw = bw[bw.n >= min_n].copy()
bw["saved"] = (bw.exp - bw.act) / bw.n * 6
bw["se"] = 6 * sd / np.sqrt(bw.n)
bw["ec"] = bw.act / bw.n * 6
bw["xec"] = bw.exp / bw.n * 6

kpi_row([("🧪", "Tracked legal balls", f"{len(T):,}"), ("📈", "Variation explained by landing spot", f"{R['r2'] * 100:.0f}%", "Cross-validated R-squared of expected runs vs actual runs"),
         ("🏏", "Best batter vs expectation", f"{bt.sort_values('d100').iloc[-1]['batter']} ({bt.d100.max():+.0f}/100 balls)"),
         ("🎯", "Best bowler vs expectation", f"{bw.sort_values('saved').iloc[-1]['bowler']} ({bw.saved.max():+.1f}/over)"),
         ("⚖️", "Average expected runs per over", f"{T.xruns.mean() * 6:.2f}"), ("🏟️", "Average actual runs per over", f"{T.batter_runs.mean() * 6:.2f}")])
takeaways([f"Landing spot explains about <b>{R['r2'] * 100:.0f}%</b> of the variation in runs per ball. Treat the leaderboards as hints: with 60-180 balls per player, one standard error is "
           f"about ±{(sd / np.sqrt(100) * 100):.0f} runs per 100 balls for batters.",
           f"Batters who beat their deliveries by the most: {', '.join(bt.sort_values('d100', ascending=False).batter.head(3))}. Bowlers who got better results than their deliveries deserved: {', '.join(bw.sort_values('saved', ascending=False).bowler.head(3))}."])

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        t = T.copy()
        t["dec"] = pd.qcut(t.xruns, 10, duplicates="drop")
        c = t.groupby("dec", observed=True).agg(x=("xruns", "mean"), a=("batter_runs", "mean"), n=("xruns", "size")).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=c.x, y=c.a, mode="lines+markers", name="Actual runs per ball", line=dict(color="#0B1F3A", width=3),
                                 hovertext=c.n.astype(str) + " balls"))
        mx = max(c.x.max(), c.a.max())
        fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dot", color="#868e96"), name="Perfect prediction"))
        fig.update_layout(title="Does the model work? Predicted vs actual runs per ball (ten equal groups)", xaxis_title="Expected runs per ball", yaxis_title="Actual runs per ball")
        lo, hi = c.iloc[0], c.iloc[-1]
        txt = (f"Deliveries expected to yield {lo.x:.2f} runs gave {lo.a:.2f}; those expected to yield {hi.x:.2f} gave {hi.a:.2f}. "
               "The line climbs steadily, so the model ranks deliveries sensibly, though the very best balls for batters are slightly underestimated.")
        return fig, txt
    block("1. Calibration check", c1)

with r:
    def c2():
        t = T.groupby(["bowler_group", "phase_s"]).agg(a=("batter_runs", "mean"), x=("xruns", "mean"), n=("xruns", "size")).reset_index()
        t["Actual"] = t.a * 6
        t["Expected from the deliveries"] = t.x * 6
        long = t.melt(id_vars=["bowler_group", "phase_s", "n"], value_vars=["Actual", "Expected from the deliveries"], var_name="Measure", value_name="rpo")
        fig = px.bar(long, x="phase_s", y="rpo", color="Measure", barmode="group", facet_col="bowler_group", text=long.rpo.round(2),
                     category_orders={"phase_s": ["Powerplay", "Middle", "Death"]}, color_discrete_sequence=["#0B1F3A", "#74c0fc"],
                     labels={"phase_s": "", "rpo": "Runs per over"}, title="Actual vs expected runs per over by phase and bowler type")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        g = t.assign(g=t.Actual - t["Expected from the deliveries"]).sort_values("g")
        txt = (f"Batters did best relative to the deliveries against {g.iloc[-1].bowler_group} in the {g.iloc[-1].phase_s} ({g.iloc[-1].g:+.2f} runs/over) "
               f"and worst against {g.iloc[0].bowler_group} in the {g.iloc[0].phase_s} ({g.iloc[0].g:+.2f}). Across all balls the average gap is zero by construction.")
        return fig, txt
    block("2. Where batters beat the deliveries", c2)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        d = pd.concat([bt.sort_values("d100").tail(8), bt.sort_values("d100").head(6)]).drop_duplicates("batter").sort_values("d100")
        fig = px.bar(d, x="d100", y="batter", orientation="h", color="d100", color_continuous_scale="RdYlGn", range_color=[-40, 40], error_x="se",
                     text=d.apply(lambda x: f"{int(x.act)} vs {x.exp:.0f}", axis=1), labels={"d100": "Runs above expected per 100 balls", "batter": ""},
                     title="Batters: actual vs expected runs (label = actual vs expected, bars = 1 standard error)")
        fig.update_layout(coloraxis_showscale=False)
        clear = bt[bt.d100 - 2 * bt.se > 0]
        txt = (f"{len(clear)} batters clearly beat their deliveries (more than 2 standard errors): " + (", ".join(clear.batter.head(4)) if len(clear) else "none") +
               ". Everyone else is within what luck can explain.")
        return fig, txt
    block("3. Batters vs the balls they faced", c3, height=480)

with r:
    def c4():
        fig = px.scatter(bt, x="xsr", y="sr", size="n", color="team", color_discrete_map=TEAM_COLORS, hover_name="batter",
                         labels={"xsr": "Strike rate the deliveries deserved", "sr": "Actual strike rate"}, title="Tough or easy deliveries? Expected vs actual strike rate")
        mx = max(bt.xsr.max(), bt.sr.max())
        mn = min(bt.xsr.min(), bt.sr.min())
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", line=dict(dash="dot", color="#868e96"), showlegend=False, hoverinfo="skip"))
        tough = bt.sort_values("xsr").iloc[0]
        easy = bt.sort_values("xsr").iloc[-1]
        txt = (f"Faced the toughest deliveries: {tough.batter} (deserved SR {tough.xsr:.0f}, actual {tough.sr:.0f}); the friendliest: {easy.batter} (deserved {easy.xsr:.0f}, actual {easy.sr:.0f}). "
               "Dots above the line beat their deliveries.")
        return fig, txt
    block("4. Strike rate: deserved vs actual", c4, height=480)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        d = pd.concat([bw.sort_values("saved").tail(8), bw.sort_values("saved").head(6)]).drop_duplicates("bowler").sort_values("saved")
        fig = px.bar(d, x="saved", y="bowler", orientation="h", color="saved", color_continuous_scale="RdYlGn", range_color=[-2.5, 2.5], error_x="se",
                     text=d.apply(lambda x: f"{x.act:.0f} vs {x.exp:.0f}", axis=1), labels={"saved": "Runs saved vs expected per over", "bowler": ""},
                     title="Bowlers: runs conceded vs what their deliveries deserved (label = actual vs expected)")
        fig.update_layout(coloraxis_showscale=False)
        clear = bw[bw.saved - 2 * bw.se > 0]
        txt = (f"{len(clear)} bowlers clearly beat their deliveries: " + (", ".join(clear.bowler.head(4)) if len(clear) else "none") +
               ". A positive value means batters scored less than the landing spots usually allow (good execution or good luck).")
        return fig, txt
    block("5. Bowlers vs the balls they bowled", c5, height=480)

with r:
    def c6():
        fig = px.scatter(bw, x="xec", y="ec", size="n", color="grp", color_discrete_map=GROUP_COLORS, hover_name="bowler",
                         labels={"xec": "Economy the deliveries deserved", "ec": "Actual economy"}, title="Bowlers: deserved vs actual economy")
        mx = max(bw.xec.max(), bw.ec.max())
        mn = min(bw.xec.min(), bw.ec.min())
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines", line=dict(dash="dot", color="#868e96"), showlegend=False, hoverinfo="skip"))
        unl = bw.sort_values("saved").iloc[0]
        txt = f"Most 'unlucky' (conceded more than deserved): {unl.bowler} (economy {unl.ec:.2f} vs deserved {unl.xec:.2f}). Dots below the line did better than their deliveries suggest."
        return fig, txt
    block("6. Deserved vs actual economy", c6, height=480)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        t = T.groupby("team").agg(a=("batter_runs", "mean"), x=("xruns", "mean"), n=("xruns", "size")).reset_index()
        t["Actual"] = t.a * 6
        t["Expected"] = t.x * 6
        t["tm"] = t.team.map(short)
        long = t.melt(id_vars=["team", "tm", "n"], value_vars=["Actual", "Expected"], var_name="Measure", value_name="rpo")
        fig = px.bar(long, x="tm", y="rpo", color="Measure", barmode="group", color_discrete_sequence=["#0B1F3A", "#74c0fc"], text=long.rpo.round(2),
                     labels={"tm": "", "rpo": "Runs per over off the bat"}, title="Teams batting: actual vs expected runs per over")
        g = t.assign(g=t.Actual - t.Expected).sort_values("g")
        txt = f"{g.iloc[-1].team} beat their deliveries most ({g.g.iloc[-1]:+.2f} runs/over); {g.iloc[0].team} fell furthest short ({g.g.iloc[0]:+.2f})."
        return fig, txt
    block("7. Team batting vs expectation", c7)

with r:
    def c8():
        t = T.groupby(["match_id", "innings", "team", "opp"]).agg(a=("batter_runs", "sum"), x=("xruns", "sum"), n=("xruns", "size")).reset_index()
        t = t[t.n >= 150].copy()
        t["d"] = t.a - t.x
        t = t.merge(D["matches_all"][["match_id", "label"]], on="match_id")
        t["lbl"] = t.team.map(short) + " in " + t.label.str.replace(r" \(.*\)", "", regex=True)
        top = pd.concat([t.sort_values("d").tail(6), t.sort_values("d").head(4)]).drop_duplicates("lbl").sort_values("d")
        fig = px.bar(top, x="d", y="lbl", orientation="h", color="d", color_continuous_scale="RdYlGn", range_color=[-40, 40], text=top.d.round(0).astype(int),
                     labels={"d": "Runs above expected in the innings", "lbl": ""}, title="Innings that most beat (or missed) their deliveries")
        fig.update_layout(coloraxis_showscale=False)
        b = top.iloc[-1]
        txt = f"{b.lbl} scored {b.d:+.0f} runs more than the deliveries suggested ({int(b.a)} vs {b.x:.0f}). Innings with 150+ tracked balls only."
        return fig, txt
    block("8. Innings that beat the ball", c8, height=430)
