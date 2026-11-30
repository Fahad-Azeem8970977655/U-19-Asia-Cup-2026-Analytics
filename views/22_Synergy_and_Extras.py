import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, short, TEAM_COLORS

D = page_setup("Partnership Synergy & Extras", "🔗", "Do two batters score more together than they do alone, and who gifts or saves runs in the extras?")
PT, P, B, SQ, PL, EX = D["partnerships"], D["bat_tot"], D["balls"], D["squads"], D["players"], D["extras"]

min_balls = st.sidebar.slider("Min balls in a partnership", 12, 60, 24, step=6)
sr = dict(zip(P.name, P.sr))
hand = dict(zip(P.name, P.hand))

d = PT.copy()
d["exp"] = d.striker_balls * d.batter1.map(sr) / 100 + d.non_striker_balls * d.batter2.map(sr) / 100
d["act"] = d.striker_runs + d.non_striker_runs
d["syn"] = d.act - d.exp
d["pb"] = d.striker_balls + d.non_striker_balls
d = d.dropna(subset=["exp"])
d = d[d.pb >= min_balls].copy()
d["syn100"] = d.syn / d.pb * 100
d["h1"], d["h2"] = d.batter1.map(hand), d.batter2.map(hand)
d["Pairing"] = np.where(d.h1.isna() | d.h2.isna(), "Unknown", np.where(d.h1 != d.h2, "Left + right", "Same hand"))
d["pair_key"] = d.apply(lambda r: " & ".join(sorted([r.batter1, r.batter2])), axis=1)
d["lbl"] = d.pair_name + " (" + d.team.map(short) + " v " + d.opp.map(short) + ")"

st.caption("Synergy = runs the pair actually scored minus the runs each batter would be expected to score from the balls he faced in the partnership at his own "
           "tournament strike rate. Positive = the pair scored faster together than apart. Batter strike rates include these partnerships, so values are slightly flattered for big stands.")

# ---------------------------------------------------------------- keepers
sq = SQ[SQ.is_wk == 1][["match_id", "team_name", "player_id"]].copy()
pid2name = dict(zip(PL.player_id, PL.name))
sq["keeper"] = sq.player_id.map(pid2name)
by = B[B.match_id.isin(sq.match_id)].merge(sq[["match_id", "team_name", "keeper"]], left_on=["match_id", "opp"], right_on=["match_id", "team_name"], how="left")
kp = by.groupby("keeper").agg(byes=("is_bye", "sum"), balls=("legal_ball", "sum"), inns=("innings", "nunique")).reset_index().dropna()
kp["per100"] = kp.byes / kp.balls * 100
kp["team"] = kp.keeper.map(dict(zip(PL.name, PL.team_name)))

kpi_row([("🔗", "Partnerships analysed", len(d), f"Partnerships of {min_balls}+ balls"),
         ("🌟", "Best synergy", f"{d.sort_values('syn').iloc[-1].pair_name.split(' & ')[0].split()[-1]} & {d.sort_values('syn').iloc[-1].pair_name.split(' & ')[1].split()[-1]} ({d.syn.max():+.0f})" if len(d) else "n/a"),
         ("⚖️", "Share above expectation", f"{(d.syn > 0).mean() * 100:.0f}%" if len(d) else "n/a"),
         ("🧤", "Byes conceded", int(B.is_bye.sum())), ("🦵", "Leg-byes", int(B.is_legbye.sum())),
         ("🚫", "Wides + no-balls", int(B.is_wide.sum() + B.is_noball.sum()))])
takeaways([f"{(d.syn > 0).mean() * 100:.0f}% of {len(d)} partnerships scored more than their two batters' own strike rates predicted; the average synergy is {d.syn.mean():+.1f} runs per partnership." if len(d) else "",
           f"Extras (wides, no-balls, byes and leg-byes) totalled {int(EX.extras.sum())} runs across {EX.match_id.nunique()} matches, about {EX.extras.sum() / EX.match_id.nunique():.0f} per match."])

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        t = pd.concat([d.sort_values("syn").tail(8), d.sort_values("syn").head(8)]).drop_duplicates("lbl").sort_values("syn")
        fig = px.bar(t, x="syn", y="lbl", orientation="h", color="syn", color_continuous_scale="RdYlGn", range_color=[-30, 30],
                     text=t.apply(lambda x: f"{int(x.act)} (exp {x.exp:.0f})", axis=1), labels={"syn": "Runs above expectation", "lbl": ""},
                     title="Best and worst partnerships: actual vs expected runs")
        fig.update_layout(coloraxis_showscale=False)
        b, w = t.iloc[-1], t.iloc[0]
        txt = f"Best: {b.pair_name} scored {int(b.act)} vs {b.exp:.0f} expected ({b.syn:+.0f}); worst: {w.pair_name} {int(w.act)} vs {w.exp:.0f} ({w.syn:+.0f})."
        return fig, txt
    block("1. Partnerships that beat (or missed) the sum of their parts", c1, height=520)

with r:
    def c2():
        fig = px.scatter(d, x="exp", y="act", color="Pairing", size="pb", hover_name="lbl",
                         color_discrete_map={"Left + right": "#e8590c", "Same hand": "#0B1F3A", "Unknown": "#adb5bd"},
                         labels={"exp": "Expected runs (from each batter's own strike rate)", "act": "Actual runs"}, title="Actual vs expected runs for every partnership")
        mx = max(d.exp.max(), d.act.max())
        fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dot", color="#868e96"), name="No synergy", hoverinfo="skip"))
        txt = f"{int((d.syn > 0).sum())} of {len(d)} partnerships sit above the line. The spread widens for long stands, so big partnerships can over- or under-shoot by 20+ runs."
        return fig, txt
    block("2. Expected vs actual", c2, height=520)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        t = d[d.Pairing != "Unknown"].groupby("Pairing").agg(n=("syn", "size"), s=("syn100", "mean"), se=("syn100", lambda x: x.std() / np.sqrt(max(len(x), 1)))).reset_index()
        fig = px.bar(t, x="Pairing", y="s", text=t.apply(lambda x: f"{x.s:+.1f} (n={int(x.n)})", axis=1), error_y="se", color="Pairing",
                     color_discrete_map={"Left + right": "#e8590c", "Same hand": "#0B1F3A"}, labels={"s": "Synergy per 100 balls", "Pairing": ""},
                     title="Do left-right pairs score more than their individual rates predict?")
        fig.update_layout(showlegend=False)
        lr, sh = t[t.Pairing == "Left + right"], t[t.Pairing == "Same hand"]
        txt = (f"Left-right pairs: {lr.s.iloc[0]:+.1f} runs per 100 balls vs same-hand pairs {sh.s.iloc[0]:+.1f}. The error bars (1 standard error) overlap heavily, "
               "so the difference is within the noise." if len(lr) and len(sh) else "Not enough data for both pairings.")
        return fig, txt
    block("3. The left-right myth", c3)

with r:
    def c4():
        d2 = d.assign(slot=d.pair.clip(upper=8))
        t = d2.groupby("slot").agg(n=("syn", "size"), s=("syn100", "mean")).reset_index()
        fig = px.bar(t, x="slot", y="s", text=t.apply(lambda x: f"n={int(x.n)}", axis=1), color_discrete_sequence=["#0F766E"],
                     labels={"slot": "Partnership for wicket number (8 = 8th or later)", "s": "Synergy per 100 balls"}, title="Synergy by partnership slot")
        fig.update_xaxes(dtick=1)
        b = t.sort_values("s").iloc[-1]
        w = t.sort_values("s").iloc[0]
        txt = f"Best slot: partnership for wicket {int(b.slot)} ({b.s:+.1f} per 100 balls); weakest: {int(w.slot)} ({w.s:+.1f}). Slots with only a handful of stands are noisy."
        return fig, txt
    block("4. Where in the order do pairs click?", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        d3 = d[d.pb >= 18].copy()
        d3["Dominant partner share %"] = d3.top_share
        fig = px.scatter(d3, x="Dominant partner share %", y="syn100", color="team", color_discrete_map=TEAM_COLORS, hover_name="lbl",
                         labels={"syn100": "Synergy per 100 balls"}, title="Carry job or true partnership? Synergy vs how one-sided the stand was")
        fig.add_hline(y=0, line_dash="dot")
        k = np.polyfit(d3.top_share, d3.syn100, 1)
        rr_ = d3.top_share.corr(d3.syn100)
        txt = (f"Correlation between one-sidedness and synergy: {rr_:+.2f}, " +
               ("essentially no relationship: carry jobs and shared stands beat expectation about equally often." if abs(rr_) < 0.2 else
                ("one-sided stands tended to beat expectation more often." if rr_ > 0 else "shared stands tended to beat expectation more often.")))
        return fig, txt
    block("5. One-sided vs shared stands", c5)

with r:
    def c6():
        g = d.groupby("pair_key").agg(n=("syn", "size"), pb=("pb", "sum"), syn=("syn", "sum"), act=("act", "sum")).reset_index()
        g = g[g.n >= 2].copy()
        if g.empty:
            raise ValueError("no repeat pairs")
        g["s100"] = g.syn / g.pb * 100
        g = g.sort_values("s100")
        fig = px.bar(g, x="s100", y="pair_key", orientation="h", text=g.apply(lambda x: f"{int(x.n)} stands, {int(x.act)} runs", axis=1),
                     color="s100", color_continuous_scale="RdYlGn", range_color=[-30, 30], labels={"s100": "Synergy per 100 balls", "pair_key": ""},
                     title="Pairs who batted together more than once")
        fig.update_layout(coloraxis_showscale=False)
        b = g.iloc[-1]
        txt = f"{len(g)} pairs batted together repeatedly. Best: {b.pair_key} ({b.s100:+.1f} per 100 balls over {int(b.n)} stands)."
        return fig, txt
    block("6. Repeat partnerships", c6)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c7():
        k = kp.sort_values("byes", ascending=False)
        fig = px.bar(k, x="keeper", y="byes", color="team", color_discrete_map={t: TEAM_COLORS.get(t, "#555") for t in k.team.unique()},
                     text=k.per100.round(2).astype(str) + " / 100 balls", labels={"keeper": "", "byes": "Byes conceded"}, title="Wicketkeepers: byes conceded")
        fig.update_xaxes(tickangle=45)
        tot = int(k.byes.sum())
        txt = (f"Only {tot} byes were conceded in the whole tournament, at most {int(k.byes.max())} by one keeper "
               f"({k.sort_values('byes').iloc[-1].keeper}). That is far too few to rank keepers: treat this as descriptive.")
        return fig, txt
    block("7. Keepers and byes (tiny sample)", c7, height=430)

with r:
    def c8():
        e = EX.groupby("bowling_team")[["wides", "no_balls", "byes", "leg_byes"]].sum().reset_index()
        e["tm"] = e.bowling_team.map(short)
        long = e.melt(id_vars=["bowling_team", "tm"], value_vars=["wides", "no_balls", "byes", "leg_byes"], var_name="Type", value_name="Extras")
        long["Type"] = long.Type.map({"wides": "Wides", "no_balls": "No-balls", "byes": "Byes", "leg_byes": "Leg-byes"})
        fig = px.bar(long, x="tm", y="Extras", color="Type", barmode="stack", labels={"tm": ""},
                     color_discrete_map={"Wides": "#f0a500", "No-balls": "#e03131", "Byes": "#1f6fd1", "Leg-byes": "#74c0fc"},
                     title="Extras conceded by fielding team and type")
        e["tot"] = e[["wides", "no_balls", "byes", "leg_byes"]].sum(axis=1)
        w = e.sort_values("tot").iloc[-1]
        nm = EX[EX.bowling_team == w.bowling_team].match_id.nunique()
        txt = (f"{w.bowling_team} conceded the most extras ({int(w.tot)} over {nm} matches, of which {int(w.wides)} wides). "
               f"Wides are {long[long.Type == 'Wides'].Extras.sum() / long.Extras.sum() * 100:.0f}% of all extras; teams that played more matches naturally have more.")
        return fig, txt
    block("8. Extras by type", c8, height=430)
