import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.captain import over_table
from utils.common import kpi_row, page_setup, block, takeaways, short, GROUP_COLORS, TEAM_COLORS
from utils.impact import compute
from utils.winprob import fit_model

D = page_setup("Captaincy & Bowling Changes", "🧠", "How captains used their bowlers: spells, spin timing, who gets pulled and who closes")
B, M, I = D["balls"], D["matches"], D["innings"]
O = over_table(B)
O = O[O.group.isin(["Pace", "Spin"])].copy()
O = O.merge(I[["match_id", "innings", "won", "label"]], on=["match_id", "innings"], how="left")
O["bowl_won"] = ~O.won.fillna(False).astype(bool)
sp = O[O.spell_end]
elig = O[(O.overs_so_far < 10) & (O.over <= O.groupby(["match_id", "innings"]).over.transform("max") - 2)].copy()

# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("### Page controls")
ml = M.sort_values("match_no").apply(lambda r: f"{r.match_no}. {r.label}", axis=1).tolist()
msel = st.sidebar.selectbox("Match for the bowling-change chart", ml, index=len(ml) - 1)
isel = st.sidebar.radio("Bowling innings", ["Innings 1", "Innings 2"], horizontal=True)
tsel = st.sidebar.selectbox("Bowling team (spin/pace chart)", ["All teams"] + sorted(O.team.unique()))

# ---------------------------------------------------------------- KPIs + takeaways
first_spin = O[O.group == "Spin"].groupby(["match_id", "innings"]).over.min()
pull_hi = elig[elig.runs >= 10].pulled.mean() * 100
pull_lo = elig[elig.runs <= 3].pulled.mean() * 100
kpi_row([("🔄", "Overs analysed", f"{len(O):,}"),
         ("👥", "Bowlers used per innings", f"{O.groupby(['match_id', 'innings']).bowler.nunique().mean():.1f}"),
         ("⏱️", "Average spell", f"{sp.spell_len.mean():.1f} overs", "Consecutive turns by one bowler (alternate overs from one end)"),
         ("💨", "Overs bowled by pace", f"{(O.group == 'Pace').mean() * 100:.0f}%"),
         ("🌀", "Median first spin over", f"{first_spin.median():.0f}"),
         ("✂️", "Pulled after a 10+ run over", f"{pull_hi:.0f}%", "Share of such overs after which the bowler's spell ended with overs still left")])

wk_pull = elig[elig.wk > 0].pulled.mean() * 100
nowk_pull = elig[elig.wk == 0].pulled.mean() * 100
takeaways([f"A bowler is pulled after <b>{pull_hi:.0f}%</b> of overs costing 10+ runs but only <b>{pull_lo:.0f}%</b> of overs costing 3 or fewer.",
           f"Captains stick with a wicket-taker: only <b>{wk_pull:.0f}%</b> are pulled after an over with a wicket vs {nowk_pull:.0f}% without.",
           f"Spin was first used around over <b>{first_spin.median():.0f}</b> (earliest over {int(first_spin.min())}, latest {int(first_spin.max())}) and every one of the {len(first_spin)} innings used it."])

# ------------------------------------------------------------------ row 1: timeline
def c1():
    mid = int(M[M.match_no == int(msel.split(".")[0])].match_id.iloc[0])
    inn = 1 if isel == "Innings 1" else 2
    g = O[(O.match_id == mid) & (O.innings == inn)].copy()
    order = g.sort_values("over").drop_duplicates("bowler").bowler.tolist()
    g["txt"] = g.runs.astype(int).astype(str) + np.where(g.wk > 0, "W", "")
    fig = go.Figure(go.Scatter(x=g.over, y=g.bowler, mode="markers+text", text=g.txt, textfont=dict(size=10),
                               marker=dict(symbol="square", size=24, color=g.runs, colorscale="RdYlGn_r", cmin=0, cmax=14,
                                           colorbar=dict(title="Runs in over"), line=dict(width=1, color="#ffffff")),
                               hovertext=g["group"] + " | over " + g.over.astype(str), hoverinfo="text"))
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1])
    fig.update_xaxes(range=[0.3, 50.7], dtick=5, title="Over")
    fig.update_layout(title=f"Bowling changes: {msel}, {isel} (box = runs in the over, W = wicket)")
    ch = g.team.iloc[0]
    txt = (f"{ch} used {g.bowler.nunique()} bowlers in {len(g)} overs; the first spinner came on in over "
           f"{int(g[g.group == 'Spin'].over.min()) if (g.group == 'Spin').any() else 'n/a'}. Biggest over: {int(g.runs.max())} runs "
           f"(over {int(g.loc[g.runs.idxmax()].over)}, {g.loc[g.runs.idxmax()].bowler}).")
    return fig, txt


block("1. The bowling plan of one innings (choose in the sidebar)", c1, height=430)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c2():
        d = O if tsel == "All teams" else O[O.team == tsel]
        t = d.groupby(["over", "group"]).size().reset_index(name="n")
        t["share"] = t.n / t.groupby("over").n.transform("sum") * 100
        fig = px.bar(t, x="over", y="share", color="group", color_discrete_map=GROUP_COLORS, hover_data=["n"],
                     labels={"over": "Over", "share": "% of overs bowled by this type"}, title=f"Pace vs spin by over number ({tsel})")
        s = d.assign(ph=np.where(d.over <= 10, "1-10", np.where(d.over <= 40, "11-40", "41-50"))).groupby("ph").apply(
            lambda x: (x.group == "Spin").mean() * 100, include_groups=False)
        txt = (f"Spin bowled {s['1-10']:.0f}% of Powerplay overs, {s['11-40']:.0f}% of overs 11-40 and {s['41-50']:.0f}% of the last ten. "
               "The captain's template is pace at both ends of the innings and spin through the middle." if s["11-40"] > max(s["1-10"], s["41-50"]) else
               f"Spin bowled {s['1-10']:.0f}% of Powerplay overs, {s['11-40']:.0f}% of overs 11-40 and {s['41-50']:.0f}% of the last ten.")
        return fig, txt
    block("2. When each type bowls", c2)

with r:
    def c3():
        t = O[O.over_in_spell <= 6].groupby(["group", "over_in_spell"]).agg(n=("runs", "size"), rpo=("runs", "mean"), wk=("wk", "mean")).reset_index()
        t = t[t.n >= 15]
        fig = make_subplots(rows=1, cols=2, subplot_titles=["Runs per over", "Wickets per over"])
        for grp in ["Pace", "Spin"]:
            s = t[t.group == grp]
            fig.add_trace(go.Scatter(x=s.over_in_spell, y=s.rpo, mode="lines+markers", name=grp, line=dict(color=GROUP_COLORS[grp]),
                                     hovertext=s.n.astype(str) + " overs"), row=1, col=1)
            fig.add_trace(go.Scatter(x=s.over_in_spell, y=s.wk, mode="lines+markers", name=grp, line=dict(color=GROUP_COLORS[grp]),
                                     showlegend=False, hovertext=s.n.astype(str) + " overs"), row=1, col=2)
        fig.update_xaxes(title_text="Over of the spell (1 = first)", dtick=1)
        fig.update_layout(title="Spell fatigue or settling in? Results by over of the spell")
        p = t[t.group == "Pace"].set_index("over_in_spell")
        s_ = t[t.group == "Spin"].set_index("over_in_spell")
        txt = (f"Pace: {p.rpo.iloc[0]:.2f} runs in the first over of a spell vs {p.rpo.iloc[-1]:.2f} by over {int(p.index[-1])}. "
               f"Spin: wickets per over fall from {s_.wk.iloc[0]:.2f} to {s_.wk.iloc[-1]:.2f}. "
               "Caution: captains pull bowlers who are going badly, so later overs of a spell come from bowlers who survived.")
        return fig, txt
    block("3. Do bowlers tire or settle?", c3)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c4():
        model = fit_model(D["balls_all"])
        R = compute(B, model)["players"].set_index("name")
        full = I[I.balls >= 294][["match_id", "innings"]]
        f = O.merge(full, on=["match_id", "innings"])
        t = f.groupby(["match_id", "innings", "bowler"]).size().reset_index(name="overs").groupby("bowler").agg(
            avg=("overs", "mean"), inns=("overs", "size")).reset_index()
        t = t[t.inns >= 3].copy()
        t["impact_over"] = t.bowler.map(R.bowl_impact) / (t.bowler.map(R.bowl_balls) / 6)
        t["team"] = t.bowler.map(dict(zip(O.bowler, O.team)))
        fig = px.scatter(t, x="avg", y="impact_over", size="inns", color="team", color_discrete_map=TEAM_COLORS, hover_name="bowler",
                         labels={"avg": "Average overs bowled in a full 50-over innings", "impact_over": "Bowling impact per over (runs)"},
                         title="Quota check: are the best bowlers used up to their 10 overs?")
        fig.add_vline(x=10, line_dash="dash", annotation_text="10-over quota")
        fig.add_hline(y=0, line_dash="dot")
        capped = t[(t.impact_over > 0.5) & (t.avg < 9)].sort_values("impact_over", ascending=False)
        txt = ("Effective bowlers bowled short of quota: " + "; ".join(f"{r.bowler} ({r.avg:.1f} overs, {r.impact_over:+.1f} runs/over)" for r in capped.head(4).itertuples()) + "."
               if len(capped) else "No clearly effective bowler was held well short of his quota (min 3 full innings).")
        return fig, txt + " Impact per over comes from the Player Impact Rating page."
    block("4. Overs left on the table", c4, height=430)

with r:
    def c5():
        e = elig.copy()
        e["Runs in his over"] = pd.cut(e.runs, [-1, 3, 6, 9, 100], labels=["0-3", "4-6", "7-9", "10+"])
        e["After a wicket?"] = np.where(e.wk > 0, "Wicket in the over", "No wicket")
        t = e.groupby(["Runs in his over", "After a wicket?"], observed=True).agg(n=("pulled", "size"), pulled=("pulled", "mean")).reset_index()
        t["pulled"] *= 100
        fig = px.bar(t, x="Runs in his over", y="pulled", color="After a wicket?", barmode="group", hover_data=["n"],
                     text=t.pulled.round(0).astype(int).astype(str) + "%",
                     color_discrete_map={"Wicket in the over": "#2f9e44", "No wicket": "#adb5bd"},
                     labels={"pulled": "% of spells ended after this over"}, title="The captain's trigger: when is a bowler taken off?")
        txt = (f"After a 10+ run over the bowler is pulled {pull_hi:.0f}% of the time; after 0-3 runs, {pull_lo:.0f}%. "
               f"A wicket cuts the pull rate from {nowk_pull:.0f}% to {wk_pull:.0f}%. Only overs where the bowler had quota left and the innings continued are counted ({len(e):,} overs).")
        return fig, txt
    block("5. What gets a bowler pulled?", c5, height=430)

# ------------------------------------------------------------------ row 4
l, r = st.columns(2)
with l:
    def c6():
        d = O[O.over >= 46].groupby("bowler").agg(overs=("runs", "size"), runs=("runs", "sum"), wk=("wk", "sum"), group=("group", "first")).reset_index()
        d["econ"] = d.runs / d.overs
        top = d.sort_values("overs", ascending=False).head(12).sort_values("overs")
        fig = px.bar(top, x="overs", y="bowler", orientation="h", color="econ", color_continuous_scale="RdYlGn_r", text=top.wk.astype(int).astype(str) + " wkts",
                     labels={"overs": "Overs bowled in overs 46-50", "bowler": "", "econ": "Runs/over"}, title="Who closes the innings (overs 46-50)")
        b = top.iloc[-1]
        cheap = d[d.overs >= 4].sort_values("econ").iloc[0] if (d.overs >= 4).any() else None
        txt = (f"{b.bowler} bowled the most final-five overs ({int(b.overs)}, {b.econ:.1f} a over). "
               + (f"Best finisher with 4+ such overs: {cheap.bowler} ({cheap.econ:.1f} a over)." if cheap is not None else ""))
        return fig, txt
    block("6. The death-over specialists", c6, height=430)

with r:
    def c7():
        d = O[O.group == "Spin"].groupby(["match_id", "innings", "team", "label", "bowl_won"]).over.min().reset_index(name="first_spin")
        d["Result for the bowling side"] = np.where(d.bowl_won, "Won", "Lost")
        d["tm"] = d.team.map(short)
        fig = px.strip(d, x="tm", y="first_spin", color="Result for the bowling side", hover_name="label",
                       color_discrete_map={"Won": "#2f9e44", "Lost": "#e03131"}, labels={"tm": "Bowling team", "first_spin": "Over when the first spinner came on"},
                       title="When does each captain bring on spin?")
        w = d[d.bowl_won].first_spin.median()
        lo = d[~d.bowl_won].first_spin.median()
        txt = (f"Bowling sides that won introduced spin at a median over {w:.0f}; those that lost, over {lo:.0f}. "
               f"Team medians range from over {d.groupby('tm').first_spin.median().min():.0f} to {d.groupby('tm').first_spin.median().max():.0f}. "
               "A pattern here is a hint only: 30 innings cannot prove cause and effect.")
        return fig, txt
    block("7. First spin: the timing decision", c7, height=430)

def c8():
    d = O.groupby(["match_id", "innings", "team", "label", "bowl_won"]).agg(bowlers=("bowler", "nunique"), runs=("runs", "sum"), balls=("balls", "sum")).reset_index()
    d = d[d.balls >= 240].copy()
    d["rr"] = d.runs / d.balls * 6
    d["Result for the bowling side"] = np.where(d.bowl_won, "Won", "Lost")
    fig = px.scatter(d, x="bowlers", y="rr", color="Result for the bowling side", hover_name="label", size_max=14,
                     color_discrete_map={"Won": "#2f9e44", "Lost": "#e03131"},
                     labels={"bowlers": "Different bowlers used", "rr": "Runs per over conceded"}, title="Attack size: how many bowlers did the captain use?")
    fig.update_traces(marker=dict(size=12))
    g = d.assign(grp=pd.cut(d.bowlers, [0, 5, 6, 20], labels=["5 or fewer", "6", "7+"])).groupby("grp", observed=True).agg(n=("rr", "size"), rr=("rr", "mean"))
    txt = ("Average runs per over conceded: " + "; ".join(f"{k} bowlers {v.rr:.2f} (n={int(v.n)})" for k, v in g.iterrows()) +
           ". These are counts of a few innings each and show association only, not that using more bowlers causes better economy. Innings of 40+ overs only.")
    return fig, txt


block("8. Attack size vs economy", c8, height=430)

with st.expander("Spell table (every spell in the selected stages)"):
    t = sp.assign(spell=lambda x: x.spell_len)[["label", "bowler", "group", "team", "over", "spell_len"]].rename(
        columns={"label": "Match", "bowler": "Bowler", "group": "Type", "team": "Team", "over": "Spell ended in over", "spell_len": "Overs in spell"})
    st.dataframe(t.sort_values(["Match", "Spell ended in over"]), hide_index=True)
