import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, table, short, GROUP_COLORS, PHASE_COLORS, TEAM_COLORS
from utils.data import ZONE_ORDER

D = page_setup("Scouting Report", "🔎", "One screen per player or team: wagon wheel, pace/spin split, phase strengths and top duels")
B, Wg, P, PW, BT, BW, M = D["balls"], D["wagon"], D["bat_tot"], D["bowl_tot"], D["batting"], D["bowling"], D["matches"]
Wg = Wg.copy()
Wg["xm"] = np.where(Wg.bat_type == "L", -Wg.x, Wg.x)
Wg["zone"] = pd.Categorical(Wg.zone, ZONE_ORDER, ordered=True)

MIN = 30          # balls needed in a split before a scouting note is written
F = B[B.ball_faced == 1]
T_SR = F.batter_runs.mean() * 100
T_DOT = F.bat_dot.mean() * 100


# ============================================================ shared chart builders
def wagon_fig(w, title):
    fig = go.Figure()
    th = np.linspace(0, 2 * np.pi, 100)
    fig.add_trace(go.Scatter(x=np.cos(th), y=np.sin(th), mode="lines", line=dict(color="#868e96", dash="dot"), hoverinfo="skip", showlegend=False))
    cols = {1: "#adb5bd", 2: "#74c0fc", 3: "#51cf66", 4: "#f0a500", 6: "#e03131"}
    for rn, c in cols.items():
        s = w[w.runs == rn]
        if len(s):
            fig.add_trace(go.Scatter(x=s.xm, y=s.y, mode="markers", name=f"{rn} run{'s' if rn > 1 else ''}",
                                     marker=dict(size=7 if rn < 4 else 10, color=c, opacity=0.85, line=dict(width=0.5, color="#333")),
                                     hovertext=s.batter + " v " + s.bowler, hoverinfo="text"))
    fig.update_xaxes(range=[-1.5, 1.5], visible=False, scaleanchor="y", scaleratio=1)
    fig.update_yaxes(range=[-1.5, 1.6], visible=False)
    fig.add_annotation(x=-1.3, y=0, text="OFF", showarrow=False, font=dict(size=12, color="#868e96"))
    fig.add_annotation(x=1.3, y=0, text="LEG", showarrow=False, font=dict(size=12, color="#868e96"))
    fig.update_layout(title=f"{title}: wagon wheel ({len(w)} directed shots)")
    z = w.groupby("zone", observed=True).runs.sum().sort_values(ascending=False)
    off = w[w.side == "Off"].runs.sum() / max(w.runs.sum(), 1) * 100
    txt = (f"{int(w.runs.sum())} runs from {len(w)} directed shots. Best zone {z.index[0]} ({z.iloc[0] / z.sum() * 100:.0f}% of runs); "
           f"{off:.0f}% of runs off side, {100 - off:.0f}% leg side. Left-handers are mirrored so off is on the left.")
    return fig, txt


def zone_fig(w, title):
    t = w.groupby("zone", observed=True).agg(runs=("runs", "sum"), shots=("runs", "size")).reindex(ZONE_ORDER).fillna(0).reset_index()
    t["share"] = t.runs / max(t.runs.sum(), 1) * 100
    fig = px.bar_polar(t, r="share", theta="zone", color="share", color_continuous_scale="YlOrRd", category_orders={"zone": ZONE_ORDER},
                       title=f"{title}: share of runs by zone (%)")
    fig.update_layout(coloraxis_showscale=False)
    b, wk = t.sort_values("share").iloc[-1], t.sort_values("share").iloc[0]
    txt = (f"{b.zone} supplies {b.share:.0f}% of the runs; {wk.zone} only {wk.share:.0f}%. "
           f"The top two zones together give {t.share.nlargest(2).sum():.0f}% of the runs, so the scoring map is "
           f"{'concentrated (a field can be set for it)' if t.share.nlargest(2).sum() >= 50 else 'spread fairly widely'}.")
    return fig, txt


def pace_spin_fig(bb, wcol, title):
    d = bb.dropna(subset=["bowler_group"])
    t = d.groupby("bowler_group").agg(balls=("batter_runs", "size"), runs=("batter_runs", "sum"), dots=("bat_dot", "sum"),
                                      bd=("boundary", "sum"), wk=(wcol, "sum")).reset_index()
    t["Strike rate"] = t.runs / t.balls * 100
    t["Dot %"] = t.dots / t.balls * 100
    t["Boundary %"] = t.bd / t.balls * 100
    t["Dismissals per 100 balls"] = t.wk / t.balls * 100
    long = t.melt(id_vars=["bowler_group", "balls"], value_vars=["Strike rate", "Dot %", "Boundary %", "Dismissals per 100 balls"], var_name="Metric", value_name="Value")
    fig = px.bar(long, x="bowler_group", y="Value", color="bowler_group", facet_col="Metric", color_discrete_map=GROUP_COLORS,
                 hover_data=["balls"], labels={"bowler_group": ""}, title=f"{title}: against pace and spin")
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.update_layout(showlegend=False)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    p = t.set_index("bowler_group")
    if {"Pace", "Spin"} <= set(p.index):
        txt = (f"Strike rate {p.loc['Pace', 'Strike rate']:.0f} vs pace ({int(p.loc['Pace', 'balls'])} balls) and {p.loc['Spin', 'Strike rate']:.0f} vs spin "
               f"({int(p.loc['Spin', 'balls'])} balls); dismissals per 100 balls {p.loc['Pace', 'Dismissals per 100 balls']:.1f} vs {p.loc['Spin', 'Dismissals per 100 balls']:.1f}.")
    else:
        txt = "Only one bowler type faced in the selected matches."
    return fig, txt


def phase_fig(bb, wcol, title):
    t = bb.groupby("phase", observed=True).agg(balls=("batter_runs", "size"), runs=("batter_runs", "sum"), wk=(wcol, "sum")).reset_index()
    t["sr"] = t.runs / t.balls * 100
    t["wk100"] = t.wk / t.balls * 100
    tour = F.groupby("phase", observed=True).batter_runs.mean() * 100
    t["tour"] = t.phase.astype(str).map({str(k): v for k, v in tour.items()})
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t.phase.astype(str), y=t.sr, name="Strike rate", marker_color=[PHASE_COLORS[p] for p in t.phase.astype(str)],
                         text=t.apply(lambda x: f"{x.sr:.0f} ({int(x.balls)} balls)", axis=1), textposition="outside"))
    fig.add_trace(go.Scatter(x=t.phase.astype(str), y=t.tour, name="Tournament average", mode="markers",
                             marker=dict(symbol="line-ew", size=40, line=dict(width=3, color="#212529"))))
    fig.update_layout(title=f"{title}: strike rate by phase vs tournament average", yaxis_title="Strike rate")
    t["gap"] = t.sr - t.tour
    ok = t[t.balls >= MIN]
    if len(ok):
        b, w_ = ok.sort_values("gap").iloc[-1], ok.sort_values("gap").iloc[0]
        txt = (f"{'Best phase relative to the field' if b.gap > 0 else 'Least behind the field'}: {b.phase} ({b.gap:+.0f} SR vs tournament). "
               f"Weakest: {w_.phase} ({w_.gap:+.0f}). Phases with fewer than 30 balls are shown but not ranked.")
    else:
        txt = "Too few balls in any phase to rank them."
    return fig, txt


def duel_fig(bb, wcol, title, who="Bowlers faced most"):
    t = bb.groupby("bowler").agg(balls=("batter_runs", "size"), runs=("batter_runs", "sum"), wk=(wcol, "sum")).reset_index()
    t = t[t.balls >= 6]
    t["sr"] = t.runs / t.balls * 100
    top = t.sort_values("balls", ascending=False).head(8).sort_values("balls")
    fig = px.bar(top, x="balls", y="bowler", orientation="h", color="sr", color_continuous_scale="RdYlGn", range_color=[40, 140],
                 text=top.apply(lambda x: f"{int(x.runs)} off {int(x.balls)}" + (f", out x{int(x.wk)}" if x.wk else ""), axis=1),
                 labels={"balls": "Balls faced", "bowler": "", "sr": "Strike rate"}, title=f"{title}: {who.lower()} (colour = strike rate)")
    ok = t[t.balls >= 12]
    hurt = ok.sort_values(["wk", "sr"], ascending=[False, True]).iloc[0] if len(ok) else None
    dom = ok.sort_values("sr").iloc[-1] if len(ok) else None
    txt = ("Toughest opponent (12+ balls): " + f"{hurt.bowler} (SR {hurt.sr:.0f}, out x{int(hurt.wk)}); best matchup: {dom.bowler} (SR {dom.sr:.0f}). "
           if hurt is not None else "No bowler has 12+ balls against this selection. ") + "Short duels are noisy, so read single names as hints."
    return fig, txt


def strip_html(s):
    return re.sub(r"<[^>]+>", "", s)


def notes_download(name, notes):
    md = f"# Scouting report: {name}\n\n" + "\n".join(f"- {strip_html(n)}" for n in notes) + "\n"
    try:
        st.download_button("Download these notes (.md)", md, file_name=f"scouting_{re.sub(r'[^A-Za-z0-9]+', '_', name)}.md")
    except Exception:           # noqa: BLE001
        pass


# ================================================================ choose subject
mode = st.radio("Report for", ["Player", "Team"], horizontal=True)

if mode == "Player":
    names = sorted(set(P.name) | set(PW.name))
    team_of = {**dict(zip(P.name, P.team)), **dict(zip(PW.name, PW.team))}
    order = sorted(names, key=lambda n: -(P[P.name == n].runs.sum() + 20 * PW[PW.name == n].wkts.sum()))
    sel = st.selectbox("Choose a player", order, format_func=lambda n: f"{n} ({short(team_of[n])})")
    team = team_of[sel]
    bb = F[F.batter == sel]
    bw_balls = B[B.bowler == sel]
    hand = P[P.name == sel].hand.iloc[0] if (P.name == sel).any() else None
    role = (P[P.name == sel].role.iloc[0] if (P.name == sel).any() else None)
    st.markdown(f"### {sel}  |  {team}" + (f"  |  {'Left' if hand == 'L' else 'Right'}-hand bat" if hand in ("L", "R") else "") + (f"  |  {role}" if role else ""))

    notes = []
    has_bat = len(bb) >= 12           # a handful of balls is not enough to scout a batter
    has_bowl = (bw_balls.legal_ball == 1).sum() >= 1

    # ---------------- build the scouting notes first
    if has_bat:
        r = P[P.name == sel].iloc[0]
        notes.append(f"<b>Batting:</b> {int(r.runs)} runs in {int(r.inns)} innings, SR {r.sr:.0f} (tournament {T_SR:.0f}), "
                     f"{r.dot_pct:.0f}% dots (tournament {T_DOT:.0f}%), {r.bdry_share:.0f}% of runs in boundaries.")
        ps = bb.dropna(subset=["bowler_group"]).groupby("bowler_group").agg(n=("batter_runs", "size"), r=("batter_runs", "sum"), wk=("bowler_wicket", "sum"))
        if {"Pace", "Spin"} <= set(ps.index) and ps.n.min() >= MIN:
            srp, srs = ps.loc["Pace", "r"] / ps.loc["Pace", "n"] * 100, ps.loc["Spin", "r"] / ps.loc["Spin", "n"] * 100
            weak = "spin" if srs < srp else "pace"
            notes.append(f"<b>Pace vs spin:</b> SR {srp:.0f} vs pace, {srs:.0f} vs spin; more restricted by {weak} "
                         f"(out {int(ps.loc['Pace', 'wk'])}x to pace in {int(ps.loc['Pace', 'n'])} balls, {int(ps.loc['Spin', 'wk'])}x to spin in {int(ps.loc['Spin', 'n'])}).")
        ph = bb.groupby("phase", observed=True).agg(n=("batter_runs", "size"), r=("batter_runs", "sum"))
        ph = ph[ph.n >= MIN]
        if len(ph) >= 2:
            sr_ph = (ph.r / ph.n * 100).sort_values()
            notes.append(f"<b>Phases:</b> fastest in the {sr_ph.index[-1]} (SR {sr_ph.iloc[-1]:.0f}), slowest in the {sr_ph.index[0]} (SR {sr_ph.iloc[0]:.0f}).")
        wz = Wg[Wg.batter == sel]
        if len(wz) >= MIN:
            zr = wz.groupby("zone", observed=True).runs.sum().sort_values(ascending=False)
            notes.append(f"<b>Scoring zone:</b> {zr.index[0]} gives {zr.iloc[0] / zr.sum() * 100:.0f}% of his directed runs, then {zr.index[1]} ({zr.iloc[1] / zr.sum() * 100:.0f}%).")
        outs = BT[(BT.name == sel) & BT.out]
        if len(outs) >= 3:
            k = outs.kind.value_counts()
            notes.append(f"<b>Dismissals:</b> {k.iloc[0]} of {len(outs)} were {k.index[0].lower()}"
                         + (f"; most often dismissed by {outs.bowler_out.value_counts().index[0]} ({outs.bowler_out.value_counts().iloc[0]}x)." if outs.bowler_out.notna().any() else "."))
    if has_bowl:
        r = PW[PW.name == sel].iloc[0]
        notes.append(f"<b>Bowling ({r.group}):</b> {int(r.wkts)} wickets, economy {r.econ:.2f}, {r.dot_pct:.0f}% dots, {r.bdry_pct:.1f}% boundaries conceded.")
        bph = bw_balls[bw_balls.legal_ball == 1].groupby("phase", observed=True).agg(n=("legal_ball", "size"), r=("bowler_runs", "sum"))
        bph = bph[bph.n >= MIN]
        if len(bph) >= 2:
            ec = (bph.r / bph.n * 6).sort_values()
            notes.append(f"<b>Bowling phases:</b> most economical in the {ec.index[0]} ({ec.iloc[0]:.2f}), most expensive in the {ec.index[-1]} ({ec.iloc[-1]:.2f}).")
        bh = bw_balls[bw_balls.legal_ball == 1].dropna(subset=["hand"]).groupby("hand").agg(n=("legal_ball", "size"), r=("bowler_runs", "sum"), wk=("bowler_wicket", "sum"))
        if {"L", "R"} <= set(bh.index) and bh.n.min() >= MIN:
            notes.append(f"<b>Versus hand:</b> economy {bh.loc['L', 'r'] / bh.loc['L', 'n'] * 6:.2f} to left-handers, {bh.loc['R', 'r'] / bh.loc['R', 'n'] * 6:.2f} to right-handers.")
    _k = []
    if has_bat:
        _r = P[P.name == sel].iloc[0]
        _k += [("🏏", "Runs", int(_r.runs)), ("⚡", "Strike rate", f"{_r.sr:.0f}"), ("💥", "Runs from boundaries", f"{_r.bdry_share:.0f}%")]
    if has_bowl:
        _w = PW[PW.name == sel].iloc[0]
        _k += [("🎯", "Wickets", int(_w.wkts)), ("📉", "Economy", f"{_w.econ:.2f}"), ("⚫", "Dot-ball %", f"{_w.dot_pct:.0f}%")]
    if _k:
        kpi_row(_k)
    takeaways(notes, title=f"Scouting notes: {sel}")
    notes_download(sel, notes)

    # ---------------- batting section
    if has_bat:
        st.markdown("## Batting")
        w_p = Wg[Wg.batter == sel]
        l, r = st.columns([1.1, 0.9])
        with l:
            block("1. Wagon wheel", lambda: wagon_fig(w_p, sel), height=500)
        with r:
            block("2. Scoring zones", lambda: zone_fig(w_p, sel), height=500)
        l, r = st.columns(2)
        with l:
            block("3. Pace vs spin split", lambda: pace_spin_fig(bb, "bowler_wicket", sel), height=400)
        with r:
            block("4. Phase strengths", lambda: phase_fig(bb, "bowler_wicket", sel), height=400)
        l, r = st.columns(2)
        with l:
            block("5. Top duels: bowlers faced most", lambda: duel_fig(bb, "bowler_wicket", sel), height=420)

        with r:
            def c6():
                d = BT[BT.name == sel].sort_values("match_id").copy()
                d["Status"] = np.where(d.out, "Out", "Not out")
                fig = px.bar(d, x="label", y="runs", color="Status", color_discrete_map={"Out": "#e03131", "Not out": "#1b8a3c"},
                             text=d.apply(lambda x: f"{int(x.runs)} ({int(x.balls)})", axis=1), hover_data=["sr"],
                             labels={"label": "", "runs": "Runs"}, title=f"{sel}: innings by innings (runs and balls)")
                best = d.sort_values("runs").iloc[-1]
                txt = f"Best innings: {int(best.runs)} off {int(best.balls)} in {best.label}. {int((~d.out).sum())} not-out innings out of {len(d)}."
                return fig, txt
            block("6. Innings log", c6, height=420)

        def c7():
            o = BT[(BT.name == sel) & BT.out]
            t = o.groupby("kind").size().reset_index(name="n")
            fig = px.pie(t, names="kind", values="n", hole=0.5, color_discrete_sequence=px.colors.qualitative.Set2, title=f"{sel}: how he gets out")
            txt = f"{len(o)} dismissals: " + ", ".join(f"{r.kind} {r.n}" for r in t.sort_values("n", ascending=False).itertuples()) + "."
            return fig, txt
        if ((BT.name == sel) & BT.out).any():
            block("7. How he gets out", c7, height=380)
        else:
            st.info("7. He was not dismissed in the selected matches, so there is no dismissal pattern to show.")
    else:
        st.info(f"{sel} faced only {len(bb)} ball(s) in the selected stages, too few for a batting report.")

    # ---------------- bowling section
    if has_bowl:
        st.markdown("## Bowling")
        bl = bw_balls[bw_balls.legal_ball == 1]

        l, r = st.columns(2)
        with l:
            def d1():
                d = bw_balls.dropna(subset=["x_pitch", "y_pitch"]).copy()
                d["Outcome"] = np.select([d.bowler_wicket == 1, d.boundary == 1, d.is_dot == 1], ["Wicket", "Boundary", "Dot"], default="Runs (1-3)")
                cols = {"Wicket": "#e03131", "Boundary": "#f0a500", "Dot": "#74c0fc", "Runs (1-3)": "#51cf66"}
                fig = px.scatter(d, x="x_pitch", y="y_pitch", color="Outcome", color_discrete_map=cols, hover_name="batter",
                                 labels={"x_pitch": "Pitch x (raw)", "y_pitch": "Pitch y (raw)"}, title=f"{sel}: where the ball landed ({len(d)} tracked balls)")
                wk, bd = d[d.Outcome == "Wicket"], d[d.Outcome == "Boundary"]
                txt = (f"Wicket balls landed at average y {wk.y_pitch.mean():.0f}, boundary balls at {bd.y_pitch.mean():.0f} (all balls {d.y_pitch.mean():.0f}); "
                       "raw feed units, relative comparison only." if len(wk) and len(bd) else f"{len(d)} tracked balls; too few wickets or boundaries to compare landing spots.")
                return fig, txt
            block("8. Landing map", d1, height=420)

        with r:
            def d2():
                t = bl.groupby("phase", observed=True).agg(n=("legal_ball", "size"), r=("bowler_runs", "sum"), wk=("bowler_wicket", "sum"), dots=("is_dot", "sum")).reset_index()
                t["econ"] = t.r / t.n * 6
                tour = B[B.legal_ball == 1].groupby("phase", observed=True).apply(lambda g: g.bowler_runs.sum() / len(g) * 6, include_groups=False)
                t["tour"] = t.phase.astype(str).map({str(k): v for k, v in tour.items()})
                fig = go.Figure()
                fig.add_trace(go.Bar(x=t.phase.astype(str), y=t.econ, marker_color=[PHASE_COLORS[p] for p in t.phase.astype(str)],
                                     text=t.apply(lambda x: f"{x.econ:.2f} ({int(x.wk)} wkts, {int(x.n)} balls)", axis=1), textposition="outside", name="Economy"))
                fig.add_trace(go.Scatter(x=t.phase.astype(str), y=t.tour, mode="markers", name="Tournament average",
                                         marker=dict(symbol="line-ew", size=40, line=dict(width=3, color="#212529"))))
                fig.update_layout(title=f"{sel}: economy by phase vs tournament", yaxis_title="Runs per over")
                ok = t[t.n >= MIN]
                txt = (f"Best phase vs the field: {ok.assign(g=ok.econ - ok.tour).sort_values('g').iloc[0].phase} "
                       f"({ok.assign(g=ok.econ - ok.tour).sort_values('g').iloc[0].g:+.2f} runs/over)." if len(ok) else "Too few balls in a phase to rank them.")
                return fig, txt
            block("9. Phase economy", d2, height=420)

        l, r = st.columns(2)
        with l:
            def d3():
                t = bl.groupby("batter").agg(n=("legal_ball", "size"), r=("bowler_runs", "sum"), wk=("bowler_wicket", "sum")).reset_index()
                t = t[t.n >= 6].copy()
                t["sr"] = t.r / t.n * 100
                top = t.sort_values(["wk", "n"], ascending=[False, False]).head(8).sort_values("wk")
                fig = px.bar(top, x="n", y="batter", orientation="h", color="sr", color_continuous_scale="RdYlGn_r", range_color=[40, 140],
                             text=top.apply(lambda x: f"{int(x.r)} off {int(x.n)}" + (f", out x{int(x.wk)}" if x.wk else ""), axis=1),
                             labels={"n": "Balls bowled to him", "batter": "", "sr": "Batter SR"}, title=f"{sel}: top duels (batters bowled at most; colour = batter's SR)")
                ok = t[t.n >= 12]
                v = ok.sort_values(["wk", "sr"], ascending=[False, True]).iloc[0] if len(ok) else None
                txt = (f"Best result: {v.batter} (out x{int(v.wk)}, SR {v.sr:.0f}). Hardest to bowl at: {ok.sort_values('sr').iloc[-1].batter} (SR {ok.sort_values('sr').iloc[-1].sr:.0f})."
                       if v is not None else "No batter faced 12+ balls from him.")
                return fig, txt
            block("10. Top duels as a bowler", d3, height=420)

        with r:
            def d4():
                o = BT[(BT.bowler_out == sel) & BT.out & (BT.kind != "Run out")].copy()
                o["slot"] = pd.cut(o.batting_pos, [0, 4, 7, 11], labels=["Top 4", "Middle 5-7", "Tail 8-11"])
                t = o.groupby(["kind", "slot"], observed=True).size().reset_index(name="n")
                fig = px.bar(t, x="kind", y="n", color="slot", barmode="stack", labels={"kind": "", "n": "Wickets"},
                             color_discrete_map={"Top 4": "#e03131", "Middle 5-7": "#f0a500", "Tail 8-11": "#adb5bd"},
                             title=f"{sel}: his wickets by type and batter slot")
                txt = f"{len(o)} wickets; {int((o.slot == 'Top 4').sum())} were top-4 batters and {int((o.slot == 'Tail 8-11').sum())} tail-enders."
                return fig, txt
            block("11. Wicket types and quality", d4, height=420)

        def d5():
            d = BW[BW.name == sel].sort_values("match_id").copy()
            d["econ"] = d.runs / (d.legal_balls / 6).replace(0, np.nan)
            d["fig"] = d.wickets.astype(int).astype(str) + "/" + d.runs.astype(str) + " (" + d.overs.astype(str) + ")"
            fig = px.bar(d, x="label", y="econ", text="fig", color_discrete_sequence=["#1f6fd1"], labels={"label": "", "econ": "Economy"},
                         title=f"{sel}: spell by spell (label = wickets/runs and overs)")
            worst = d.sort_values("econ").iloc[-1]
            txt = f"Most expensive spell: {worst.fig} in {worst.label} ({worst.econ:.1f} an over). {int((d.wickets > 0).sum())} of {len(d)} spells took a wicket."
            return fig, txt
        block("12. Spell log", d5, height=380)

# ================================================================ TEAM REPORT
else:
    teams = sorted(B.team.unique())
    team = st.selectbox("Choose a team", teams)
    tb = F[F.team == team]                    # balls this team's batters faced
    tbow = B[(B.opp == team)]                 # balls this team bowled (opposition batting)
    tw = Wg[Wg.team == team]
    I = D["innings"]
    mt = M[(M.team1 == team) | (M.team2 == team)]
    won = int((mt.winner == team).sum())
    st.markdown(f"### {team}  |  played {len(mt)}, won {won}")

    # ------------ notes
    notes = []
    inn_t = I[I.team == team]
    inn_o = I[I.opp == team]
    notes.append(f"<b>Record:</b> won {won} of {len(mt)}; scored {inn_t.runs.sum() / inn_t.balls.sum() * 6:.2f} an over and conceded "
                 f"{inn_o.runs.sum() / inn_o.balls.sum() * 6:.2f} (tournament {I.runs.sum() / I.balls.sum() * 6:.2f}).")
    ps = tb.dropna(subset=["bowler_group"]).groupby("bowler_group").agg(n=("batter_runs", "size"), r=("batter_runs", "sum"), wk=("is_wicket", "sum"))
    if {"Pace", "Spin"} <= set(ps.index):
        tp = F.dropna(subset=["bowler_group"]).groupby("bowler_group").batter_runs.mean() * 100
        notes.append(f"<b>Pace vs spin:</b> SR {ps.loc['Pace', 'r'] / ps.loc['Pace', 'n'] * 100:.0f} vs pace (tournament {tp['Pace']:.0f}), "
                     f"{ps.loc['Spin', 'r'] / ps.loc['Spin', 'n'] * 100:.0f} vs spin (tournament {tp['Spin']:.0f}); "
                     f"they lost a wicket every {ps.loc['Pace', 'n'] / max(ps.loc['Pace', 'wk'], 1):.0f} balls to pace and every {ps.loc['Spin', 'n'] / max(ps.loc['Spin', 'wk'], 1):.0f} to spin.")
    L_ = B[B.legal_ball == 1]
    ph_s = L_[L_.team == team].groupby("phase", observed=True).apply(lambda g: g.total_runs.sum() / len(g) * 6, include_groups=False)
    ph_c = L_[L_.opp == team].groupby("phase", observed=True).apply(lambda g: g.total_runs.sum() / len(g) * 6, include_groups=False)
    ph_t = L_.groupby("phase", observed=True).apply(lambda g: g.total_runs.sum() / len(g) * 6, include_groups=False)
    gain = (ph_s - ph_t).dropna().sort_values()
    save = (ph_t - ph_c).dropna().sort_values()
    if len(gain) >= 2:
        notes.append(f"<b>Batting phases:</b> " + (f"best against the field in the {gain.index[-1]} ({gain.iloc[-1]:+.2f} runs/over)" if gain.iloc[-1] > 0
                     else f"no phase beat the field; closest was the {gain.index[-1]} ({gain.iloc[-1]:+.2f} runs/over)") +
                     f", weakest in the {gain.index[0]} ({gain.iloc[0]:+.2f}).")
    if len(save) >= 2:
        notes.append(f"<b>Bowling phases:</b> " + (f"best against the field in the {save.index[-1]} ({save.iloc[-1]:+.2f} runs/over saved)" if save.iloc[-1] > 0
                     else f"no phase beat the field; closest was the {save.index[-1]} ({save.iloc[-1]:+.2f} runs/over)") +
                     f", weakest in the {save.index[0]} ({save.iloc[0]:+.2f}).")
    pt = P[P.team == team].sort_values("runs", ascending=False)
    if len(pt) >= 3:
        notes.append(f"<b>Dependency:</b> top 3 run-scorers ({', '.join(pt['name'].head(3))}) made {pt.runs.head(3).sum() / pt.runs.sum() * 100:.0f}% of the team's runs.")
    if len(tw) >= MIN:
        zr = tw.groupby("zone", observed=True).runs.sum().sort_values(ascending=False)
        notes.append(f"<b>Scoring zone:</b> {zr.index[0]} ({zr.iloc[0] / zr.sum() * 100:.0f}% of directed runs), then {zr.index[1]} ({zr.iloc[1] / zr.sum() * 100:.0f}%).")
    _top = P[P.team == team].sort_values("runs", ascending=False)
    kpi_row([("🏏", "Matches played", len(mt)), ("🏆", "Won", won),
             ("⚡", "Runs per over scored", f"{inn_t.runs.sum() / inn_t.balls.sum() * 6:.2f}"),
             ("🛡️", "Runs per over conceded", f"{inn_o.runs.sum() / inn_o.balls.sum() * 6:.2f}"),
             ("🎯", "Wickets taken", int(PW[PW.team == team].wkts.sum())),
             ("⭐", "Top scorer", f"{_top.iloc[0]['name']} ({int(_top.iloc[0].runs)})" if len(_top) else "n/a")])
    takeaways(notes, title=f"Scouting notes: {team}")
    notes_download(team, notes)

    st.markdown("## Batting")
    l, r = st.columns([1.1, 0.9])
    with l:
        block("1. Wagon wheel", lambda: wagon_fig(tw, short(team)), height=500)
    with r:
        block("2. Scoring zones", lambda: zone_fig(tw, short(team)), height=500)
    l, r = st.columns(2)
    with l:
        block("3. Pace vs spin split (batting)", lambda: pace_spin_fig(tb, "is_wicket", short(team)), height=400)
    with r:
        block("4. Batting phase strengths", lambda: phase_fig(tb, "is_wicket", short(team)), height=400)

    l, r = st.columns(2)
    with l:
        def t5():
            d = P[P.team == team].sort_values("runs", ascending=False).head(8).sort_values("runs")
            d["share"] = d.runs / P[P.team == team].runs.sum() * 100
            fig = px.bar(d, x="runs", y="name", orientation="h", color="sr", color_continuous_scale="YlOrRd", text=d.share.round(0).astype(int).astype(str) + "%",
                         labels={"runs": "Runs", "name": "", "sr": "SR"}, title=f"{short(team)}: who scores the runs (label = share of team runs, colour = SR)")
            top = d.iloc[-1]
            txt = f"{top['name']} scored {int(top.runs)} runs ({top.share:.0f}% of the team's) at SR {top.sr:.0f}."
            return fig, txt
        block("5. Run contributors", t5, height=420)

    with r:
        block("6. Top duels: opposition bowlers they faced most", lambda: duel_fig(tb, "is_wicket", short(team), who="Bowlers they faced most"), height=420)

    st.markdown("## Bowling and fielding")
    l, r = st.columns(2)
    with l:
        def t7():
            def tab(g):
                return pd.Series({"balls": len(g), "rr": g.total_runs.sum() / max(len(g), 1) * 6})
            a = L_[L_.team == team].groupby("phase", observed=True).apply(tab, include_groups=False).reset_index().assign(Side="Scored")
            c = L_[L_.opp == team].groupby("phase", observed=True).apply(tab, include_groups=False).reset_index().assign(Side="Conceded")
            d = pd.concat([a, c])
            fig = px.bar(d, x="phase", y="rr", color="Side", barmode="group", text=d.rr.round(2), color_discrete_map={"Scored": "#1b8a3c", "Conceded": "#e03131"},
                         labels={"rr": "Runs per over", "phase": ""}, title=f"{short(team)}: runs scored vs conceded by phase")
            net = (a.set_index("phase").rr - c.set_index("phase").rr).dropna().sort_values()
            txt = (f"Net runs per over (scored minus conceded): best in the {net.index[-1]} ({net.iloc[-1]:+.2f}), worst in the {net.index[0]} ({net.iloc[0]:+.2f}). "
                   "A phase is missing if the team never batted or bowled in it.")
            return fig, txt
        block("7. Phase battle: scored vs conceded", t7, height=420)

    with r:
        def t8():
            d = PW[PW.team == team].sort_values("wkts", ascending=False).head(8).sort_values("wkts")
            fig = px.bar(d, x="wkts", y="name", orientation="h", color="group", color_discrete_map=GROUP_COLORS, hover_data=["econ", "balls"],
                         text=d.econ.round(2).astype(str) + " econ", labels={"wkts": "Wickets", "name": ""}, title=f"{short(team)}: wicket-takers (label = economy)")
            tot = PW[PW.team == team]
            pace_w, spin_w = int(tot[tot.group == "Pace"].wkts.sum()), int(tot[tot.group == "Spin"].wkts.sum())
            txt = f"{int(tot.wkts.sum())} wickets: {pace_w} by pace, {spin_w} by spin. Leader: {d.iloc[-1]['name']} ({int(d.iloc[-1].wkts)})."
            return fig, txt
        block("8. Wicket-takers", t8, height=420)

    l, r = st.columns(2)
    with l:
        def t9():
            d = tbow.groupby("batter").agg(n=("legal_ball", "sum"), runs=("batter_runs", "sum"), wk=("bowler_wicket", "sum")).reset_index()
            d = d[d.n >= 12].copy()
            d["sr"] = d.runs / d.n * 100
            top = d.sort_values(["wk", "sr"], ascending=[False, True]).head(8).sort_values("wk")
            fig = px.bar(top, x="wk", y="batter", orientation="h", color="sr", color_continuous_scale="RdYlGn_r", range_color=[40, 140],
                         text=top.apply(lambda x: f"{int(x.runs)} off {int(x.n)}", axis=1), labels={"wk": "Times dismissed by this team's bowlers", "batter": "", "sr": "Batter SR"},
                         title=f"{short(team)}: batters their bowlers handled best (12+ balls)")
            txt = f"Most successful against {top.iloc[-1].batter} (out x{int(top.iloc[-1].wk)}). Hardest to contain: {d.sort_values('sr').iloc[-1].batter} (SR {d.sort_values('sr').iloc[-1].sr:.0f})."
            return fig, txt
        block("9. Duels the bowlers won", t9, height=420)

    with r:
        def t10():
            o = BT[(BT.team == team) & BT.out]
            t = o.groupby("kind").size().reset_index(name="n")
            tour = BT[BT.out].groupby("kind").size()
            t["Team %"] = t.n / t.n.sum() * 100
            t["Tournament %"] = t.kind.map(tour / tour.sum() * 100)
            long = t.melt(id_vars="kind", value_vars=["Team %", "Tournament %"], var_name="Who", value_name="pct")
            fig = px.bar(long, x="kind", y="pct", color="Who", barmode="group", color_discrete_map={"Team %": "#1b8a3c", "Tournament %": "#adb5bd"},
                         labels={"kind": "", "pct": "% of dismissals"}, title=f"{short(team)}: how their batters get out vs tournament")
            t["gap"] = t["Team %"] - t["Tournament %"]
            hi = t.sort_values("gap").iloc[-1]
            txt = f"{int(len(o))} dismissals. Most over-represented vs the field: {hi.kind} ({hi['Team %']:.0f}% vs {hi['Tournament %']:.0f}%)."
            return fig, txt
        block("10. How they get out", t10, height=420)

    with st.expander("Match results"):
        t = mt.sort_values("match_no")[["match_no", "stage", "team1", "team2", "result", "inn1_runs", "inn2_runs", "pom"]].copy()
        t.columns = ["#", "Stage", "Team 1", "Team 2", "Result", "Inn 1", "Inn 2", "Player of the match"]
        table(t)
