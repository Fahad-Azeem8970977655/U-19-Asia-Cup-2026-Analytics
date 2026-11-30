import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.common import kpi_row, page_setup, block, takeaways, table, raw_sheet
from utils.data import SHORT

D = page_setup("Data Quality & Trust", "🛡️", "How well the sources agree, what was corrected, and what is still missing")
st.caption("This page audits the whole workbook, so it ignores the stage filter. 'ACC' = the ACC match-centre feed; 'CB' = Cricbuzz scorecards.")

# ---------------------------------------------------------------- load audit sheets
cb_b = raw_sheet("Crosscheck_Batting")
cb_w = raw_sheet("Crosscheck_Bowling")
cb_t = raw_sheet("Crosscheck_Totals")
wv = raw_sheet("Wagon_Validation").iloc[:, :7]
val = raw_sheet("Validation")
valb = raw_sheet("Validation_Batters")
cw = raw_sheet("Crosscheck_Wagon")
cw = cw[pd.to_numeric(cw.match_id, errors="coerce").notna()]
idm = raw_sheet("Player_ID_Map")
miss = raw_sheet("WagonWheel_Missing_Shots")
clog = raw_sheet("Correction_Log")
am = raw_sheet("ACC_Matches")
am["lbl"] = am.team1.map(lambda t: SHORT.get(t, t)) + " v " + am.team2.map(lambda t: SHORT.get(t, t))
cb2lbl = dict(zip(am.cb_match_id, am.lbl))
acc2lbl = dict(zip(am.match_id, am.lbl))
B = D["balls_all"]

# ---------------------------------------------------------------- checks table
checks = pd.DataFrame([
    ("Batting lines: ACC vs CB (runs, balls, 4s, 6s)", len(cb_b), int((cb_b.status == "OK").sum())),
    ("Bowling lines: ACC vs CB (balls, runs, wkts, wides, no-balls)", len(cb_w), int((cb_w.status == "OK").sum())),
    ("Innings totals: ACC vs CB (runs, wkts, overs)", len(cb_t), int((cb_t.status == "OK").sum())),
    ("Batter runs: scorecard vs wagon wheel", len(wv), int((wv.status == "OK").sum())),
    ("Innings totals: derived vs published", len(val), int(val.runs_match.sum())),
    ("Batter lines: official vs derived", len(valb), int(valb.ok.sum())),
], columns=["Check", "Rows", "OK"])
checks["pct"] = checks.OK / checks.Rows * 100
checks["Not OK"] = checks.Rows - checks.OK

tot_rows, tot_ok = int(checks.Rows.sum()), int(checks.OK.sum())
kpi_row([("🧾", "Rows cross-checked", f"{tot_rows:,}"), ("✅", "Rows in agreement", f"{tot_ok / tot_rows * 100:.1f}%"),
         ("⚠️", "Rows that disagree (all checks)", tot_rows - tot_ok, "Includes the internal derived-vs-published checks that chart 2 does not show"), ("🪪", "Players with identical names", f"{int((idm.status == 'Exact').sum())}/{len(idm)}"),
         ("🧭", "Shots missing direction", len(miss)), ("📍", "Pitch-tracking coverage", f"{B.x_pitch.notna().mean() * 100:.0f}%")])

tk = [f"<b>{tot_ok / tot_rows * 100:.1f}%</b> of {tot_rows:,} cross-checked rows agree exactly between sources.",
      f"ACC's shot counts match the wagon wheel exactly in <b>{int((cw.status == 'OK').sum())} of {int(cw.status.isin(['OK', 'CHECK']).sum())}</b> innings.",
      f"<b>{int((idm.status == 'Exact').sum())}</b> of {len(idm)} players have identical names in both sources; "
      f"{int((idm.status == 'Spelling variant').sum())} differ only in spelling."]
takeaways(tk)

# ------------------------------------------------------------------ row 1
l, r = st.columns(2)
with l:
    def c1():
        d = checks.sort_values("pct")
        fig = px.bar(d, x="pct", y="Check", orientation="h", text=d.apply(lambda x: f"{x.OK}/{x.Rows}", axis=1),
                     color="pct", color_continuous_scale="RdYlGn", range_color=[85, 100], labels={"pct": "% rows in agreement", "Check": ""},
                     title="Agreement between sources, by check")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(range=[80, 101])
        w = d.iloc[0]
        txt = (f"Weakest check: '{w.Check}' at {w.pct:.1f}% ({int(w['Not OK'])} of {int(w.Rows)} rows differ). "
               "The axis starts at 80% so small gaps are visible. Most flagged rows are 1 run or 1 ball apart (see chart 2).")
        return fig, txt
    block("1. Source agreement scorecard", c1, height=400)

with r:
    def c2():
        rows = []
        for _, x in cb_b[cb_b.status != "OK"].iterrows():
            diffs = {"runs": x.runs_diff, "balls": x.balls_diff, "4s": x.fours_diff, "6s": x.sixes_diff}
            k = max(diffs, key=lambda z: abs(diffs[z]))
            rows.append(("Batting", f"{x.acc_player} ({cb2lbl.get(x.match_id, x.match_id)})", k, diffs[k]))
        for _, x in cb_w[cb_w.status != "OK"].iterrows():
            diffs = {"runs": x.runs_diff, "wickets": x.wkts_diff, "wides": x.wides_diff, "balls": x.balls_diff}
            k = max(diffs, key=lambda z: abs(diffs[z]))
            rows.append(("Bowling", f"{x.acc_player} ({cb2lbl.get(x.match_id, x.match_id)})", k, diffs[k]))
        for _, x in cb_t[cb_t.status != "OK"].iterrows():
            rows.append(("Totals", f"{x.batting_team} ({cb2lbl.get(x.match_id, x.match_id)})", "runs", x.runs_diff))
        for _, x in wv[wv.status != "OK"].iterrows():
            rows.append(("Wagon vs scorecard", f"{x.batter} ({cb2lbl.get(x.match_id, x.match_id)})", "runs", x["diff"]))
        d = pd.DataFrame(rows, columns=["Source", "Item", "Field", "Difference"])
        d["absdiff"] = d.Difference.abs()
        d = d.sort_values("absdiff")
        fig = px.bar(d, x="Difference", y="Item", color="Source", orientation="h", hover_data=["Field"],
                     labels={"Difference": "ACC minus other source (runs/balls/wickets)", "Item": ""},
                     title="Every disagreement and how big it is")
        small = (d.absdiff <= 1).mean() * 100
        big = d[d.absdiff > 1]
        internal = int(checks.iloc[4:]["Not OK"].sum())
        txt = (f"{len(d)} disagreements between ACC and Cricbuzz; {small:.0f}% are off by 1 or less (a further {internal} rows fail the workbook's internal derived-vs-published checks, see its Validation sheets). "
               + (f"The only larger ones: " + "; ".join(f"{b.Item} ({b.Difference:+.0f})" for b in big.itertuples()) + "." if len(big) else ""))
        return fig, txt
    block("2. How big are the disagreements?", c2, height=520)

# ------------------------------------------------------------------ row 2
l, r = st.columns(2)
with l:
    def c3():
        parts = []
        for nm, df in [("Batting", cb_b[cb_b.status != "OK"]), ("Bowling", cb_w[cb_w.status != "OK"]),
                       ("Totals", cb_t[cb_t.status != "OK"]), ("Wagon vs scorecard", wv[wv.status != "OK"])]:
            parts.append(pd.DataFrame({"Match": df.match_id.map(cb2lbl), "Source": nm}))
        d = pd.concat(parts).groupby(["Match", "Source"]).size().reset_index(name="n")
        order = d.groupby("Match").n.sum().sort_values().index.tolist()
        fig = px.bar(d, x="n", y="Match", color="Source", orientation="h", category_orders={"Match": order},
                     labels={"n": "Rows that disagree", "Match": ""}, title="Which matches carry the disagreements?")
        t = order[-1]
        n = int(d[d.Match == t].n.sum())
        txt = f"{t} has the most flagged rows ({n}); {len(set(am.lbl) - set(d.Match))} matches have none at all."
        return fig, txt
    block("3. Disagreements by match", c3)

with r:
    def c4():
        d = idm.copy()
        d["status2"] = d.status.replace({"Not in Cricbuzz scorecards (did not bat or bowl)": "Not in CB (did not play)"})
        fig = px.histogram(d, x="min_name_sim", color="status2", nbins=20, barmode="stack",
                           labels={"min_name_sim": "Name similarity between ACC and CB spelling (1 = identical)", "status2": ""},
                           title="Player-name matching between sources")
        diff = d[d.status.str.startswith("Different")]
        txt = (f"{int((d.status == 'Exact').sum())} names are identical, {int((d.status == 'Spelling variant').sum())} are spelling variants and "
               f"{len(diff)} are different forms, matched using name similarity plus runs and wickets (per the workbook's Crosscheck_Summary): " +
               ", ".join(f"{a} / {b}" for a, b in zip(diff.acc_name.head(5), diff.cricbuzz_name.head(5))) + ".")
        return fig, txt
    block("4. Name-matching quality", c4)

# ------------------------------------------------------------------ row 3
l, r = st.columns(2)
with l:
    def c5():
        tot = B.groupby("match_id").agg(n=("x_pitch", "size"), tracked=("x_pitch", lambda s: s.notna().sum())).reset_index()
        tot["pct"] = tot.tracked / tot.n * 100
        tot["Match"] = tot.match_id.map(acc2lbl)
        tot = tot.sort_values("pct")
        fig = px.bar(tot, x="pct", y="Match", orientation="h", text=tot.pct.round(0).astype(int).astype(str) + "%",
                     color="pct", color_continuous_scale="RdYlGn", range_color=[85, 100], labels={"pct": "% deliveries with pitch coordinates", "Match": ""},
                     title="Pitch-map tracking coverage by match")
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(range=[80, 101])
        w = tot.iloc[0]
        txt = (f"Overall {tot.tracked.sum() / tot.n.sum() * 100:.1f}% of deliveries carry landing coordinates. "
               f"Lowest coverage: {w.Match} ({w.pct:.0f}%). Bowler Accuracy and the pitch map use only tracked balls.")
        return fig, txt
    block("5. Pitch-tracking coverage", c5, height=480)

with r:
    def c6():
        m = miss.copy()
        m["Match"] = m.acc_match_id.map(acc2lbl)
        d = m.groupby(["Match", "source_note"]).agg(shots=("runs", "size"), runs=("runs", "sum")).reset_index()
        fig = px.bar(d, x="Match", y="shots", color="source_note", text="runs", labels={"shots": "Scoring shots without a direction", "Match": ""},
                     title="Scoring shots with no wagon-wheel direction (label = runs lost)")
        scoring = int(cw[cw.match_id.astype(str) != "Total"][["acc_ones", "acc_twos", "acc_threes", "acc_fours", "acc_sixes"]].sum().sum())
        txt = (f"{len(m)} scoring shots worth {int(m.runs.sum())} runs have no direction in the feed "
               f"({len(m) / max(scoring, 1) * 100:.1f}% of all {scoring:,} scoring shots). They are kept in totals but left out of direction charts.")
        return fig, txt
    block("6. What the wagon wheel is missing", c6, height=480)

# ------------------------------------------------------------------ row 4 (full width)


def c7():
    d = wv.copy()
    d["Status"] = np.where(d.status == "OK", "Exact", "Differs")
    mx = max(d.scorecard_runs.max(), d.wagon_runs.max())
    fig = px.scatter(d, x="scorecard_runs", y="wagon_runs", color="Status", hover_name="batter",
                     color_discrete_map={"Exact": "#1b8a3c", "Differs": "#e03131"},
                     labels={"scorecard_runs": "Runs on the scorecard", "wagon_runs": "Runs implied by the wagon wheel"},
                     title="Every batter innings: scorecard runs vs wagon-wheel runs")
    fig.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dot", color="#868e96"), name="Perfect agreement", hoverinfo="skip"))
    bad = d[d.Status == "Differs"]
    worst = bad.loc[bad["diff"].abs().idxmax()]
    txt = (f"{int((d.Status == 'Exact').sum())} of {len(d)} batter innings match exactly. The largest gap is {worst.batter} "
           f"({worst.scorecard_runs} on the scorecard vs {worst.wagon_runs} in the wagon data).")
    partner = bad[(bad.match_id == worst.match_id) & (bad.innings == worst.innings) & (bad["diff"] == -worst["diff"]) & (bad.batter != worst.batter)]
    if len(partner):
        pr = partner.iloc[0]
        txt += (f" It is mirrored exactly by {pr.batter} ({pr.scorecard_runs} vs {pr.wagon_runs}) in the same innings, which looks like two "
                "players' shots being attributed to each other in the wagon data rather than runs being invented.")
    return fig, txt


block("7. Scorecard vs wagon wheel, innings by innings", c7, height=430)

with st.expander("Correction log (what was changed in the workbook and why)"):
    table(clog[["Issue", "Action taken", "Status"]])
with st.expander("Players whose names differ between sources"):
    table(idm[idm.status != "Exact"][["acc_name", "cricbuzz_name", "team", "min_name_sim", "status"]])
