"""
Net run rate tools (pure pandas), built on the ACC_Group_Results sheet.

Official rule used by the workbook: NRR = total runs for / total overs faced - total runs against / total overs bowled,
where an ALL-OUT innings counts the FULL quota (50 overs). The *_nrr overs columns already apply that rule.
"""
import numpy as np
import pandas as pd

COLS = ["match_id", "group", "team", "won", "points", "runs_for", "all_out_for", "overs_faced", "runs_against",
        "all_out_against", "overs_bowled", "overs_for_nrr", "overs_against_nrr"]


def clean_group_results(raw):
    g = raw.copy()
    g = g[pd.to_numeric(g.match_id, errors="coerce").notna()]
    g = g[[c for c in COLS if c in g.columns]].copy()
    for c in ["match_id", "won", "points", "runs_for", "runs_against"]:
        g[c] = pd.to_numeric(g[c])
    for c in ["overs_for_nrr", "overs_against_nrr"]:
        g[c] = pd.to_numeric(g[c])
    g["match_id"] = g.match_id.astype(int)
    return g.reset_index(drop=True)


def table(gr):
    t = gr.groupby(["group", "team"]).agg(played=("match_id", "nunique"), won=("won", "sum"), points=("points", "sum"),
                                          rf=("runs_for", "sum"), of=("overs_for_nrr", "sum"),
                                          ra=("runs_against", "sum"), oa=("overs_against_nrr", "sum")).reset_index()
    t["rr_for"] = t.rf / t.of
    t["rr_against"] = t.ra / t.oa
    t["nrr"] = t.rr_for - t.rr_against
    t = t.sort_values(["group", "points", "nrr"], ascending=[True, False, False]).reset_index(drop=True)
    t["position"] = t.groupby("group").cumcount() + 1
    return t


def match_effect(gr, team):
    """Change in the team's NRR caused by each of its matches (NRR with the match minus NRR without it)."""
    mine = gr[gr.team == team]
    full = table(gr[gr.team == team]).nrr.iloc[0]
    rows = []
    for r in mine.itertuples():
        rest = mine[mine.match_id != r.match_id]
        base = (rest.runs_for.sum() / rest.overs_for_nrr.sum() - rest.runs_against.sum() / rest.overs_against_nrr.sum()) if len(rest) else 0.0
        rows.append((r.match_id, full - base))
    return pd.DataFrame(rows, columns=["match_id", "effect"])


def needed_to_overtake(tbl_row, rival_row):
    """If level on points: what would lift `tbl_row`'s NRR above `rival_row`'s?"""
    gap = rival_row.nrr - tbl_row.nrr
    if gap <= 0:
        return None
    runs_more = gap * tbl_row.of                       # extra runs scored (opposition unchanged)
    runs_less = gap * tbl_row.oa                       # fewer runs conceded (own score unchanged)
    denom = rival_row.nrr + tbl_row.ra / tbl_row.oa
    overs_faster = tbl_row.of - tbl_row.rf / denom if denom > 0 else np.nan   # fewer overs faced for the same runs
    return dict(gap=gap, runs_more=runs_more, runs_less=runs_less, overs_faster=overs_faster)


def apply_edit(gr, match_id, first_team, runs1, runs2, balls2):
    """Replace one group match with a new scoreline. Returns a modified copy of gr."""
    g = gr.copy()
    m = g[g.match_id == match_id]
    teams = m.team.tolist()
    chaser = [t for t in teams if t != first_team][0]
    reached = runs2 > runs1
    ov2 = balls2 / 6 if reached else 50.0
    if runs1 > runs2:
        w1, w2 = 1, 0
    elif runs2 > runs1:
        w1, w2 = 0, 1
    else:
        w1 = w2 = 0.5
    for team, rf, ra, of, oa, won, pts in [
        (first_team, runs1, runs2, 50.0, ov2, w1, 2 * w1 if w1 != 0.5 else 1),
        (chaser, runs2, runs1, ov2, 50.0, w2, 2 * w2 if w2 != 0.5 else 1)]:
        ix = g[(g.match_id == match_id) & (g.team == team)].index[0]
        g.loc[ix, ["runs_for", "runs_against", "overs_for_nrr", "overs_against_nrr", "won", "points"]] = [rf, ra, of, oa, w1 if team == first_team else w2, pts]
    return g
