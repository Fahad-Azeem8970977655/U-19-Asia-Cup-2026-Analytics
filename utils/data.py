"""
Data layer for the U19 Asia Cup 2026 dashboard.

Everything here is plain pandas (no Streamlit), so it can be tested on its own.
`build(path)` returns a dict of clean, joined tables that every page uses.

Source of truth = the ACC_* sheets (one consistent ID system, ball-by-ball).
Cricbuzz sheets are only used for cross-checks, which the workbook already did.
"""
import re
import numpy as np
import pandas as pd

SHORT = {
    "Pakistan U19": "PAK", "India U19": "IND", "Afghanistan U19": "AFG",
    "Bangladesh U19": "BAN", "Malaysia U19": "MAS", "Sri Lanka U19": "SL",
    "Nepal U19": "NEP", "UAE U19": "UAE",
}
TEAM_COLORS = {
    "Pakistan U19": "#1b8a3c", "India U19": "#1f6fd1", "Afghanistan U19": "#d6336c",
    "Bangladesh U19": "#0b7a5b", "Malaysia U19": "#f0a500", "Sri Lanka U19": "#6f42c1",
    "Nepal U19": "#e03131", "UAE U19": "#868e96",
}
ZONE_ORDER = ["Long Off", "Covers", "Point", "Third Man", "Fine Leg", "Square Leg", "Mid Wicket", "Long On"]
PHASE_ORDER = ["Powerplay", "Middle", "Death"]


def clean_name(s):
    """'Farhan Yousaf (c)' -> 'Farhan Yousaf'; 'HAYAM KHAN' -> 'Hayam Khan'."""
    if pd.isna(s):
        return s
    s = re.sub(r"(\s*\((?:c|wk)\))+", "", str(s)).strip()
    if s.isupper():
        s = s.title()
    return s


def _dismissal_kind(desc):
    if pd.isna(desc) or str(desc).strip().lower() == "not out":
        return "Not out"
    d = str(desc).strip().lower()
    if d.startswith("run out"):
        return "Run out"
    if d.startswith("st "):
        return "Stumped"
    if d.startswith("lbw"):
        return "LBW"
    if d.startswith("c and b") or d.startswith("c & b"):
        return "Caught & Bowled"
    if d.startswith("c "):
        return "Caught"
    if d.startswith("b "):
        return "Bowled"
    return "Other"


def _overs_text(balls):
    balls = int(balls)
    return f"{balls // 6}.{balls % 6}"


def build(path):
    x = pd.ExcelFile(path)
    rd = lambda s: x.parse(s)

    teams = rd("ACC_Teams")
    tname = dict(zip(teams.team_id, teams.team_name))

    # ------------------------------------------------------------------ players
    pl = rd("ACC_Players").copy()
    pl["name"] = pl["name"].map(clean_name)
    pid2name = dict(zip(pl.player_id, pl.name))
    pid2team = dict(zip(pl.player_id, pl.team_name))
    pid2hand = dict(zip(pl.player_id, pl.bat_type))
    pid2role = dict(zip(pl.player_id, pl.role))
    name2team = dict(zip(pl.name, pl.team_name))

    # ------------------------------------------------------------------ matches
    m = rd("ACC_Matches").copy()
    m["date"] = pd.to_datetime(m["match_date"]).dt.normalize()
    m["ground"] = m["venue"].str.replace(", Oman", "", regex=False)
    m["winner"] = m.winner_id.map(tname)
    m["first_bat"] = m.first_bat_id.map(tname)
    m["second_bat"] = m.second_bat_id.map(tname)
    m["loser"] = np.where(m.winner == m.first_bat, m.second_bat, m.first_bat)

    def toss_parse(row):
        s = row.toss.lower()
        win = next((n for n in tname.values() if s.startswith(n.lower())), None)
        return pd.Series({"toss_winner": win, "toss_decision": "Field" if "field" in s else "Bat"})

    m = pd.concat([m, m.apply(toss_parse, axis=1)], axis=1)
    mm = m.result.str.extract(r"(?i)won by\s+(\d+)\s+(wicket|run)")
    m["margin"] = mm[0].astype(float)
    m["margin_type"] = mm[1].str.lower().map({"wicket": "wickets", "run": "runs"})
    m["chase_win"] = m.winner == m.second_bat
    m["toss_winner_won"] = m.toss_winner == m.winner
    pom = m.player_of_match.str.extract(r"^(.*?)\s*\((.*)\)$")
    m["pom"] = pom[0].map(clean_name)
    m["pom_team"] = pom[1]
    m["label"] = (m.team1.map(SHORT) + " v " + m.team2.map(SHORT) + " (" + m.stage + ")")
    m["day"] = (m.date - m.date.min()).dt.days + 1
    m = m.sort_values(["date", "match_id"]).reset_index(drop=True)
    m["match_no"] = np.arange(1, len(m) + 1)
    m["knockout"] = m.stage.isin(["Semi Final", "Final"])
    mid2team = {r.match_id: (r.team1, r.team2) for r in m.itertuples()}

    # -------------------------------------------------------------------- balls
    b = rd("ACC_Balls").copy()
    b["team"] = b.batting_team_id.map(tname)
    b["opp"] = [
        (mid2team[mi][1] if mid2team[mi][0] == t else mid2team[mi][0]) for mi, t in zip(b.match_id, b.team)
    ]
    b["batter"] = b.batter_id.map(pid2name).fillna(b.batter.map(clean_name))
    b["bowler"] = b.bowler_id.map(pid2name).fillna(b.bowler.map(clean_name))
    b["hand"] = b.batter_id.map(pid2hand)
    b = b.sort_values(["match_id", "innings", "over_ball", "team_score"], kind="stable").reset_index(drop=True)
    b["over"] = b.over_no + 1
    b["boundary"] = ((b.is_four == 1) | (b.is_six == 1)).astype(int)
    b["bat_dot"] = ((b.ball_faced == 1) & (b.batter_runs == 0)).astype(int)
    b["legal_idx"] = b.groupby(["match_id", "innings"]).legal_ball.cumsum()
    b["stage"] = b.match_id.map(dict(zip(m.match_id, m.stage)))
    b["phase"] = pd.Categorical(b.phase, PHASE_ORDER, ordered=True)

    # ----------------------------------------------------------------- innings
    g = b.groupby(["match_id", "innings", "team", "opp"], observed=True)
    inn = g.agg(
        runs=("total_runs", "sum"), wkts=("is_wicket", "sum"), balls=("legal_ball", "sum"),
        fours=("is_four", "sum"), sixes=("is_six", "sum"), dots=("is_dot", "sum"),
        extras=("extras", "sum"), bat_runs=("batter_runs", "sum"),
    ).reset_index()
    for ph in PHASE_ORDER:
        sub = b[b.phase == ph].groupby(["match_id", "innings"], observed=True).agg(
            **{f"{ph}_runs": ("total_runs", "sum"), f"{ph}_wkts": ("is_wicket", "sum"), f"{ph}_balls": ("legal_ball", "sum")}
        ).reset_index()
        inn = inn.merge(sub, on=["match_id", "innings"], how="left")
    inn = inn.fillna(0)
    inn["rr"] = inn.runs / inn.balls * 6
    inn["overs"] = inn.balls.map(_overs_text)
    inn["boundary_runs"] = inn.fours * 4 + inn.sixes * 6
    inn["boundary_share"] = inn.boundary_runs / inn.bat_runs.replace(0, np.nan)
    inn["dot_pct"] = inn.dots / inn.balls * 100
    inn["all_out"] = inn.wkts >= 10
    inn = inn.merge(m[["match_id", "winner", "stage", "label", "match_no", "ground", "target", "first_bat"]], on="match_id")
    inn["won"] = inn.team == inn.winner
    inn["batting_first"] = inn.team == inn.first_bat

    # fix chase margin / cushion on matches
    i1 = inn[inn.innings == 1].set_index("match_id")
    i2 = inn[inn.innings == 2].set_index("match_id")
    m["inn1_runs"] = m.match_id.map(i1.runs)
    m["inn1_wkts"] = m.match_id.map(i1.wkts)
    m["inn2_runs"] = m.match_id.map(i2.runs)
    m["inn2_wkts"] = m.match_id.map(i2.wkts)
    m["inn2_balls"] = m.match_id.map(i2.balls)
    m["total_runs"] = m.inn1_runs + m.inn2_runs
    m["cushion"] = np.where(
        m.chase_win, (1 - m.inn2_balls / 300) * 100, (m.inn1_runs - m.inn2_runs) / m.inn1_runs * 100
    )
    m["close"] = np.where(m.chase_win, m.margin_type.eq("wickets") & (m.margin <= 3), m.margin <= 20)

    # ----------------------------------------------------------------- batting
    bt = rd("ACC_Batting").copy()
    bt = bt[(bt.balls > 0) | (bt.out_desc.notna())].copy()           # drop did-not-bat rows
    bt["name"] = bt.player_id.map(pid2name).fillna(bt.player.map(clean_name))
    bt["team"] = bt.team_id.map(tname)
    bt["kind"] = bt.out_desc.map(_dismissal_kind)
    bt["out"] = bt.kind != "Not out"
    bt["bowler_out"] = bt.bowler_out.map(clean_name)
    bt["hand"] = bt.player_id.map(pid2hand)
    bt["role"] = bt.player_id.map(pid2role)
    bt["boundary_runs"] = bt.fours * 4 + bt.sixes * 6
    bt["running_runs"] = bt.runs - bt.boundary_runs
    bt["sr"] = np.where(bt.balls > 0, bt.runs / bt.balls.replace(0, np.nan) * 100, np.nan)
    bt["dot_pct"] = bt.dots / bt.balls.replace(0, np.nan) * 100
    bt["bdry_pct"] = (bt.fours + bt.sixes) / bt.balls.replace(0, np.nan) * 100
    bt = bt.merge(inn[["match_id", "innings", "runs", "opp", "won", "stage", "label", "batting_first"]].rename(
        columns={"runs": "team_runs"}), on=["match_id", "innings"], how="left")
    bt["share"] = bt.runs / bt.team_runs * 100

    # ----------------------------------------------------------------- bowling
    bw = rd("ACC_Bowling").copy()
    bw["name"] = bw.player_id.map(pid2name).fillna(bw.player.map(clean_name))
    bw["team"] = bw.team_id.map(tname)
    bw = bw.merge(inn[["match_id", "innings", "team", "stage", "label"]].rename(columns={"team": "bat_team"}),
                  on=["match_id", "innings"], how="left")
    bw["opp"] = bw.bat_team
    bw["dot_pct"] = bw.dots / bw.legal_balls.replace(0, np.nan) * 100
    bw["bdry_pct"] = (bw.fours + bw.sixes) / bw.legal_balls.replace(0, np.nan) * 100
    grp = (b.groupby("bowler_id").bowler_group.agg(lambda s: s.mode().iat[0] if len(s.mode()) else "Unknown"))
    bw["group"] = bw.player_id.map(grp).fillna("Unknown")

    # ------------------------------------------------------ player aggregates
    def agg_bat(df):
        out = df.groupby(["player_id", "name", "team"]).agg(
            inns=("runs", "size"), runs=("runs", "sum"), balls=("balls", "sum"), outs=("out", "sum"),
            fours=("fours", "sum"), sixes=("sixes", "sum"), dots=("dots", "sum"), ones=("ones", "sum"),
            twos=("twos", "sum"), threes=("threes", "sum"), boundary_runs=("boundary_runs", "sum"),
            hs=("runs", "max"), fifties=("runs", lambda s: int((s >= 50).sum())),
            thirties=("runs", lambda s: int((s >= 30).sum())), ducks=("runs", lambda s: int(((s == 0)).sum())),
            vs_fast=("vs_fast", "sum"), vs_spin=("vs_spin", "sum"),
        ).reset_index()
        out["avg"] = out.runs / out.outs.replace(0, np.nan)
        out["sr"] = out.runs / out.balls.replace(0, np.nan) * 100
        out["dot_pct"] = out.dots / out.balls.replace(0, np.nan) * 100
        out["bdry_pct"] = (out.fours + out.sixes) / out.balls.replace(0, np.nan) * 100
        out["bdry_share"] = out.boundary_runs / out.runs.replace(0, np.nan) * 100
        out["rotation_pct"] = (out.ones + out.twos + out.threes) / out.balls.replace(0, np.nan) * 100
        out["hand"] = out.player_id.map(pid2hand)
        out["role"] = out.player_id.map(pid2role)
        return out

    def agg_bowl(df):
        out = df.groupby(["player_id", "name", "team", "group"]).agg(
            inns=("runs", "size"), balls=("legal_balls", "sum"), runs=("runs", "sum"), wkts=("wickets", "sum"),
            dots=("dots", "sum"), fours=("fours", "sum"), sixes=("sixes", "sum"), wides=("wides", "sum"),
            noballs=("no_balls", "sum"), maidens=("maidens", "sum"),
        ).reset_index()
        out["overs"] = out.balls / 6
        out["econ"] = out.runs / out.overs.replace(0, np.nan)
        out["avg"] = out.runs / out.wkts.replace(0, np.nan)
        out["sr"] = out.balls / out.wkts.replace(0, np.nan)
        out["dot_pct"] = out.dots / out.balls.replace(0, np.nan) * 100
        out["bdry_pct"] = (out.fours + out.sixes) / out.balls.replace(0, np.nan) * 100
        return out

    # --------------------------------------------------------------- partnerships
    pt = rd("ACC_Partnerships").copy()
    pt["pair"] = (pt.wicket_row + 1) // 2
    pt = pt.drop_duplicates(["match_id", "innings", "pair"]).copy()
    pt["batter1"] = pt.striker_id.map(pid2name).fillna(pt.striker.map(clean_name))
    pt["batter2"] = pt.non_striker_id.map(pid2name).fillna(pt.non_striker.map(clean_name))
    pt["balls"] = pt.striker_balls + pt.non_striker_balls
    pt = pt.merge(inn[["match_id", "innings", "team", "opp", "wkts", "label", "stage", "won"]],
                  on=["match_id", "innings"], how="left")
    pt["broken"] = pt.pair <= pt.wkts
    pt["rr"] = pt.total / pt.balls.replace(0, np.nan) * 6
    pt["top_share"] = np.maximum(pt.striker_runs, pt.non_striker_runs) / pt.total.replace(0, np.nan) * 100
    pt["pair_name"] = pt.batter1 + " & " + pt.batter2

    # -------------------------------------------------------------- fall of wkts
    fw = rd("ACC_FallOfWickets").copy()
    fw["name"] = fw.player_id.map(pid2name).fillna(fw.player.map(clean_name))
    fw = fw.merge(inn[["match_id", "innings", "team", "opp", "label", "stage"]], on=["match_id", "innings"], how="left")

    # ------------------------------------------------------------------ fielding
    fd = rd("ACC_Fielding").copy()
    fd["fielder"] = fd.fielder_id.map(pid2name).fillna(fd.fielder_text.map(clean_name))
    fd["is_sub"] = fd.is_substitute.eq("Y")
    fd["batter"] = fd.batter_id.map(pid2name).fillna(fd.batter.map(clean_name))

    # --------------------------------------------------------------------- wagon
    w = rd("WagonWheel").copy()
    w = w.dropna(subset=["x", "y", "zone"]).copy()
    w["match_id"] = w.acc_match_id
    w["batter"] = w.batter_id.map(pid2name).fillna(w.acc_batter.map(clean_name))
    w["bowler"] = w.bowler_id.map(pid2name).fillna(w.acc_bowler.map(clean_name))
    w["team"] = w.batting_team
    w["boundary"] = ((w.is_four == 1) | (w.is_six == 1)).astype(int)
    w["stage"] = w.match_id.map(dict(zip(m.match_id, m.stage)))
    w["bowler_group"] = w.bowler_group.replace({"Unknown": np.nan})
    w["phase"] = pd.Categorical(w.phase, PHASE_ORDER, ordered=True)

    # extras
    ex = rd("ACC_Extras").copy()

    return dict(
        matches=m, balls=b, innings=inn, batting=bt, bowling=bw, bat_tot=agg_bat(bt), bowl_tot=agg_bowl(bw),
        partnerships=pt, fow=fw, fielding=fd, wagon=w, extras=ex, players=pl, teams=teams,
        standings=rd("ACC_Standings"), squads=rd("ACC_Squads"),
        agg_bat=agg_bat, agg_bowl=agg_bowl,
        name2team=name2team, tname=tname,
    )


def filter_matches(D, stages):
    """Return a copy of D restricted to the chosen stages (all match-level tables)."""
    ids = set(D["matches"].loc[D["matches"].stage.isin(stages), "match_id"])
    out = dict(D)
    for k in ["matches", "balls", "innings", "batting", "bowling", "partnerships", "fow", "fielding", "wagon", "extras"]:
        out[k] = D[k][D[k].match_id.isin(ids)].copy()
    out["matches_all"] = D["matches"]
    out["balls_all"] = D["balls"]          # unfiltered balls (used to fit models on the whole event)
    out["bat_tot"] = D["agg_bat"](out["batting"])
    out["bowl_tot"] = D["agg_bowl"](out["bowling"])
    return out
