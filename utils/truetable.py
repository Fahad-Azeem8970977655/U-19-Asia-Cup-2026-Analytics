"""
True Table (pure pandas/numpy).

For every match we ask: given the TARGET that the first innings set, how likely was the chase to succeed
before it began (p_break, from the model in utils/winprob.py)?  And how much of the chase was the chasing side
actually in control (control_share = share of chase balls where its win chance was above 50%)?

Expected points: the chasing side expects 2*p_break, the defending side 2*(1-p_break).
Replay: simulate the group stage thousands of times using p_break as each match's win probability.
"""
import numpy as np
import pandas as pd

from utils.winprob import chase_curve


def match_table(B_all, M_all, model):
    C = chase_curve(B_all, M_all, model)
    rows = []
    for mid, g in C.groupby("match_id"):
        g = g.sort_values("ball_no")
        L = g[g.legal_ball == 1]
        rows.append((mid, float(g.p_before.iloc[0]), float((L.p > 0.5).mean()), float(L.p.min()), float(L.p.max())))
    t = pd.DataFrame(rows, columns=["match_id", "p_break", "control_share", "p_min", "p_max"])
    m = M_all[["match_id", "match_no", "stage", "label", "second_bat", "first_bat", "winner", "chase_win", "close", "cushion", "knockout"]].merge(t, on="match_id")
    m["chaser"] = m.second_bat
    m["defender"] = m.first_bat
    m["p_winner"] = np.where(m.chase_win, m.p_break, 1 - m.p_break)           # chance the actual winner had at the break
    m["winner_control"] = np.where(m.chase_win, m.control_share, 1 - m.control_share)
    m["winner_low"] = np.where(m.chase_win, m.p_min, 1 - m.p_max)                 # lowest win chance the eventual winner ever had
    return m.sort_values("match_no").reset_index(drop=True)


def group_tables(MT, standings):
    g = MT[MT.stage.isin(["Group A", "Group B"])]
    rows = []
    for r in g.itertuples():
        rows.append((r.stage, r.chaser, int(r.chase_win), 2 * r.p_break, r.p_break))
        rows.append((r.stage, r.defender, int(not r.chase_win), 2 * (1 - r.p_break), 1 - r.p_break))
    d = pd.DataFrame(rows, columns=["group", "team", "won", "exp_pts", "exp_win"])
    t = d.groupby(["group", "team"]).agg(played=("won", "size"), won=("won", "sum"), exp_wins=("exp_win", "sum"), exp_pts=("exp_pts", "sum")).reset_index()
    t["points"] = t.won * 2
    t["luck_pts"] = t.points - t.exp_pts
    s = standings[["team", "nrr"]]
    t = t.merge(s, on="team", how="left")
    t["actual_rank"] = t.sort_values(["group", "points", "nrr"], ascending=[True, False, False]).groupby("group").cumcount() + 1
    t["true_rank"] = t.sort_values(["group", "exp_pts", "nrr"], ascending=[True, False, False]).groupby("group").cumcount() + 1
    return t


def simulate(MT, n=5000, seed=7):
    rng = np.random.default_rng(seed)
    g = MT[MT.stage.isin(["Group A", "Group B"])].reset_index(drop=True)
    teams = sorted(set(g.chaser) | set(g.defender))
    idx = {t: i for i, t in enumerate(teams)}
    pts = np.zeros((n, len(teams)))
    for r in g.itertuples():
        chaser_wins = rng.random(n) < r.p_break
        pts[:, idx[r.chaser]] += 2 * chaser_wins
        pts[:, idx[r.defender]] += 2 * (~chaser_wins)
    grp = {t: g[(g.chaser == t) | (g.defender == t)].stage.iloc[0] for t in teams}
    qual = np.zeros((n, len(teams)), dtype=bool)
    for gname in ["Group A", "Group B"]:
        cols = [idx[t] for t in teams if grp[t] == gname]
        sub = pts[:, cols] + rng.random((n, len(cols))) * 0.01        # random tie-break
        order = np.argsort(-sub, axis=1)[:, :2]
        for k in range(n):
            qual[k, [cols[j] for j in order[k]]] = True
    return teams, grp, pts, qual
