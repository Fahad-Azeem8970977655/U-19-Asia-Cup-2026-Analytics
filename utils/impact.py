"""
Player Impact Rating (pure pandas/numpy).

Every ball is compared with what an AVERAGE player would have produced in the same phase of the innings.

BATTING impact  = (runs scored - expected runs)  -  V * (times out - expected times out)
BOWLING impact  = (expected runs - runs conceded) + V * (wickets - expected wickets)

* "expected" = balls faced (or bowled) x the tournament average per ball in that phase (Powerplay / Middle / Death)
* V = average cost of a wicket in runs, estimated from the first-innings model in utils/winprob.py
  (expected runs still to come with w wickets down minus with w+1 down, averaged over every dismissal)
* Total impact = batting + bowling, in "runs added" over an average player.
* Because the baseline is the tournament average, impacts add up to ~0 across all players.
* Uncertainty (about 1 standard error) comes from the per-ball randomness of runs and wickets.
"""
import numpy as np
import pandas as pd

from utils.data import PHASE_ORDER
from utils.winprob import expected_remaining


def wicket_value(B, model):
    w = B[B.is_wicket == 1]
    u = 300 - (w.legal_idx - w.legal_ball)
    wk_before = w.team_wickets - w.is_wicket
    cost = expected_remaining(model, u, wk_before) - expected_remaining(model, u, np.minimum(wk_before + 1, 10))
    return float(np.mean(cost))


def compute(B, model):
    V = wicket_value(B, model)
    out = {"V": V}

    # ------------------------------------------------------------- batting
    F = B[B.ball_faced == 1].copy()
    F["phase"] = F.phase.astype(str)
    rpb = F.groupby("phase").batter_runs.mean()
    opb = F.groupby("phase").is_wicket.mean()
    F["exp_runs"] = F.phase.map(rpb)
    F["exp_out"] = F.phase.map(opb)
    var_r = F.batter_runs.var()
    p_out = F.is_wicket.mean()

    def bat_agg(df, keys):
        g = df.groupby(keys).agg(balls=("batter_runs", "size"), runs=("batter_runs", "sum"), outs=("is_wicket", "sum"),
                                 exp_runs=("exp_runs", "sum"), exp_out=("exp_out", "sum")).reset_index()
        g["bat_runs_above"] = g.runs - g.exp_runs
        g["bat_wicket_term"] = -V * (g.outs - g.exp_out)
        g["bat_impact"] = g.bat_runs_above + g.bat_wicket_term
        g["bat_se"] = np.sqrt(g.balls * var_r + V ** 2 * g.balls * p_out * (1 - p_out))
        return g

    bat = bat_agg(F, ["batter"]).rename(columns={"batter": "name", "balls": "bat_balls", "runs": "bat_runs", "outs": "outs"})
    bat_ph = bat_agg(F, ["batter", "phase"]).rename(columns={"batter": "name"})

    # ------------------------------------------------------------- bowling
    L = B[B.legal_ball == 1].copy()
    L["phase"] = L.phase.astype(str)
    allb = B.copy()
    allb["phase"] = allb.phase.astype(str)
    runs_ph = allb.groupby("phase").bowler_runs.sum() / L.groupby("phase").size()       # incl. wides/no-balls per legal ball
    wk_ph = L.groupby("phase").bowler_wicket.mean()
    # runs conceded per bowler/phase include illegal deliveries
    br = allb.groupby(["bowler", "phase"]).bowler_runs.sum().rename("runs_conceded")
    bl = L.groupby(["bowler", "phase"]).agg(balls=("legal_ball", "size"), wkts=("bowler_wicket", "sum"), dots=("is_dot", "sum"))
    bw_ph = bl.join(br, how="left").reset_index().fillna(0)
    bw_ph["exp_runs"] = bw_ph.balls * bw_ph.phase.map(runs_ph)
    bw_ph["exp_wk"] = bw_ph.balls * bw_ph.phase.map(wk_ph)
    var_b = allb.bowler_runs.var() * (len(allb) / len(L))
    p_w = L.bowler_wicket.mean()

    def bw_fin(g):
        g["bowl_runs_saved"] = g.exp_runs - g.runs_conceded
        g["bowl_wicket_term"] = V * (g.wkts - g.exp_wk)
        g["bowl_impact"] = g.bowl_runs_saved + g.bowl_wicket_term
        g["bowl_se"] = np.sqrt(g.balls * var_b + V ** 2 * g.balls * p_w * (1 - p_w))
        return g

    bowl_ph = bw_fin(bw_ph.copy()).rename(columns={"bowler": "name"})
    bw = bw_ph.groupby("bowler").agg(balls=("balls", "sum"), wkts=("wkts", "sum"), runs_conceded=("runs_conceded", "sum"),
                                     exp_runs=("exp_runs", "sum"), exp_wk=("exp_wk", "sum")).reset_index()
    bowl = bw_fin(bw).rename(columns={"bowler": "name", "balls": "bowl_balls"})

    # ------------------------------------------------------------- combine
    p = bat[["name", "bat_balls", "bat_runs", "outs", "bat_runs_above", "bat_wicket_term", "bat_impact", "bat_se"]].merge(
        bowl[["name", "bowl_balls", "wkts", "runs_conceded", "bowl_runs_saved", "bowl_wicket_term", "bowl_impact", "bowl_se"]],
        on="name", how="outer")
    num = [c for c in p.columns if c != "name"]
    p[num] = p[num].fillna(0)
    p["impact"] = p.bat_impact + p.bowl_impact
    p["se"] = np.sqrt(p.bat_se ** 2 + p.bowl_se ** 2)
    p["involvement"] = p.bat_balls + p.bowl_balls
    p["per100"] = p.impact / p.involvement.replace(0, np.nan) * 100
    out["players"] = p
    out["bat_phase"] = bat_ph
    out["bowl_phase"] = bowl_ph
    out["sd_ball"] = float(np.sqrt(var_r + V ** 2 * p_out * (1 - p_out)))
    return out
