"""
Transparent win-probability model for CHASING innings (pure pandas/numpy).

Idea
----
1. From every FIRST innings in the tournament, learn how many runs a team typically still scores
   from a state (balls left u, wickets in hand h):
        expected_remaining = u * (b1 + b2*h + b3*h^2),  h = (10 - wickets lost) / 10
   (first innings only, so chases that stop early at the target do not bias the fit).
2. Spread: residual std grows with sqrt(balls left): sd = s * sqrt(u).
3. For a chase with `need` runs still required:
        P(win) = Normal_CDF((expected_remaining - need) / sd)

It is deliberately simple and based on only 15 innings, so it is a guide to the SHAPE of a chase,
not a calibrated betting model.
"""
import math
import numpy as np
import pandas as pd

_erf = np.vectorize(math.erf)


def _cdf(z):
    return 0.5 * (1 + _erf(z / math.sqrt(2)))


def fit_model(B):
    d = B[(B.innings == 1)].copy()
    final = d.groupby("match_id").team_score.transform("max")
    d["u"] = 300 - d.legal_idx
    d["h"] = (10 - d.team_wickets) / 10
    d["rem"] = final - d.team_score
    d = d[d.u > 0]
    X = np.column_stack([d.u, d.u * d.h, d.u * d.h ** 2])
    coef, *_ = np.linalg.lstsq(X, d.rem.values, rcond=None)
    resid = d.rem.values - X @ coef
    s = float(np.sqrt(np.mean(resid ** 2 / d.u.values)))
    return {"coef": coef, "s": s, "n_innings": int(d.match_id.nunique())}


def expected_remaining(model, u, wk):
    h = (10 - np.asarray(wk, dtype=float)) / 10
    u = np.asarray(u, dtype=float)
    c = model["coef"]
    return np.maximum(u * (c[0] + c[1] * h + c[2] * h ** 2), 0)


def win_prob(model, u, wk, need):
    u = np.asarray(u, dtype=float)
    need = np.asarray(need, dtype=float)
    exp = expected_remaining(model, u, wk)
    sd = model["s"] * np.sqrt(np.maximum(u, 1)) + 1
    p = _cdf((exp - need) / sd)
    p = np.where(need <= 0, 1.0, p)
    p = np.where((need > 0) & ((u <= 0) | (np.asarray(wk) >= 10)), 0.0, p)
    return p


def chase_curve(B, M, model):
    """Ball-by-ball win probability of the chasing side for every match (innings 2)."""
    out = []
    tgt = dict(zip(M.match_id, M.target))
    for mid, g in B[B.innings == 2].groupby("match_id"):
        g = g.sort_values(["over_ball", "team_score"], kind="stable").reset_index(drop=True)
        g["target"] = tgt[mid]
        g["u"] = 300 - g.legal_idx
        g["need"] = g.target - g.team_score
        g["p"] = win_prob(model, g.u, g.team_wickets, g.need)
        start = float(win_prob(model, 300, 0, tgt[mid]))
        g["p_before"] = g.p.shift(1).fillna(start)
        g["dp"] = g.p - g.p_before
        g["ball_no"] = np.arange(1, len(g) + 1)
        out.append(g)
    return pd.concat(out, ignore_index=True)
