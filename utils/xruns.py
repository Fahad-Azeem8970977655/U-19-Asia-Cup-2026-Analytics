"""
Expected runs per delivery (pure pandas/numpy).

For every legal delivery with tracked landing coordinates, expected runs off the bat = the average for deliveries in the same landing cell
(6 x 6 grid), same bowler type (pace/spin) and same phase, shrunk toward the bowler-type/phase average when a cell has few balls.
Predictions are OUT-OF-FOLD (5 folds) so a ball never helps predict itself.
"""
import numpy as np
import pandas as pd

XB = np.linspace(-225, 225, 7)
YB = np.linspace(-225, 275, 7)


def prep(B):
    t = B[(B.legal_ball == 1)].dropna(subset=["x_pitch", "y_pitch", "bowler_group"]).copy()
    t = t[t.bowler_group.isin(["Pace", "Spin"])]
    t["bx"] = pd.cut(t.x_pitch, XB, labels=False)
    t["by"] = pd.cut(t.y_pitch, YB, labels=False)
    t = t.dropna(subset=["bx", "by"])
    t["phase_s"] = t.phase.astype(str)
    t["cell"] = t.bowler_group + "|" + t.bx.astype(int).astype(str) + "|" + t.by.astype(int).astype(str) + "|" + t.phase_s
    return t


def fit(B, k=15, folds=5, seed=1):
    t = prep(B)
    rng = np.random.default_rng(seed)
    f = rng.integers(0, folds, len(t))
    pred = np.zeros(len(t))
    y = t.batter_runs.values
    for i in range(folds):
        tr, te = t[f != i], t[f == i]
        base = tr.groupby(["bowler_group", "phase_s"]).batter_runs.mean()
        stat = tr.groupby("cell").batter_runs.agg(["sum", "count"])
        b = pd.Series(list(zip(te.bowler_group, te.phase_s))).map(base).values
        s = te.cell.map(stat["sum"]).fillna(0).values
        c = te.cell.map(stat["count"]).fillna(0).values
        pred[f == i] = (s + k * b) / (c + k)
    pred = pred + (y.mean() - pred.mean())          # re-centre so the tournament average difference is exactly zero
    t["xruns"] = pred
    t["resid"] = y - pred
    out = {"t": t, "r2": float(np.corrcoef(pred, y)[0, 1] ** 2), "resid_sd": float(t.resid.std())}
    return out
