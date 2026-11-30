"""
Fielding-position parsing from the ball-by-ball commentary (pure pandas).

Commentary lines for scoring shots end with e.g. 'gets a single towards Mid-Wicket' or '6 runs towards Deep Mid-Wicket'.
The named position is where the ball went. Positions are named relative to the batter, so left-handers need no mirroring.
ANGLE is an APPROXIMATE layout (degrees; 0 = straight back down the ground, negative = off side, positive = leg side,
+-180 = behind the keeper) used only to draw the 360-degree map; the analysis itself uses the feed's own position names.
"""
import re
import numpy as np
import pandas as pd

ANGLE = {
    "Straight Long-Off": -8, "Long-Off": -22, "Mid-Off": -22, "Wide Long-Off": -38, "Extra Covers": -45, "Covers": -60,
    "Cover Point": -72, "Forward Point": -82, "Point": -95, "Backward Point": -112, "Square Third Man": -125,
    "Third Man": -145, "Fine Third Man": -162, "Wicket Keeper": 180, "Straight Fine Leg": 168, "Fine Leg": 155,
    "Long Leg": 142, "Square Fine Leg": 130, "Backward Square Leg": 112, "Square Leg": 95, "Forward Square Leg": 75,
    "Mid-Wicket": 55, "Wide Long-On": 40, "Mid-On": 22, "Long-On": 22, "Straight Long-On": 8,
}
DEEP_BASES = {"Third Man", "Fine Third Man", "Square Third Man", "Fine Leg", "Straight Fine Leg", "Square Fine Leg", "Long Leg",
              "Long-Off", "Long-On", "Straight Long-Off", "Straight Long-On", "Wide Long-Off", "Wide Long-On"}


def parse(B):
    d = B[(B.ball_faced == 1) & (B.batter_runs > 0)].copy()
    pos = d.commentary.fillna("").str.extract(r"towards\s+(.+?)\s*(?:\(|$)")[0].str.strip().str.rstrip(".,;")
    d["pos"] = pos
    d = d[d.pos.notna() & (d.pos != "")].copy()
    d["base"] = d.pos.str.replace(r"^(Deep|Short)\s+", "", regex=True)
    d["angle"] = d.base.map(ANGLE)
    deep_tok = d.pos.str.contains(r"Deep|Long|Country|Sweeper", regex=True)
    d["depth"] = np.select([d.pos.str.startswith("Short"), d.base.eq("Wicket Keeper"), deep_tok | d.base.isin(DEEP_BASES)],
                           ["Close (short)", "Behind the keeper", "Deep (boundary area)"], default="Inner ring")
    d["side"] = np.select([d.angle.isna(), d.angle.abs() >= 150, d.angle.abs() <= 10, d.angle < 0], ["Other", "Behind", "Straight", "Off side"], default="Leg side")
    d["shot"] = d.batter_runs.map({1: "Single", 2: "Two", 3: "Three", 4: "Four", 6: "Six"}).fillna("Other")
    return d
