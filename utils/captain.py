"""
Captaincy / bowling-change tables (pure pandas).

over_table(B)  -> one row per over: who bowled it, runs, wickets, pace/spin, spell number, over-in-spell, quota used, 'pulled after this over'.
A SPELL = consecutive turns by the same bowler where the gap between his overs is at most 2 (he bowls alternate overs from one end).
'Pulled' = his spell ended after this over although he had overs left in his 10-over quota and the innings was still going.
"""
import numpy as np
import pandas as pd


def over_table(B):
    g = (B.groupby(["match_id", "innings", "over", "bowler"])
           .agg(balls=("legal_ball", "sum"), runs=("bowler_runs", "sum"), wk=("bowler_wicket", "sum"),
                group=("bowler_group", "first"), team=("opp", "first"), batting=("team", "first")).reset_index())
    g = (g.sort_values(["match_id", "innings", "over", "balls"], ascending=[True, True, True, False])
           .drop_duplicates(["match_id", "innings", "over"]))
    key = ["match_id", "innings", "bowler"]
    g = g.sort_values(key + ["over"]).reset_index(drop=True)
    gap = g.groupby(key).over.diff()
    g["new_spell"] = gap.isna() | (gap > 2)
    g["spell_id"] = g.groupby(key).new_spell.cumsum()
    g["over_in_spell"] = g.groupby(key + ["spell_id"]).cumcount() + 1
    g["spell_len"] = g.groupby(key + ["spell_id"]).over.transform("size")
    g["overs_so_far"] = g.groupby(key).cumcount() + 1
    nxt = g.groupby(key).over.shift(-1)
    last_over = g.groupby(["match_id", "innings"]).over.transform("max")
    g["continued"] = nxt == g.over + 2
    g["pulled"] = (~g.continued) & (g.overs_so_far < 10) & (g.over + 2 <= last_over)
    g["spell_end"] = g.groupby(key + ["spell_id"]).over.transform("max") == g.over
    return g.sort_values(["match_id", "innings", "over"]).reset_index(drop=True)
