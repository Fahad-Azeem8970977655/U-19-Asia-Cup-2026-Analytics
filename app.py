"""
U19 Asia Cup 2026 dashboard: entrypoint / router.
Run with:  streamlit run app.py
Each page lives in views/ and is listed in the sidebar with an emoji + name.
"""
import streamlit as st

st.set_page_config(page_title="U19 Asia Cup 2026", page_icon="🏆", layout="wide")

PAGES = [
    ("views/0_Overview.py", "Home", "🏠", True),
    ("views/1_Batting_Lab.py", "Batting Lab", "🏏", False),
    ("views/2_Bowling_Lab.py", "Bowling Lab", "🎯", False),
    ("views/3_Phases_and_Pressure.py", "Phases & Pressure", "⏱️", False),
    ("views/4_Shot_Map.py", "Shot Map", "🧭", False),
    ("views/5_Partnerships_and_Fielding.py", "Partnerships & Fielding", "🤝", False),
    ("views/6_Matchups_and_Players.py", "Matchups & Players", "⚔️", False),
    ("views/7_Match_Centre.py", "Match Centre", "📋", False),
    ("views/8_Match_Turning_Points.py", "Match Turning Points", "🔀", False),
    ("views/9_Clutch_and_Pressure.py", "Clutch & Pressure", "🧊", False),
    ("views/10_Bowler_Accuracy.py", "Bowler Accuracy", "📍", False),
    ("views/12_What_If_Calculator.py", "What-If Calculator", "🧮", False),
    ("views/14_Player_Impact.py", "Player Impact Rating", "🏅", False),
    ("views/15_Captaincy.py", "Captaincy & Bowling Changes", "🧠", False),
    ("views/16_True_Table.py", "True Table", "📊", False),
    ("views/17_NRR_Simulator.py", "Net Run Rate Simulator", "🧷", False),
    ("views/18_Ground_and_Timing.py", "Ground & Timing", "🏟️", False),
    ("views/19_Styles_and_Roles.py", "Team Styles & Player Roles", "🧩", False),
    ("views/20_Compare_Teams.py", "Compare Teams", "⚖️", False),
    ("views/21_Finishing_and_Flow.py", "Finishing & Match Flow", "🏁", False),
    ("views/22_Synergy_and_Extras.py", "Partnership Synergy & Extras", "🔗", False),
    ("views/23_Field_Placement.py", "Field Placement", "🛰️", False),
    ("views/24_Expected_Runs.py", "Expected Runs (xRuns)", "🧪", False),
    ("views/13_Scouting_Report.py", "Scouting Report", "🔎", False),
    ("views/11_Data_Quality.py", "Data Quality & Trust", "🛡️", False),
]

pages = [st.Page(path, title=title, icon=icon, default=default) for path, title, icon, default in PAGES]

try:
    nav = st.navigation(pages, expanded=True)      # show every page, no "View more"
except TypeError:                                   # older Streamlit without `expanded`
    nav = st.navigation(pages)
nav.run()
