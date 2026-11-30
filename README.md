# U19 Asia Cup 2026 - Multi-page Streamlit Dashboard

## Run it
```bash
pip install -r requirements.txt
streamlit run app.py
```
The Excel workbook is already in `data/`. If you replace it, keep the same sheet names (ACC_* sheets are the source).
If no workbook is found, the sidebar shows an upload box.

## Pages (25 pages, 7-8 charts each)
| Page | File | What it answers |
|---|---|---|
| Tournament Overview | `views/0_Overview.py` | Standings, margins, toss myth, par score, team balance, wins by method, timeline |
| Batting Lab | `views/1_Batting_Lab.py` | Boundary dependence, anchors vs aggressors, dot burden, order slots, conversion funnel, top-scorer dependency, team batting DNA |
| Bowling Lab | `views/2_Bowling_Lab.py` | Wicket leaders, containers vs strikers, pressure builders, wicket recipes, discipline, phase economy, wicket quality |
| Phases & Pressure | `views/3_Phases_and_Pressure.py` | Over-by-over run rate, phase that decides matches, danger overs, dot-ball pressure, post-wicket hangover, collapses, chase tracker |
| Shot Map | `views/4_Shot_Map.py` | Wagon wheel with filters, zone radar, off/leg bias, pace-vs-spin zone value, boundary hotspots, pitch map, hot-zone fingerprints, length cost |
| Partnerships & Fielding | `views/5_Partnerships_and_Fielding.py` | Biggest stands, stands by wicket, tempo, carry jobs, fielding leaders, dismissal modes, fall-of-wickets curve |
| Matchups & Players | `views/6_Matchups_and_Players.py` | Batter-bowler heatmap, repeat offenders, hand vs bowler type, pace/spin preference, bowling styles, roles, player radar |
| Match Turning Points | `views/8_Match_Turning_Points.py` | Win-probability curve for every chase (model in `utils/winprob.py`), biggest swing per match, value of a wicket vs a six, batters/bowlers who moved chases, when each chase was decided |
| Clutch & Pressure | `views/9_Clutch_and_Pressure.py` | Strike rate under pressure vs normal (chasing 7+ or 4+ down), runs under pressure, team nerve, asking-rate curve, rescue acts, settling time, longest dot streaks |
| Bowler Accuracy | `views/10_Bowler_Accuracy.py` | Landing map per bowler, accuracy ranking, accuracy vs economy, tighter vs looser halves, line vs length consistency, cost map by landing cell, accuracy by phase |
| Data Quality & Trust | `views/11_Data_Quality.py` | Source agreement scorecard, size and location of every disagreement, name-matching quality, pitch-tracking coverage, missing wagon-wheel shots, scorecard vs wagon reconciliation, correction log |
| What-If Calculator | `views/12_What_If_Calculator.py` | Pick target/score/wickets/over: actual results from similar positions (with uncertainty), model win chance, what-if grids, 10-over scenarios, comeback depth; batting-first mode projects the final total |
| Scouting Report | `views/13_Scouting_Report.py` | Pick any player or team: auto-written scouting notes (downloadable), wagon wheel, zones, pace/spin split, phase strengths, top duels, dismissal patterns, bowling spells |
| Player Impact Rating | `views/14_Player_Impact.py` | One number per player (runs added over an average player, batting + bowling, wickets valued in runs), with uncertainty bars, funnel plot, team totals, phase split and rank movers; calculation in `utils/impact.py` |
| Captaincy & Bowling Changes | `views/15_Captaincy.py` | Bowling-change timeline per innings, pace/spin by over, spells and fatigue, overs left on the table, what gets a bowler pulled, death-over specialists, first-spin timing, attack size; tables in `utils/captain.py` |
| True Table | `views/16_True_Table.py` | Expected points from the target each chase faced, luck index, actual vs expected table, wins as underdog, closest calls, 5,000-run group replay (qualification odds and points range), narrow-match record; tables in `utils/truetable.py` |
| Net Run Rate Simulator | `views/17_NRR_Simulator.py` | NRR recomputed exactly from ACC_Group_Results, what each match did to NRR, the all-out-rule effect, what it takes to overtake, and a what-if scoreline simulator that reruns the table; tools in `utils/nrr.py` |
| Ground & Timing | `views/18_Ground_and_Timing.py` | Ground 1 vs Ground 2 (scoring, phases, pace/spin, boundaries), runs by tournament day, toss by ground; notes that only one match started in the afternoon |
| Team Styles & Player Roles | `views/19_Styles_and_Roles.py` | Batters and bowlers clustered into roles (numpy k-means in `utils/clustering.py`), role value, team style fingerprints and similarity |
| Compare Teams | `views/20_Compare_Teams.py` | Any two teams: strength radar, phase battle, pace/spin, common opponents, key players, run concentration, consistency |
| Finishing & Match Flow | `views/21_Finishing_and_Flow.py` | Death-over acceleration, finishers, lead changes, momentum and scoring bursts for any match |
| Partnership Synergy & Extras | `views/22_Synergy_and_Extras.py` | Partnerships vs the sum of their batters' own rates, left-right pairing, repeat pairs, keeper byes, extras by type |
| Field Placement | `views/23_Field_Placement.py` | About 50 fielding positions parsed from the commentary (`utils/field.py`): 360-degree run map, shot types by position, ring vs rope by phase, singles vs boundary zones, pace/spin leaks, one-bowler leak map |
| Expected Runs (xRuns) | `views/24_Expected_Runs.py` | Expected runs per delivery from its landing spot, bowler type and phase (`utils/xruns.py`, out-of-fold): batters/bowlers/teams vs expectation, calibration check |
| Match Centre | `views/7_Match_Centre.py` | Pick any match: worm, Manhattan, chase pressure, scorecards, partnerships, phase battle, wagon wheel |

Every chart has an auto-generated insight sentence computed from the data (so it updates with the sidebar stage filter).

## Sidebar menu
`app.py` lists every page with `st.Page(path, title=..., icon="emoji")`, in the order shown in the sidebar.
To add a page: put a file in `views/`, call `page_setup(...)` at its top, and add one line to the `PAGES` list in `app.py`.

## Design
* Home page banner: `assets/acc_u19_asia_cup.jpeg` (replace the file to change the logo).
* KPI cards on every page: `kpi_row([...])` in `utils/common.py` (white-mint gradient, teal left accent, icon + label + big number, optional `?` tooltip).
* Sidebar navy `#0B1F3A`, accent teal `#0F766E`, page background `#F2F5F9`: set in `.streamlit/config.toml` (needs Streamlit 1.46+ for `[theme.sidebar]`) with a CSS fallback in `utils/common.py`.

## Structure
```
app.py                    entry point + sidebar menu (emoji + name for every page)
views/                    the 14 page files
utils/data.py             loads the workbook and builds clean joined tables (pure pandas)
utils/common.py           page setup, CSS, chart + insight helpers
data/                     the Excel workbook
.streamlit/config.toml    theme (navy sidebar, teal accent)
assets/                   logo image
```

## Data notes
* Source of truth is the ACC_* sheets (ball-by-ball, one consistent ID system). Player names are cleaned via player IDs.
* Pitch-map coordinates (x_pitch / y_pitch) are raw feed units with undocumented orientation; the dashboard treats them as a relative scale.
* Wagon wheel: 13 scoring shots have no direction in the feed and are excluded from direction charts. Left-handers are mirrored so off side is always on the left.
* "Winning cushion" mixes two scales (chase: balls to spare %, defence: runs margin %), so compare within a type.
