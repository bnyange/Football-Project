import soccerdata as sd
import pandas as pd

fbref = sd.FBref(leagues="ENG-Premier League", seasons="2425")
try:
    # Try fetching match-level possession stats
    possession = fbref.read_team_match_stats(stat_type="possession")
    print("Possession Match Stats Columns:")
    print(possession.columns.tolist())
    print(possession.head(2))
except Exception as e:
    print(f"Error: {e}")
