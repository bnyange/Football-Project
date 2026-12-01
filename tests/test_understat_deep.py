import soccerdata as sd
import pandas as pd

understat = sd.Understat(leagues="ENG-Premier League", seasons="2425")
try:
    # Understat match stats
    matches = understat.read_team_match_stats()
    print("Understat Match Stats Columns:")
    print(matches.columns.tolist())
    print(matches.head(2))
except Exception as e:
    print(f"Error: {e}")
