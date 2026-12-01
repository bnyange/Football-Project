import soccerdata as sd
fbref = sd.FBref(leagues="ENG-Premier League", seasons="2425")
misc = fbref.read_team_match_stats(stat_type="misc")
print(misc.columns.tolist())
