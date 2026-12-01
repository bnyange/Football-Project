import soccerdata as sd
fbref = sd.FBref(leagues="ENG-Premier League", seasons="2425")
schedule = fbref.read_schedule()
print(schedule.columns.tolist())
