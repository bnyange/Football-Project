import soccerdata as sd
tm = sd.Transfermarkt(leagues="ENG-Premier League", seasons="2425")
squads = tm.read_squads()
print(squads.head())
