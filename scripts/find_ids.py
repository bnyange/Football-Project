import ScraperFC
scraper = ScraperFC.Sofascore()
leagues = ["England Premier League", "Spain La Liga", "Germany Bundesliga", "Italy Serie A", "France Ligue 1"]
for league in leagues:
    print(f"Finding IDs for {league}...")
    try:
        # get_match_dicts(year, league)
        # Maybe I can find the tournament ID from the league name?
        # ScraperFC usually has a mapping.
        pass
    except: pass
