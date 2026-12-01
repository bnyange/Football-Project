import ScraperFC
import pandas as pd
import os

LEAGUES = ["England Premier League", "Spain La Liga", "Germany Bundesliga", "Italy Serie A", "France Ligue 1"]
# Understat uses YYYY/YYYY format
SEASONS = ["2020/2021", "2021/2022", "2022/2023", "2023/2024", "2024/2025"]

def download():
    print("🚀 Initializing ScraperFC for Understat data...")
    scraper = ScraperFC.Understat()
    
    os.makedirs("data/understat_sfc", exist_ok=True)
    
    for season in SEASONS:
        for league in LEAGUES:
            year_start = season.split("/")[0]
            path = f"data/understat_sfc/{league.replace(' ', '_')}_{year_start}.csv"
            if os.path.exists(path): continue
            
            print(f"  Fetching Understat for {league} {season}...")
            try:
                matches = scraper.scrape_matches(season, league)
                if matches is not None:
                    df = pd.DataFrame(matches)
                    df.to_csv(path, index=False)
                    print(f"    ✅ Success: {len(df)} matches.")
            except Exception as e:
                print(f"    ❌ Error: {e}")

if __name__ == "__main__":
    download()
