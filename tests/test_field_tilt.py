import ScraperFC
import pandas as pd

scraper = ScraperFC.FBref()
try:
    # Testing if we can get possession stats for a league/season
    df = scraper.scrape_stats("2023-2024", "England Premier League", "possession")
    print("Possession Stats Columns:")
    print(df.columns.tolist())
    print(df.head(2))
except Exception as e:
    print(f"Error: {e}")
finally:
    scraper.close()
