import ScraperFC
import pandas as pd

scraper = ScraperFC.FBref()
try:
    # Scrape match-level data for a specific year and league
    df = scraper.scrape_matches("2023-2024", "England Premier League")
    print("Match Columns:")
    print(df.columns.tolist())
    print(df.head(2))
except Exception as e:
    print(f"Error: {e}")
finally:
    scraper.close()
