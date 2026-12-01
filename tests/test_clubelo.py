import ScraperFC
import pandas as pd
import os

scraper = ScraperFC.ClubElo()
try:
    df = scraper.scrape_team("Arsenal")
    print("Arsenal head:")
    print(df.head())
except Exception as e:
    print(f"Error: {e}")
