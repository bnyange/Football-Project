import ScraperFC
import pandas as pd

scraper = ScraperFC.FBref()
try:
    data = scraper.scrape_stats("2023-2024", "England Premier League", "possession")
    print("Keys in returned dict:", data.keys())
    # Often ScraperFC returns a dict with 'Team Stats' or similar
    for k, v in data.items():
        if isinstance(v, pd.DataFrame):
            print(f"DataFrame found in key: {k}")
            print(v.columns.tolist()[:10])
except Exception as e:
    print(f"Error: {e}")
