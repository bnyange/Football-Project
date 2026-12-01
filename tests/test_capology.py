import ScraperFC
import pandas as pd

scraper = ScraperFC.Capology()
try:
    df = scraper.scrape_salaries("2023-24", "England Premier League", "eur")
    print("Columns:", df.columns.tolist())
    # Capology columns are usually like ('Player', 'Weekly Wage') etc. 
    # Let's check the head.
    print(df.head(2))
except Exception as e:
    print(f"Error: {e}")
