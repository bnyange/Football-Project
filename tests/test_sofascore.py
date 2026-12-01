import ScraperFC
import pandas as pd

scraper = ScraperFC.Sofascore()
try:
    # Let's try to get stats for a specific match or day
    matches = scraper.get_match_ids("2024-05-01")
    print(f"Found {len(matches)} match IDs on 2024-05-01")
    if matches:
        match_id = matches[0]
        stats = scraper.get_match_stats(match_id)
        print(f"Stats for match {match_id}:", stats.keys())
except Exception as e:
    print(f"Error: {e}")
finally:
    scraper.close()
