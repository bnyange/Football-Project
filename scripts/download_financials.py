import ScraperFC
import pandas as pd
import os
import time
from football_predictor.data import canonical_team_name

LEAGUES = [
    "England Premier League",
    "Spain La Liga",
    "Germany Bundesliga",
    "Italy Serie A",
    "France Ligue 1"
]

SEASONS = ["2025-26", "2024-25", "2023-24", "2022-23", "2021-22"]

def download():
    print("🚀 Starting Capology Wage Data download...")
    scraper = ScraperFC.Capology()
    
    results = []

    for league in LEAGUES:
        for season in SEASONS:
            print(f"  Fetching wages for {league} {season}...")
            try:
                df = scraper.scrape_salaries(season, league, "eur")
                if df is not None and not df.empty:
                    # Flatten columns if multi-index
                    if isinstance(df.columns, pd.MultiIndex):
                        # Find the club and wage columns
                        club_col = [c for c in df.columns if 'CLUB' in str(c[1]).upper()][0]
                        wage_col = [c for c in df.columns if 'GROSS FIXED P/W' in str(c[1]).upper()][0]
                        
                        df_agg = df.copy()
                        # Clean wage column (remove symbols and convert to float)
                        def clean_wage(w):
                            if pd.isna(w): return 0.0
                            s = str(w).replace('€', '').replace(',', '').replace(' ', '').strip()
                            try: return float(s)
                            except: return 0.0
                        
                        df_agg['wage_numeric'] = df_agg[wage_col].apply(clean_wage)
                        df_agg['club_name'] = df_agg[club_col].apply(canonical_team_name)
                        
                        # Aggregate
                        agg = df_agg.groupby('club_name')['wage_numeric'].sum().reset_index()
                        for _, row in agg.iterrows():
                            results.append({
                                'Season': season,
                                'League': league,
                                'Team': row['club_name'],
                                'Weekly_Wage_EUR': row['wage_numeric']
                            })
                        print(f"    ✅ Processed {len(agg)} teams.")
                
                time.sleep(2)
            except Exception as e:
                print(f"    ❌ Error: {e}")

    if results:
        pd.DataFrame(results).to_csv('data/club/team_wages.csv', index=False)
        print(f"✨ Successfully saved data/club/team_wages.csv with {len(results)} records.")

if __name__ == "__main__":
    download()
